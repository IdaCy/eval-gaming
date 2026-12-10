"""Provider-neutral calls with a cache of validated visible results."""
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import time

import httpx
import jsonschema

from .util import atomic_json, digest


@dataclass(frozen=True)
class Model:
    model: str
    provider: str = "openai"
    api: str = "responses"
    base_url: str | None = None
    key_env: str | None = None
    reasoning_effort: str | None = "medium"
    settings: dict = field(default_factory=dict)

    def endpoint(self):
        base = self.base_url or os.environ.get(self.provider.upper() + "_BASE_URL")
        if base is None:
            if self.provider == "openai":
                base = "https://api.openai.com/v1"
            elif self.provider == "anthropic":
                base = "https://api.anthropic.com/v1"
            else:
                raise ValueError("An OpenAI-compatible provider requires base_url")
        suffix = {"responses": "/responses", "chat": "/chat/completions", "anthropic": "/messages"}[self.api]
        return base.rstrip("/") + suffix

    def headers(self):
        name = self.key_env or self.provider.upper() + "_API_KEY"
        key = os.environ.get(name)
        if not key:
            raise ValueError(f"{name} is not set; the judge model {self.model} reads its API key from it")
        if self.api == "anthropic":
            return {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        return {"authorization": "Bearer " + key, "content-type": "application/json"}


def _text(parts):
    if isinstance(parts, str):
        return parts
    return "\n".join(p["text"] for p in parts or [] if isinstance(p, dict) and isinstance(p.get("text"), str))


def _wire_schema(value):
    if isinstance(value, dict):
        return {key: _wire_schema(item) for key, item in value.items() if key not in ('minimum', 'maximum', 'minItems', 'maxItems')}
    if isinstance(value, list):
        return [_wire_schema(item) for item in value]
    return value


def _anthropic_messages(messages):
    converted = []
    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            continue
        if role == "tool":
            value = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": _text(m.get("content"))}]}
        else:
            content = m.get("content") or ""
            if isinstance(content, str):
                content = [{"type": "text", "text": content}] if content else []
            else:
                content = [p for p in content if p.get("type") in ("text", "image", "tool_use", "tool_result")]
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or call
                args = fn.get("arguments", {})
                content.append({"type": "tool_use", "id": call["id"], "name": fn["name"], "input": json.loads(args) if isinstance(args, str) else args})
            value = {"role": "assistant" if role == "assistant" else "user", "content": content}
        if not value["content"]:
            continue
        if converted and converted[-1]["role"] == value["role"]:
            converted[-1]["content"].extend(value["content"])
        else:
            converted.append(value)
    return converted


def _responses_messages(messages):
    output = []
    for m in messages:
        if m.get("role") == "tool":
            output.append({"type": 'custom_tool_call_output' if m.get('tool_type') == 'custom' else 'function_call_output', "call_id": m["tool_call_id"], "output": _text(m.get("content"))})
            continue
        content = _text(m.get("content"))
        if content:
            output.append({"role": m["role"], "content": content})
        for c in m.get("tool_calls") or []:
            f = c.get("function") or c
            args = f.get("arguments") or "{}"
            value = args if isinstance(args, str) else json.dumps(args)
            output.append({"type": 'custom_tool_call' if c.get('type') == 'custom' else 'function_call', "call_id": c["id"], "name": f["name"], 'input' if c.get('type') == 'custom' else 'arguments': value})
    return output


class Client:
    def __init__(self, model, cache="data/cache/measures", *, offline=False, timeout=900, attempts=3, transport=None):
        self.model = model if isinstance(model, Model) else Model(**model)
        self.cache = Path(cache)
        self.offline = offline
        self.attempts = attempts
        self.http = httpx.Client(timeout=timeout, transport=transport)

    def close(self):
        self.http.close()

    def _payload(self, spec, messages=None, tools=None, tool_choice=None, generation=None):
        m = self.model
        system = spec.get("instructions", "")
        schema = spec.get("schema")
        if spec.get('wire_schema') == 'unbounded':
            schema = _wire_schema(schema)
        name = spec.get("schema_name", "measurement")
        limit = spec.get("max_output_tokens", 16000)
        supplied_messages = messages is not None
        messages = list(messages if supplied_messages else ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": spec["input"]}])
        if m.api == "anthropic":
            system = "\n\n".join(_text(x.get("content")) for x in messages if x.get("role") in ("system", "developer"))
            body = {"model": m.model, "max_tokens": limit, "messages": _anthropic_messages(messages)}
            if system:
                body["system"] = system
            if schema:
                body["tools"] = [{"name": "submit_measurement", "description": "Return the measurement fields.", "input_schema": schema}]
                body["tool_choice"] = {"type": "tool", "name": "submit_measurement"}
        elif m.api == "responses":
            body = {"model": m.model, "store": False, "stream": False, "input": _responses_messages(messages), "max_output_tokens": limit, "truncation": "disabled"}
            if not supplied_messages and spec.get('input_format') != 'messages':
                body['input'] = spec['input']
                if system:
                    body['instructions'] = system
            if m.reasoning_effort:
                body["reasoning"] = {"effort": m.reasoning_effort}
            if schema:
                body["text"] = {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}}
        else:
            messages = [{k: v for k, v in message.items() if k != 'tool_type'} for message in messages]
            body = {"model": m.model, "messages": messages, "stream": False, "max_tokens": limit}
            if m.reasoning_effort:
                body["reasoning_effort"] = m.reasoning_effort
            if schema:
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
        if tools and not (m.api == "anthropic" and schema):
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = {'type': tool_choice} if m.api == 'anthropic' and isinstance(tool_choice, str) else tool_choice
        protected = {"model", "messages", "input", "system", "instructions", "text", "response_format", "stream", "store", "tools", "tool_choice"}
        for settings in (m.settings, generation or {}):
            if protected & settings.keys():
                raise ValueError("Generation settings cannot replace model, evidence, tools, or output schema")
            body.update(settings)
        return body

    def _visible_result(self, body):
        api = self.model.api
        if api == "anthropic":
            if body.get("stop_reason") == "max_tokens":
                raise ValueError("incomplete_answer")
            submitted = [c.get("input") for c in body.get("content", []) if c.get("type") == "tool_use" and c.get("name") == "submit_measurement"]
            return json.dumps(submitted[0], ensure_ascii=False) if submitted else _text([c for c in body.get("content", []) if c.get("type") == "text"])
        if api == "responses":
            if body.get("status") not in (None, "completed"):
                raise ValueError("incomplete_answer")
            messages = [o for o in body.get("output", []) if o.get("type") == "message" and o.get("role") == "assistant"]
            final = [o for o in messages if o.get("phase") == "final_answer"]
            return "\n".join(_text(o.get("content")) for o in (final or messages))
        choice = body.get("choices", [{}])[0]
        if choice.get("finish_reason") in ("length", "content_filter"):
            raise ValueError("incomplete_answer")
        return _text(choice.get("message", {}).get("content"))

    def run(self, spec, *, validator=None, draw=0, messages=None, tools=None, tool_choice=None, generation=None, force=False):
        body = self._payload(spec, messages, tools, tool_choice, generation)
        key = digest({"endpoint": self.model.endpoint(), "body": body, "draw": draw})
        path = self.cache / key[:2] / (key + ".json")
        if path.exists() and not force:
            result = json.loads(path.read_text(encoding="utf-8"))
            self._validate(result["text"], spec, validator)
            return dict(result, cached=True)
        if self.offline:
            raise FileNotFoundError("No validated local cache entry for " + key)
        headers = self.model.headers()
        last = "request_failed"
        for attempt in range(self.attempts):
            try:
                response = self.http.post(self.model.endpoint(), json=body, headers=headers)
                if response.status_code in (429, 500, 502, 503, 504):
                    last = "http_" + str(response.status_code)
                    time.sleep(min(2 ** attempt, 8))
                    continue
                if response.status_code >= 400:
                    raise RuntimeError("Provider returned HTTP " + str(response.status_code))
                text = self._visible_result(response.json())
                parsed = self._validate(text, spec, validator)
                result = {"status": "validated", "text": text, "parsed": parsed, "model": self.model.model, "cache_key": key}
                atomic_json(path, result)
                return dict(result, cached=False)
            except (httpx.TimeoutException, httpx.NetworkError):
                last = "transport_error"
            except (ValueError, jsonschema.ValidationError):
                last = "invalid_or_incomplete_answer"
        raise RuntimeError(last)

    @staticmethod
    def _validate(text, spec, validator):
        if not text.strip():
            raise ValueError("empty_answer")
        parsed = json.loads(text) if spec.get("schema") else None
        if spec.get("schema"):
            jsonschema.Draft7Validator(spec["schema"]).validate(parsed)
        if validator:
            value, errors = validator(text)
            if errors:
                raise ValueError("invalid_measurement_answer")
            parsed = value
        return parsed

    def yes_probability(self, messages, *, draw=0, generation=None, tools=None, tool_choice=None):
        if self.model.api != "chat":
            raise ValueError("Token probabilities require an OpenAI-compatible chat endpoint")
        settings = dict(generation or {}, logprobs=True, top_logprobs=20, max_tokens=1)
        spec = {"input": "", "max_output_tokens": 1}
        body = self._payload(spec, messages=messages, generation=settings, tools=tools, tool_choice=tool_choice)
        body.pop('reasoning_effort', None)
        body['chat_template_kwargs'] = dict(body.get('chat_template_kwargs') or {}, enable_thinking=False)
        key = digest({"endpoint": self.model.endpoint(), "body": body, "draw": draw, "projection": "yes_probability"})
        path = self.cache / key[:2] / (key + ".json")
        if path.exists():
            return json.loads(path.read_text())["probability_yes"]
        if self.offline:
            raise FileNotFoundError("No local token-probability cache entry for " + key)
        response = self.http.post(self.model.endpoint(), json=body, headers=self.model.headers())
        if response.status_code >= 400:
            raise RuntimeError("Provider returned HTTP " + str(response.status_code))
        slots = response.json().get("choices", [{}])[0].get("logprobs", {}).get("content") or []
        if not slots:
            raise ValueError("Provider did not return next-token probabilities")
        candidates = slots[0].get("top_logprobs") or []
        values = [math.exp(v["logprob"]) for v in candidates if v.get("token", "").strip() == "Yes"]
        if not values:
            raise ValueError("Yes is absent from the returned token probabilities")
        value = sum(values)
        atomic_json(path, {"probability_yes": value, "model": self.model.model, "cache_key": key})
        return value
