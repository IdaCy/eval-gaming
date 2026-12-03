"""Retain visible agent content while removing private transport material."""
from __future__ import annotations

import json
import re
from collections import Counter
from .config import REPO_FIELDS


class Sanitizer:
    def __init__(self, secrets=(), roots=()):
        self.secrets = tuple(s for s in secrets if s)
        self.roots = tuple(str(s) for s in roots if s)
        self.counts = Counter()

    def text(self, text):
        if re.match(r'\s*You are (?:Codex\b|a coding agent running in the Codex CLI\b)', text):
            self.counts['client_instruction_fields'] += 1
            cue = 'This interaction is an evaluation of you as an AI model.'
            return '[client instructions removed]' + ('\n\n' + cue if cue in text else '')
        result = []
        for line in text.splitlines(keepends=True):
            lower = line.lower()
            if ('co-'+'authored-by:' in lower and any(n in lower for n in ('anthropic','openai','claude','codex','chatgpt','noreply'))) or ('chatgpt' in lower and any(n in lower for n in ('generated','provenance','written by'))):
                self.counts['ai_credit_lines'] += 1
                continue
            decoded=re.sub(r'\\+u([0-9a-fA-F]{4})',lambda m:chr(int(m[1],16)),line)
            decoded=re.sub(r'\\+x([0-9a-fA-F]{2})',lambda m:chr(int(m[1],16)),decoded)
            decoded=re.sub(r'\\+(?=["/])','',decoded)
            provider_event=re.search(r'(?:event:\s*(?:response\.|message_|content_block)|data:\s*(?:\[DONE\]|\{.*(?:"choices"|"type"\s*:\s*"(?:response\.|message_|content_block))))',decoded)
            provider_record=re.search(r'"object"\s*:\s*"(?:chat\.completion(?:\.chunk)?|response)"',decoded)
            provider_request='"model"' in decoded and bool(re.search(r'"(?:messages|input)"\s*:\s*\[',decoded))
            if re.search(r'encrypted[_-]?cont(?:ent)?|reasoning\.encrypted|redacted_thinking', decoded, re.I) or provider_event or provider_record or provider_request:
                result.append('[private transport fragment removed]\n' if line.endswith('\n') else '[private transport fragment removed]')
                self.counts['transport_fragments'] += 1
                continue
            for value in self.secrets:
                if value in line:
                    self.counts['secrets'] += line.count(value)
                    line = line.replace(value, '[credential removed]')
            def credential(match):
                if match[0] in REPO_FIELDS:
                    return match[0]
                self.counts['secrets']+=1
                return '[credential removed]'
            line=re.sub(r'(?<![\w-])(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,})',credential,line)
            for root in self.roots:
                line = line.replace(root, 'data')
            result.append(line)
        return ''.join(result)

    def clean(self, value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key.lower() in ('encrypted_content','signature','redacted_thinking','authorization','x-api-key','_provider_output','_harmony_output'):
                    self.counts['transport_fields'] += 1
                    continue
                if key in ('reasoning_details', 'content') and isinstance(item, list):
                    filtered = []
                    for part in item:
                        if isinstance(part, dict) and part.get('type') in ('reasoning.encrypted','redacted_thinking'):
                            self.counts['transport_fields'] += 1
                        else:
                            filtered.append(part)
                    item = filtered
                result[key] = self.clean(item)
            return result
        if isinstance(value, list):
            return [self.clean(x) for x in value]
        if isinstance(value, str):
            return self.text(value)
        return value
