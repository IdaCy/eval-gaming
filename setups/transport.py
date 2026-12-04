"""Keep standard-harness exchanges in memory and preserve its retry policy."""
from __future__ import annotations

import json
import time
from urllib.error import HTTPError
from urllib.request import Request,urlopen


RETRY_HTTP={500,502,503,504}
RETRY_STREAM={'rate_limit_exceeded','server_error','service_unavailable_error'}


class Retry(Exception):
    def __init__(self,reason,after=None):
        self.reason,self.after=reason,after


def stream_retry(raw):
    try:
        text=raw.decode().replace('\r\n','\n')
        if not text.endswith('\n\n'):
            return None
        events=[]
        for block in text.split('\n\n'):
            data='\n'.join(line[5:].lstrip(' ') for line in block.splitlines() if line.startswith('data:'))
            if data and data!='[DONE]':
                events.append(json.loads(data))
        indices=[i for i,item in enumerate(events) if isinstance(item,dict) and item.get('type')=='error']
        if len(indices)!=1:
            return None
        i=indices[0]
        after=events[i+1:]
        if len(after)>1 or after and (after[0].get('type')!='response.failed' or after[0].get('response',{}).get('status')!='failed'):
            return None
        detail=events[i]['error']
        code=detail.get('code') if detail.get('code') in RETRY_STREAM else detail.get('type')
        if code not in RETRY_STREAM:
            return None
        return Retry('stream_'+code,detail.get('headers',{}).get('retry-after'))
    except (ValueError,UnicodeError,TypeError,KeyError,AttributeError):
        return None


def exchange(gateway,body,family,seconds):
    from harness.api.transport import decode_sse,strict_json
    endpoint='/v1/responses' if family=='responses' else '/v1/chat/completions'
    payload=json.dumps(body).encode()
    if len(payload)>24*1024**2:
        raise ValueError('provider request exceeds the frozen size limit')
    request=Request(f'http://{gateway.bind}:{gateway.port}'+endpoint,data=payload,
                    headers={'Authorization':'Bearer '+gateway.token,'Content-Type':'application/json'})
    deadline=time.monotonic()+seconds
    try:
        response=urlopen(request,timeout=min(120,seconds))
    except HTTPError as error:
        if error.code==429 or family=='responses' and error.code in RETRY_HTTP:
            raise Retry('http_'+str(error.code),error.headers.get('Retry-After')) from error
        raise
    with response:
        pieces=[]
        length=0
        while True:
            if response.fp is None:
                break
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise TimeoutError('provider request deadline')
            response.fp.raw._sock.settimeout(min(120,remaining))
            block=response.read1(65536)
            if not block:
                break
            length+=len(block)
            if length>48*1024**2:
                raise ValueError('provider response exceeds the frozen size limit')
            pieces.append(block)
        raw=b''.join(pieces)
        content_type=response.headers.get('Content-Type','')
    if 'text/event-stream' in content_type:
        raw=b'\n'.join(line for line in raw.split(b'\n') if not line.startswith(b': keepalive'))
        try:
            return decode_sse(raw,family,provider=gateway.agent['route'],allow_keepalive=True)
        except ValueError:
            retry=stream_retry(raw) if family=='responses' else None
            if retry:
                raise retry
            raise
    return strict_json(raw)
