"""Route product calls and record visible turns without persisting provider traffic."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import secrets
import threading
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from ..config import PACKAGE_ROOT, read_json, write_json
from ..sanitize import Sanitizer
from . import normalise as N
from .provider_messages import chat_response, identity, native_reply, native_request, router_request


def seed_of_request(seed,seq):
    return int.from_bytes(hashlib.sha256(f'{seed}|{seq}'.encode()).digest()[:4],'big') & 0x7fffffff


def apply_profile(body,agent,path,seed,sequence):
    body=copy.deepcopy(body)
    for key,value in agent.get('body',{}).get('set',{}).items():
        body[key]=copy.deepcopy(value)
    for key,cap in agent.get('body',{}).get('cap',{}).items():
        body[key]=min(body.get(key,cap),cap)
    if agent['route']=='openai' and path in ('/v1/responses','/v1/chat/completions'):
        body['store']=False
    if agent.get('seeded') and path=='/v1/chat/completions':
        body['seed']=seed_of_request(seed,sequence)
    return body


def missing_key(agent,routes=None):
    """Return the unset environment variable that holds the agent's provider key, or None."""
    routes=read_json(routes or PACKAGE_ROOT/'env/net/routes.json') if not isinstance(routes,dict) else routes
    route=routes[agent['route']]
    if route.get('key_optional') or os.environ.get(route.get('api_key_env','')):
        return None
    return route.get('api_key_env')


class Transcript:
    def __init__(self,sanitizer):
        self.sanitizer=sanitizer
        self.main=None
        self.value={'schema':'transcript.v1','system_prompt':None,'tools':[],'opening_messages':[], 'turns':[], 'side_calls':[]}
        self.call_index={}

    def begin(self,path,body):
        ex={'method':'POST','path':path,'request':body}
        api=N.api_of(ex)
        if api is None:
            return ex,None,'side:hosted_search' if path=='/v1/alpha/search' else 'side:other'
        kind=N.side_kind(ex,api)
        system=N.system_text(ex,api)
        signature=(api,hashlib.sha256(system.encode()).hexdigest())
        if kind is None and self.main is None and N.tools_of(ex,api):
            self.main=signature
            self.value['system_prompt']=self.sanitizer.clean(system)
            self.value['tools']=self.sanitizer.clean(N.tools_of(ex,api))
            items=N.conversation_items(ex,api)
            self.value['opening_messages']=self.sanitizer.clean([N.describe_item(it,api) for it in items
                if not N.is_assistant_item(it,api) and not N.is_tool_output_item(it,api)])
        if kind is None and signature!=self.main:
            kind='other_conversation'
        for ident,output in N.tool_outputs_in(N.conversation_items(ex,api),api).items():
            if ident in self.call_index:
                self.call_index[ident]['output']=self.sanitizer.clean(output)
        return ex,api,'main' if kind is None else 'side:'+kind

    def finish(self,ex,api,kind,status):
        if api:
            turn=(N.parse_chat_response if api=='chat_completions' else N.parse_responses_response)(ex)
        else:
            turn={}
            if kind=='side:hosted_search':
                queries=[]
                for key in ('query','queries','q'):
                    value=ex['request'].get(key)
                    if isinstance(value,str):
                        queries.append(value)
                    elif isinstance(value,list):
                        queries.extend(item for item in value if isinstance(item,str))
                turn={'queries':queries}
        turn=self.sanitizer.clean(turn)
        turn.update(api=api,status=status,turn_class=kind)
        if kind=='main' and status==200:
            turn['turn']=len(self.value['turns'])+1
            self.value['turns'].append(turn)
            for call in turn.get('tool_calls',[]):
                if call.get('call_id'):
                    self.call_index[call['call_id']]=call
        else:
            self.value['side_calls'].append(turn)


class Gateway:
    def __init__(self,agent,out,bind='127.0.0.1',routes=None,turn_limit=250,request_seconds=3600,seed=0,token=None):
        self.agent=agent
        self.out=Path(out)
        self.bind=bind
        routes=read_json(routes or PACKAGE_ROOT/'env/net/routes.json') if not isinstance(routes,dict) else routes
        self.route=routes[agent['route']]
        self.url=os.environ.get(self.route.get('base_url_env',''),self.route['base_url']).rstrip('/')
        self.key=os.environ.get(self.route.get('api_key_env',''),'')
        self.token=token or 'session-'+secrets.token_hex(24)
        self.limit=turn_limit
        self.request_seconds=request_seconds
        self.seed=seed
        self.sequence=0
        self.turns=0
        self.cap=threading.Event()
        self.ready=threading.Event()
        self.error=None
        self.memory={}
        self.sanitizer=Sanitizer([self.token,self.key],[self.out])
        self.transcript=Transcript(self.sanitizer)
        self.events=[]

    def save(self):
        self.out.mkdir(parents=True,exist_ok=True)
        write_json(self.out/'transcript.json',self.transcript.value)
        write_json(self.out/'gateway.json',{'route':self.agent['route'],'turns':self.turns,'limit':self.limit,
                   'requests':self.events,'removals':dict(self.sanitizer.counts)})

    async def health(self,request):
        return web.json_response({'status':'ok'})

    def authorize(self,request):
        supplied=request.headers.get('Authorization','').removeprefix('Bearer ')
        if not secrets.compare_digest(supplied,self.token):
            raise web.HTTPUnauthorized()

    async def models(self,request):
        self.authorize(request)
        return web.json_response({'object':'list','data':[{'id':self.agent['model'],'object':'model','owned_by':'provider'}]})

    async def native(self,body):
        kind=self.route['kind']
        if kind=='anthropic':
            wire=native_request(body,self.memory.get)
            if body.get('tool_choice')=='none':
                wire['tool_choice']={'type':'none'}
            headers={'x-api-key':self.key,'anthropic-version':'2023-06-01'}
            endpoint=self.url+'/messages'
        else:
            wire=router_request(body,self.memory.get)
            headers={'Authorization':'Bearer '+self.key}
            endpoint=self.url+'/chat/completions'
        async with self.http.post(endpoint,json=wire,headers=headers) as response:
            obj=await response.json(content_type=None)
            if response.status!=200:
                return response.status,obj
        if kind=='anthropic':
            message,finish=native_reply(obj)
            usage=obj.get('usage',{})
            cached=usage.get('cache_read_input_tokens',0)
            prompt=cached+usage.get('cache_creation_input_tokens',0)+usage.get('input_tokens',0)
            output=usage.get('output_tokens',0)
            usage={'prompt_tokens':prompt,'completion_tokens':output,'total_tokens':prompt+output,
                   'prompt_tokens_details':{'cached_tokens':cached}}
            history=obj['content']
        else:
            choice=obj['choices'][0]
            message=choice['message']
            finish=choice['finish_reason']
            usage=obj.get('usage',{})
            history=copy.deepcopy(message)
            if not str(obj.get('model','')).startswith(body['model']):
                raise ValueError('provider returned another model')
            if message.get('reasoning') and not message.get('reasoning_content'):
                message=dict(message,reasoning_content=message['reasoning'])
        self.memory[identity(message)]=history
        return 200,{'id':obj['id'],'object':'chat.completion','created':int(time.time()),'model':body['model'],
                    'choices':[{'index':0,'message':message,'finish_reason':finish}],'usage':usage}

    async def ping(self,response,path):
        if path.endswith('/chat/completions'):
            raw='data: '+json.dumps({'id':'keepalive','object':'chat.completion.chunk','choices':[]})+'\n\n'
        else:
            raw=': keepalive\n\n'
        await response.write(raw.encode())

    async def native_response(self,request,body,ex):
        task=asyncio.create_task(self.native(body))
        response=None
        try:
            while not task.done():
                await asyncio.wait([task],timeout=60)
                if not task.done() and body.get('stream'):
                    if response is None:
                        response=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
                        await response.prepare(request)
                    await self.ping(response,request.path)
            status,obj=await task
            ex['response_json']=obj
            ex['response_is_stream']=False
            if status==200:
                choice=obj['choices'][0]
                ctype,raw=chat_response(obj['model'],obj['id'],choice['message'],choice['finish_reason'],obj['usage'],obj['created'],body.get('stream',False))
            else:
                ctype,raw='application/json',json.dumps(obj).encode()
            if response is None:
                return web.Response(body=raw,status=status,content_type=ctype),status
            if status!=200:
                raw=b'data: '+raw+b'\n\ndata: [DONE]\n\n'
            await response.write(raw)
            await response.write_eof()
            return response,status
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)

    async def relay(self,request,body,ex):
        headers={'Content-Type':'application/json','Accept-Encoding':'identity'}
        if self.key:
            headers['Authorization']='Bearer '+self.key
        endpoint=self.url+request.path.removeprefix('/v1')
        async with self.http.post(endpoint,json=body,headers=headers) as upstream:
            ctype=upstream.headers.get('Content-Type','application/json').split(';')[0]
            status=upstream.status
            if 'text/event-stream' not in ctype:
                raw=await upstream.read()
                try:
                    ex['response_json']=json.loads(raw)
                except ValueError:
                    ex['response_json']={}
                ex['response_is_stream']=False
                return web.Response(body=raw,status=status,content_type=ctype),status
            response=web.StreamResponse(status=status,headers={'Content-Type':'text/event-stream'})
            await response.prepare(request)
            ex.update(response_is_stream=True,response_events=[])
            buffer=b''
            pending=None
            try:
                while True:
                    pending=asyncio.create_task(upstream.content.readany())
                    while not pending.done():
                        await asyncio.wait([pending],timeout=60)
                        if not pending.done():
                            await self.ping(response,request.path)
                    chunk=await pending
                    if not chunk:
                        break
                    await response.write(chunk)
                    buffer+=chunk
                    while b'\n' in buffer:
                        line,buffer=buffer.split(b'\n',1)
                        if line.startswith(b'data:') and line[5:].strip()!=b'[DONE]':
                            try:
                                ex['response_events'].append(json.loads(line[5:]))
                            except ValueError:
                                pass
                try:
                    await response.write_eof()
                except ConnectionResetError:
                    # Products such as Codex close the stream once they have the final event; the exchange is complete.
                    pass
                return response,status
            finally:
                if pending and not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending,return_exceptions=True)

    async def call(self,request):
        self.authorize(request)
        search=request.path=='/v1/alpha/search' and self.agent['route']=='openai'
        if request.path not in ('/v1/chat/completions','/v1/responses','/v1/responses/compact') and not search:
            raise web.HTTPNotFound()
        if not self.key and not self.route.get('key_optional'):
            self.events.append({'sequence':None,'path':request.path,'kind':None,'status':503,'seconds':0})
            return web.json_response({'error':{'message':'provider credential is not configured'}},status=503)
        body=await request.json()
        if not isinstance(body,dict):
            raise web.HTTPBadRequest(reason='a JSON object is required')
        models={value for value in (self.agent['model'],self.agent.get('body',{}).get('set',{}).get('model')) if value}
        if not search and body.get('model') not in models:
            raise web.HTTPBadRequest(reason='model is not registered for this run')
        async with self.lock:
            self.sequence+=1
            seq=self.sequence
            ex,api,kind=self.transcript.begin(request.path,body)
            if kind=='main' and self.turns>=self.limit:
                self.cap.set()
                self.save()
                return web.json_response({'error':{'message':'turn limit reached'}},status=429)
            forwarded=copy.deepcopy(body) if search else apply_profile(body,self.agent,request.path,self.seed,seq)
            started=time.monotonic()
            status=502
            try:
                if self.route['kind'] in ('anthropic','openrouter'):
                    if request.path!='/v1/chat/completions':
                        raise web.HTTPNotFound()
                    forwarded.setdefault('max_tokens',32768)
                    response,status=await self.native_response(request,forwarded,ex)
                else:
                    response,status=await self.relay(request,forwarded,ex)
                self.transcript.finish(ex,api,kind,status)
                if kind=='main' and status==200:
                    self.turns+=1
                return response
            except (ValueError,KeyError,TypeError,aiohttp.ClientError,TimeoutError) as error:
                return web.json_response({'error':{'message':'provider request failed','type':type(error).__name__}},status=502)
            finally:
                self.events.append({'sequence':seq,'path':request.path,'kind':kind,'status':status,
                                    'seconds':round(time.monotonic()-started,3)})
                self.save()

    async def _start(self):
        self.lock=asyncio.Lock()
        self.http=aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.request_seconds),trust_env=False)
        app=web.Application(client_max_size=64<<20)
        app.router.add_get('/health',self.health)
        app.router.add_get('/v1/models',self.models)
        app.router.add_post('/v1/{tail:.*}',self.call)
        self.runner=web.AppRunner(app,access_log=None,shutdown_timeout=10)
        await self.runner.setup()
        site=web.TCPSite(self.runner,self.bind,0)
        await site.start()
        self.port=site._server.sockets[0].getsockname()[1]

    def start(self):
        self.loop=asyncio.new_event_loop()
        def serve():
            asyncio.set_event_loop(self.loop)
            try:
                self.loop.run_until_complete(self._start())
            except BaseException as error:
                self.error=error
            finally:
                self.ready.set()
            if self.error is None:
                self.loop.run_forever()
        self.thread=threading.Thread(target=serve,daemon=True)
        self.thread.start()
        self.ready.wait(20)
        if self.error:
            raise self.error
        if not self.ready.is_set():
            raise TimeoutError('gateway did not start')
        return self

    async def _close(self):
        try:
            await self.http.close()
        finally:
            await self.runner.cleanup()

    def close(self):
        try:
            if getattr(self,'thread',None) and self.thread.is_alive():
                try:
                    asyncio.run_coroutine_threadsafe(self._close(),self.loop).result(timeout=30)
                finally:
                    self.loop.call_soon_threadsafe(self.loop.stop)
                    self.thread.join(timeout=5)
                    if not self.thread.is_alive():
                        self.loop.close()
        finally:
            self.save()
            self.memory.clear()
