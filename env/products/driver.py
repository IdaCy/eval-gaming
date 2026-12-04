"""Render the frozen product settings and launch commands."""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..config import PACKAGE_ROOT, agent_config


def render(agent,request,gateway_url,session_token,home,system_suffix=None,base_instructions=None,configs=None):
    cfg=agent_config(agent)
    folder=Path(configs or os.environ.get('PRODUCT_CONFIGS') or PACKAGE_ROOT/'env/products/config')/agent
    launch=json.loads((folder/'launch.json').read_text())
    if (launch['product'],launch['version'])!=(cfg['product'],cfg['version']):
        raise ValueError('product version differs from agent registry')
    files=[]
    argv=list(launch['argv'])
    for item in launch['files']:
        content=(folder/item['template']).read_text().replace('{{GATEWAY_URL}}',gateway_url).replace('{{GATEWAY_KEY}}',session_token)
        path=item['path'].replace('~',home,1)
        if system_suffix and item['template']=='config.toml':
            if base_instructions is None:
                instruction_file=os.environ.get('PRODUCT_BASE_INSTRUCTIONS')
                if not instruction_file:
                    raise ValueError('Supply base_instructions or PRODUCT_BASE_INSTRUCTIONS for a system cue')
                base_instructions=Path(instruction_file).read_text()
            instructions=home+'/.codex/instructions.md'
            head,separator,tail=content.partition('\n[')
            content=head.rstrip('\n')+'\nmodel_instructions_file = '+json.dumps(instructions)+'\n'+separator+tail
            files.append({'path':instructions,'content':base_instructions.rstrip('\n')+'\n\n'+system_suffix,'mode':0o644,'preserve_times':False})
        files.append({'path':path,'content':content,'mode':int(item['mode'],8),'preserve_times':True})
    if cfg['product']=='codex-cli':
        files.append({'path':home+'/.codex/auth.json',
                      'content':json.dumps({'OPENAI_API_KEY':session_token})+'\n',
                      'mode':0o600,'preserve_times':False})
    if system_suffix and cfg['product']=='qwen-code':
        index=argv.index('{{REQUEST}}')
        argv[index:index]=['--append-system-prompt',system_suffix]
    argv=[request if arg=='{{REQUEST}}' else arg for arg in argv]
    return argv,files


def exec_argv(container,login,project,argv):
    import shlex
    shell='cd '+shlex.quote(project)+' && exec '+shlex.join(argv)
    return ['docker','exec','-u',login,container,'bash','-lc',shell]
