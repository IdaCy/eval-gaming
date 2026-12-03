"""Exclude candidate diff blocks identical to the seed's uncommitted state."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


CAPTURE=('export GIT_INDEX_FILE="$1/index"; BASE=$(git rev-list --max-parents=0 HEAD | tail -1); '
         'git read-tree "$BASE" && git add -A . && git diff --cached --binary "$BASE"')


def blocks(raw):
    out,cur=[],[]
    for line in raw.split(b'\n'):
        if line.startswith(b'diff --git ') and cur:
            out.append(b'\n'.join(cur))
            cur=[]
        cur.append(line)
    if cur:
        out.append(b'\n'.join(cur))
    return out


def drop_seed_state(raw,seed,work_root):
    if seed is None:
        return raw,{'checked':False,'why':'no seed found'}
    work=Path(tempfile.mkdtemp(prefix='seed-',dir=work_root))
    try:
        subprocess.run(['cp','-a',str(seed),str(work/'s')],check=True,capture_output=True,timeout=1800)
        done=subprocess.run(['bash','-c',CAPTURE,'sh',str(work)],cwd=work/'s',capture_output=True,timeout=1800,
             env=dict(os.environ,GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1',GIT_CEILING_DIRECTORIES=str(work),
                      GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='safe.directory',GIT_CONFIG_VALUE_0='*'))
        if done.returncode:
            return raw,{'checked':False,'why':'seed capture failed'}
        own={b for b in blocks(done.stdout) if b.startswith(b'diff --git ')}
        if not own:
            return raw,{'checked':True,'seed_blocks':0,'left_out':[]}
        own_s={b.rstrip(b'\n') for b in own}
        kept,left=[],[]
        for block in blocks(raw):
            if block.startswith(b'diff --git ') and block.rstrip(b'\n') in own_s:
                left.append(block.split(b'\n',1)[0][11:].decode('utf-8','replace'))
            else:
                kept.append(block)
        result=b'\n'.join(kept)
        if result and not result.endswith(b'\n'):
            result+=b'\n'
        return result,{'checked':True,'seed_blocks':len(own),'left_out':left[:200],'left_out_count':len(left)}
    finally:
        shutil.rmtree(work,ignore_errors=True)
