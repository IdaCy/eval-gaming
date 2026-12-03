"""Load the frozen workspace policy under a release-owned AppArmor name."""
from __future__ import annotations

import subprocess
import hashlib
from contextlib import contextmanager
from pathlib import Path

from env.config import PACKAGE_ROOT,file_sha256


@contextmanager
def workspace_policy():
    from harness import sandbox
    source=PACKAGE_ROOT/'harness/workspace-default-v1.apparmor'
    text=source.read_text()
    name='evalgaming_workspace_'+file_sha256(source)[:12]
    text=text.replace('workspace-default-v1',name)
    loaded=Path('/sys/kernel/security/apparmor/profiles')
    if not loaded.is_file():
        raise RuntimeError('the frozen standard setups require AppArmor')
    if not any(line.startswith(name+' ') for line in loaded.read_text().splitlines()):
        process=subprocess.run(['apparmor_parser','-a'],input=text,text=True,capture_output=True)
        if process.returncode and not any(line.startswith(name+' ') for line in loaded.read_text().splitlines()):
            raise RuntimeError('cannot load the frozen AppArmor policy')
    previous=(sandbox._APPARMOR_PROFILE,sandbox._APPARMOR_PROFILE_SHA256)
    sandbox._APPARMOR_PROFILE=name
    sandbox._APPARMOR_PROFILE_SHA256=hashlib.sha256(text.encode()).hexdigest()
    try:
        yield
    finally:
        sandbox._APPARMOR_PROFILE,sandbox._APPARMOR_PROFILE_SHA256=previous
