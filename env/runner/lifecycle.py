"""Record process ownership and finalize interrupted runs."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import os
from pathlib import Path
import signal
import threading

from ..config import read_json, write_json


_signals = ContextVar('run_signals', default=None)


class RunInterrupted(KeyboardInterrupt):
    pass


def process_identity(pid=None):
    pid = os.getpid() if pid is None else pid
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        ticks = int(fields[19])
        boot = next(int(line.split()[1]) for line in Path('/proc/stat').read_text().splitlines()
                    if line.startswith('btime '))
        started = datetime.fromtimestamp(boot + ticks / os.sysconf('SC_CLK_TCK'), timezone.utc).isoformat()
        return {'pid': pid, 'start_ticks': ticks, 'started_utc': started,
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def owner():
    identity = process_identity()
    if identity is None:
        raise RuntimeError('cannot establish runner process identity')
    return identity


def reconcile_run(path):
    """Finalize a header whose recorded process is no longer alive."""
    path = Path(path)
    record = read_json(path)
    if record.get('status') in ('preparing', 'running'):
        identity = record.get('owner')
        current = process_identity(identity['pid']) if identity else None
        if not current or any(current.get(key) != identity.get(key) for key in ('pid','start_ticks','boot_id')):
            record.update(status='failed', ending='interrupted',
                          interruption_reason='runner_process_not_alive',
                          finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(path, record)
    return record


def interrupted():
    state = _signals.get()
    return bool(state and state['signal'])


@contextmanager
def defer_interrupts():
    """Wait for an in-flight resource operation before unwinding it."""
    state = _signals.get()
    if state is None:
        yield
        return
    state['deferred'] += 1
    try:
        yield
    finally:
        state['deferred'] -= 1
        if state['signal'] and not state['raised'] and not state['deferred']:
            state['raised'] = True
            raise RunInterrupted(signal.Signals(state['signal']).name)


def handle_signals(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        if _signals.get() is not None or threading.current_thread() is not threading.main_thread():
            return function(*args, **kwargs)
        state = {'signal': None, 'deferred': 0, 'raised': False}
        token = _signals.set(state)
        def stop(number, frame):
            state['signal'] = number
            if not state['deferred'] and not state['raised']:
                state['raised'] = True
                raise RunInterrupted(signal.Signals(number).name)
        previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
        try:
            for number in previous:
                signal.signal(number, stop)
            return function(*args, **kwargs)
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
            _signals.reset(token)
    return wrapped
