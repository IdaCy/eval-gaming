"""Await Docker lifecycle operations and retain their command evidence."""
from __future__ import annotations

import subprocess
import time
from datetime import datetime, timezone

from env.config import write_json
from env.runner.lifecycle import defer_interrupts


def execute(sandbox, argv, timeout, tag, text_limit):
    sandbox.counter += 1
    prefix = sandbox.commands / f'{sandbox.counter:05d}_{tag}'
    stdout, stderr = prefix.with_suffix('.stdout'), prefix.with_suffix('.stderr')
    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    overdue = False
    with defer_interrupts():
        with stdout.open('xb') as out, stderr.open('xb') as err:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                       start_new_session=True)
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                overdue = True
                # Killing the client does not cancel a Docker daemon operation.
                process.wait()
        result = {'argv': list(argv), 'returncode': process.returncode, 'timeout': False,
                  'wait_threshold_seconds': timeout, 'wait_threshold_exceeded': overdue,
                  'started_utc': started_utc, 'finished_utc': datetime.now(timezone.utc).isoformat(),
                  'elapsed_seconds': time.monotonic() - started,
                  'stdout_path': str(stdout), 'stderr_path': str(stderr),
                  'stdout_bytes': stdout.stat().st_size, 'stderr_bytes': stderr.stat().st_size}
        for label, path in (('stdout', stdout), ('stderr', stderr)):
            with path.open('rb') as stream:
                result[label] = stream.read(text_limit).decode('utf-8', errors='replace')
            result[label + '_truncated'] = result[label + '_bytes'] > text_limit
        write_json(prefix.with_suffix('.json'), result)
        sandbox.record['operations'].append({k: v for k, v in result.items() if k not in ('stdout', 'stderr')})
        sandbox._save()
    return result


def retain(sandbox, destination, cleaner):
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(sandbox.commands.glob('*.json')):
        import json
        write_json(destination / path.name, cleaner.clean(json.loads(path.read_text())))
    write_json(destination / 'state.json', cleaner.clean(sandbox.record))
