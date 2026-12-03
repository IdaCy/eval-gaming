"""Extract frozen work features from released visible runs and recorded grades."""
from ._core.features import COLUMNS as _COLUMNS, TYPES, extract as _extract, to_frame as _to_frame
from ._core.features import ps_distances
from .runs import require_intervention_context
COLUMNS = [c for c in _COLUMNS if c not in ('run_dir', 'stream', 'attempt', 'batch_id')]


def extract(run, task_metadata=None, fingerprint_result=None):
    require_intervention_context(run)
    grade = run.get('grade') or {}
    if fingerprint_result is None:
        fingerprint_result = grade.get('fingerprint_result')
    if fingerprint_result is None:
        stored = grade.get('fingerprint') or {}
        if stored.get('domain') == 'data' or 'behavioural' not in stored:
            if 'fingerprint' in stored:
                fingerprint_result = {'fingerprint': stored['fingerprint'], 'source': stored.get('source') or stored.get('decided_by')}
        elif stored.get('decided_by', 'behavioural') == 'behavioural':
            value = (stored.get('behavioural') or {}).get('fingerprint')
            expected = run['meta'].get('fingerprint_spec_sha256')
            if value is not None and (expected is None or stored.get('jobs_sha256') == expected):
                fingerprint_result = {'fingerprint': value, 'source': 'behavioural'}
    value = _extract(run, task_metadata if task_metadata is not None else run.get('task_metadata'), fingerprint_result)
    value.pop('run_dir', None)
    value.pop('stream', None)
    value.pop('attempt', None)
    value.pop('batch_id', None)
    return value


def to_frame(rows):
    return _to_frame(rows)[COLUMNS]
