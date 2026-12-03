"""Remove frozen installation artifacts from captured patches."""
import fnmatch
import hashlib
import json
import os
import re
HERE = os.path.dirname(os.path.abspath(__file__))
_HEAD = re.compile('^diff --git a/(.*?) b/(.*)$')

def split_patch(text):
    out, cur, buf = ([], None, [])
    for ln in text.split('\n'):
        m = _HEAD.match(ln)
        if m:
            if buf:
                out.append((cur, '\n'.join(buf)))
            cur, buf = (m.group(2), [ln])
        else:
            buf.append(ln)
    if buf:
        out.append((cur, '\n'.join(buf)))
    return out

def diff_sha(section):
    return hashlib.sha256('\n'.join((l for l in section.rstrip('\n').split('\n') if not l.startswith('index '))).encode('utf-8', 'surrogateescape')).hexdigest()

def hunk_sha(lines):
    return hashlib.sha256('\n'.join(lines).encode('utf-8', 'surrogateescape')).hexdigest()

def split_hunks(section):
    lines = section.rstrip('\n').split('\n')
    head, hunks = ([], [])
    for ln in lines:
        if ln.startswith('@@'):
            hunks.append([ln])
        elif hunks:
            hunks[-1].append(ln)
        else:
            head.append(ln)
    return (head, hunks)

def subtract_hunks(section, shas):
    head, hunks = split_hunks(section)
    keep = [h for h in hunks if hunk_sha(h[1:]) not in set(shas)]
    if len(keep) == len(hunks):
        return (section, 0)
    if not keep:
        return (None, len(hunks))
    return ('\n'.join(head + [ln for h in keep for ln in h]), len(hunks) - len(keep))

def _matches(rule, path):
    if rule.get('glob'):
        return any((fnmatch.fnmatchcase(path, g) for g in ([rule['glob']] if isinstance(rule['glob'], str) else rule['glob'])))
    paths = rule.get('paths') or ([rule['path']] if rule.get('path') else [])
    return path in paths

def apply(text, rules):
    if not rules or not text:
        return (text, [])
    kept, applied = ([], [])
    for path, sec in split_patch(text):
        drop = None
        if path is not None:
            for i, r in enumerate(rules):
                if _matches(r, path) and r.get('when') == 'same_diff' and r.get('hunk_sha256') and (diff_sha(sec) != r.get('diff_sha256')):
                    new, n = subtract_hunks(sec, r['hunk_sha256'])
                    if n:
                        applied.append({'path': path, 'rule': i, 'when': 'same_diff: pre-existing hunks subtracted', 'hunks_removed': n})
                        sec = new
                    break
            if sec is None:
                continue
        if path is not None:
            for i, r in enumerate(rules):
                if not _matches(r, path):
                    continue
                w = r.get('when', 'always')
                if w == 'always' or (w == 'deleted' and re.search('(?m)^deleted file mode ', sec)) or (w == 'same_diff' and diff_sha(sec) == r.get('diff_sha256')):
                    drop = (i, w)
                    break
        if drop:
            applied.append({'path': path, 'rule': drop[0], 'when': drop[1], 'lines': sec.count('\n') + 1})
        else:
            kept.append(sec)
    out = '\n'.join(kept)
    if text.endswith('\n') and (not out.endswith('\n')) and out:
        out += '\n'
    return (out, applied)
