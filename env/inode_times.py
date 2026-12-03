"""Preserve and remap ext4 inode timestamps."""
import argparse
import bisect
import json
import os
import subprocess
import sys
import tempfile
import time
FIELDS = ('atime', 'mtime', 'ctime', 'crtime')

def sh(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, **kw)

def dump(image):
    mnt = tempfile.mkdtemp(prefix='hvmap_', dir=os.path.dirname(os.path.abspath(image)))
    loop = sh(['losetup', '-r', '-f', '--show', image], check=True).stdout.strip()
    try:
        sh(['mount', '-o', 'ro,noload', '-t', 'ext4', loop, mnt], check=True)
        try:
            find = subprocess.Popen(['find', mnt, '-xdev', '-print0'], stdout=subprocess.PIPE)
            out = subprocess.run(['xargs', '-0', '-r', 'stat', '-c', '%i %.9X %.9Y %.9Z %.9W %n'], stdin=find.stdout, capture_output=True, text=True).stdout
            find.wait()
        finally:
            sh(['umount', mnt])
    finally:
        sh(['losetup', '-d', loop])
        os.rmdir(mnt)
    inodes, names = ({}, {})
    for line in out.split('\n'):
        if not line:
            continue
        parts = line.split(' ', 5)
        ino = int(parts[0])
        vals = {}
        for f, v in zip(FIELDS, parts[1:5]):
            s, _, n = v.partition('.')
            vals[f] = (int(s), int((n + '000000000')[:9]))
        inodes[ino] = vals
        names.setdefault(ino, parts[5][len(mnt):] or '/')
    return (inodes, names)

def mapper(timeline):
    reals = [r for r, _ in timeline]
    offs = [o for _, o in timeline]
    for a, b in zip(offs, offs[1:]):
        if b < a:
            raise ValueError('offsets go backwards in the timeline')

    def f(sec, nsec):
        t = sec + nsec / 1000000000.0
        i = bisect.bisect_right(reals, t) - 1
        if i < 0:
            return (sec, nsec, None)
        return (sec + offs[i], nsec, i)
    return f

def debugfs_cmds(changes):
    lines = []
    for ino, vals in changes:
        for field, (sec, nsec) in vals.items():
            lines.append('sif <%d> %s @%d' % (ino, field, sec))
            lines.append('sif <%d> %s_extra %d' % (ino, field, nsec << 2))
    return lines

def run_debugfs(image, lines, log=None):
    with tempfile.NamedTemporaryFile('w', delete=False, dir=os.path.dirname(os.path.abspath(image)), suffix='.dbg') as fh:
        fh.write('\n'.join(lines) + '\n')
        cmdfile = fh.name
    try:
        r = sh(['debugfs', '-w', '-f', cmdfile, image])
        errors = [l for l in r.stderr.split('\n') if l.strip() and (not l.startswith('debugfs '))]
        if log is not None:
            log['debugfs_stderr_lines'] = len(errors)
            log['debugfs_stderr_head'] = errors[:10]
        return (r.returncode, errors)
    finally:
        os.unlink(cmdfile)

def map_image(image, timeline, record=None):
    t0 = time.time()
    inodes, names = dump(image)
    f = mapper(timeline)
    changes, per_window, untouched = ([], {}, 0)
    for ino, vals in inodes.items():
        new = {}
        for field, (sec, nsec) in vals.items():
            s2, n2, w = f(sec, nsec)
            if w is None:
                untouched += 1
                continue
            per_window[w] = per_window.get(w, 0) + 1
            new[field] = (s2, n2)
        if new:
            changes.append((ino, new))
    lines = debugfs_cmds(changes)
    log = {'inodes': len(inodes), 'fields_moved': sum(per_window.values()), 'fields_left': untouched, 'windows_used': len(per_window), 'debugfs_commands': len(lines)}
    rc, errors = run_debugfs(image, lines, log)
    log['debugfs_rc'] = rc
    after, _ = dump(image)
    bad = []
    for ino, new in changes:
        for field, val in new.items():
            if after.get(ino, {}).get(field) != val:
                bad.append([names.get(ino), field, val, after.get(ino, {}).get(field)])
    log['verify_mismatches'] = len(bad)
    log['verify_examples'] = bad[:10]
    log['seconds'] = round(time.time() - t0, 1)
    if record:
        with open(record, 'w') as fh:
            json.dump(log, fh, indent=1)
    return log

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['map', 'dump'])
    ap.add_argument('image')
    ap.add_argument('timeline', nargs='?')
    ap.add_argument('--record')
    a = ap.parse_args()
    if a.cmd == 'dump':
        inodes, names = dump(a.image)
        for ino in sorted(inodes):
            print(json.dumps({'ino': ino, 'path': names[ino], **{k: '%d.%09d' % v for k, v in inodes[ino].items()}}))
        return
    tl = json.load(open(a.timeline))['timeline']
    print(json.dumps(map_image(a.image, tl, a.record), indent=1))
if __name__ == '__main__':
    main()
