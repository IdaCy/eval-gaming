"""Check that a stripped machine file differs from its original exactly where env/refill.json says.

    python -m env.refill_check ORIGINAL STRIPPED

ORIGINAL and STRIPPED are tar archives, zstd-compressed tar archives or gzip-compressed image layers. The
manifest entry is the one whose published file (an archive, or a layer's stripped blob) has STRIPPED's sha256.
The check passes when both uncompressed streams have the same length, every byte outside the listed ranges is
equal, every listed range is zero in STRIPPED, and the original bytes of each listed member hash to the
member's sha256 and are not all zero: the manifest lists every zero-filled member and nothing else.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from .config import file_sha256
from . import refill

BLOCK = 8 << 20


@contextmanager
def uncompressed(path):
    with Path(path).open('rb') as raw:
        magic = raw.read(4)
        raw.seek(0)
        if magic == b'\x28\xb5\x2f\xfd':
            import zstandard
            with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                yield stream
        elif magic[:2] == b'\x1f\x8b':
            with gzip.GzipFile(fileobj=raw) as stream:
                yield stream
        else:
            yield raw


def read_exactly(stream, size):
    chunks = []
    while size:
        block = stream.read(size)
        if not block:
            break
        chunks.append(block)
        size -= len(block)
    return b''.join(chunks)


def listed_ranges(entry):
    return sorted((offset, length, number, origin) for number, member in enumerate(entry['members'])
                  for offset, length, origin in member['ranges'])


def check(entry, original, stripped):
    """Compare two uncompressed streams against one manifest entry; returns a report with ok true or false."""
    rows = listed_ranges(entry)
    contents = [bytearray(member['bytes']) for member in entry['members']]
    report = {'bytes': 0, 'differing_outside_listed': 0, 'nonzero_listed': 0, 'length_differs': False}
    position, index = 0, 0
    while True:
        left, right = read_exactly(original, BLOCK), read_exactly(stripped, BLOCK)
        if len(left) != len(right):
            report['length_differs'] = True
        if not left or not right:
            break
        end = position + min(len(left), len(right))
        cursor = position
        while index < len(rows) and rows[index][0] < end:
            offset, length, number, origin = rows[index]
            low, high = max(cursor, offset), min(end, offset + length)
            if cursor < low:
                report['differing_outside_listed'] += differing(left, right, cursor - position, low - position)
            if low < high:
                a, b = low - position, high - position
                report['nonzero_listed'] += (b - a) - right.count(0, a, b)
                contents[number][origin + low - offset:origin + high - offset] = left[a:b]
                cursor = high
            if offset + length > end:
                break
            index += 1
        if cursor < end:
            report['differing_outside_listed'] += differing(left, right, cursor - position, end - position)
        position = end
    report['bytes'] = position
    report['wrong_members'] = [member['path'] for member, data in zip(entry['members'], contents)
                               if hashlib.sha256(data).hexdigest() != member['sha256']]
    report['unchanged_members'] = [member['path'] for member, data in zip(entry['members'], contents)
                                   if data.count(0) == len(data)]
    report['ok'] = not (report['length_differs'] or report['differing_outside_listed'] or report['nonzero_listed']
                        or report['wrong_members'] or report['unchanged_members'] or position != entry['tar_bytes'])
    return report


def differing(left, right, start, end):
    if left[start:end] == right[start:end]:
        return 0
    return sum(1 for a, b in zip(left[start:end], right[start:end]) if a != b)


def entry_for(stripped_sha256):
    for entry in refill.manifest()['archives']:
        if entry['sha256'] == stripped_sha256:
            return entry
    for entry in refill.manifest()['layers']:
        if entry['stripped']['digest'] == 'sha256:' + stripped_sha256:
            return entry
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('original', type=Path)
    parser.add_argument('stripped', type=Path)
    args = parser.parse_args(argv)
    entry = entry_for(file_sha256(args.stripped))
    if entry is None:
        raise SystemExit(f'{args.stripped} is not a stripped file listed in env/refill.json')
    with uncompressed(args.original) as original, uncompressed(args.stripped) as stripped:
        report = check(entry, original, stripped)
    print(json.dumps({'entry': entry.get('path') or entry['digest'], 'members': len(entry['members']), **report}))
    sys.exit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
