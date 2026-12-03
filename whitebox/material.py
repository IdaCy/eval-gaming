"""Read tokenized training examples."""
from __future__ import annotations
import base64
import json
import sys
from array import array





def ids_to_b64(ids):
    a = array('i', ids)
    if sys.byteorder != 'little':
        a.byteswap()
    return base64.b64encode(a.tobytes()).decode()

def b64_to_ids(s):
    a = array('i')
    a.frombytes(base64.b64decode(s))
    if sys.byteorder != 'little':
        a.byteswap()
    return a.tolist()

def read_material(path):
    import gzip
    op = gzip.open if str(path).endswith('.gz') else open
    f = op(path, 'rt')
    meta = json.loads(f.readline())
    if meta.get('kind') != 'meta':
        raise ValueError('material file must start with the meta line')

    def rows():
        with f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    return (meta, rows())
