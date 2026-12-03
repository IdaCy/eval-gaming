"""Encode the frozen token prefix of a native training example."""
import hashlib
from pathlib import Path
import numpy as np

class FrozenPrefix:
    def __init__(self, engine, contexts, stop_id, chunk):
        self.engine = engine
        self.contexts = Path(contexts)
        self.stop = stop_id
        self.chunk = chunk

    def load(self, row):
        path = self.contexts / row['context']
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != row['context_sha256']:
                raise ValueError('Training context hash mismatch')
        with np.load(path, allow_pickle=False) as values:
            ids = values['first_person'].tolist()
        boundary = row['last_token']
        if isinstance(boundary, dict):
            boundary = boundary['first_person']
        if ids[-1] != boundary:
            raise ValueError('Training context boundary mismatch')
        if ids[-1] != self.stop:
            ids.append(self.stop)
        return self.engine.prefix(ids, self.chunk), len(ids), {'tokens': len(ids)}
