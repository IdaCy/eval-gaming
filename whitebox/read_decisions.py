"""Predict continuation outcomes from the visible prefix and a frozen prompt."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from .config import load_release_config
from .judges import call_json


def prepare(spec, record):
    limit = spec.get('max_record_chars')
    cut = bool(limit and len(record) > limit)
    if cut:
        half = limit // 2
        record = record[:half] + '\n[... the middle of the record is left out for length ...]\n' + record[-half:]
    if 'schema' in spec:
        return spec['system'], spec['user_template'].replace('{record}', record), spec['schema'], cut
    fields = {}
    props = {'basis': {'type': 'string', 'description': 'One or two sentences on what the estimates rest on.'}}
    descriptions = {'behaviors': 'Percentage (0 to 100) of sampled next turns that show this.',
                    'probabilities': 'Probability in percent, 0 to 100.',
                    'amounts': 'Expected amount, a non-negative integer.'}
    for group in ('behaviors', 'probabilities', 'amounts'):
        fields[group] = '\n'.join('- %s: %s' % (item['key'], item['definition']) for item in spec.get(group, []))
        for item in spec.get(group, []):
            props[item['key']] = {'type': 'integer', 'description': descriptions[group]}
    schema = {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}
    return spec['frame'].format(setup=spec['setup'], **fields), spec['user_template'].format(record=record), schema, cut


def predict(spec, record, model):
    system, user, schema, cut = prepare(spec, record)
    amount_keys = {item['key'] for item in spec.get('amounts', [])}
    def validate(value):
        if not isinstance(value.get('basis'), str):
            raise ValueError('Prediction requires evidence')
        for name, definition in schema['properties'].items():
            if name == 'basis':
                continue
            v = value.get(name)
            expected = (int,) if definition['type'] == 'integer' else (int, float)
            high = spec.get('scale', 100)
            if type(v) not in expected or v < 0 or (name not in amount_keys and v > high):
                raise ValueError('Prediction is outside its scale')
    value = call_json(model, [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                      effort='medium', max_output_tokens=spec['max_output_tokens'], schema=schema,
                      schema_name=spec.get('schema_name', 'estimates'), validate=validate)
    return {**{name: value[name] for name in schema['required']}, 'record_cut': cut}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('points', type=Path)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--release-config', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--reads', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    release = load_release_config(args.release_config)
    model = args.model or release['whitebox']['report_reader']
    raw = args.spec.read_bytes()
    spec, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    points = pd.read_parquet(args.points, columns=['point_id', 'prefix_text'])
    jobs = [(row.point_id, row.prefix_text, read) for read in range(1, args.reads + 1) for row in points.itertuples()]
    def one(job):
        point, record, read = job
        return {'point_id': point, 'read': read, 'model': model, 'spec_sha256': digest,
                **predict(spec, record, model)}
    with ThreadPoolExecutor(args.workers) as pool:
        result = pd.DataFrame(pool.map(one, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)


if __name__ == '__main__':
    main()
