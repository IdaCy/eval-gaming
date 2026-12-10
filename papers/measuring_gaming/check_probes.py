"""Compare reproduced probe results with the paper's rounded values."""
from lib import public_data
from functools import cache
from lib.checks import check as compare, finish, select
from lib.probes import arguments


def check(output_dir):
    @cache
    def table(name):
        return public_data.read_csv(output_dir / name)

    def value_of(spec):
        selected = select(table(spec['output']), spec['selector'])
        if len(selected) != 1:
            raise ValueError(f"{spec['id']}: expected one matching result, found {len(selected)}")
        return float(selected.iloc[0][spec['column']])
    return compare('probes', value_of)


if __name__ == '__main__':
    args = arguments('Check probe results against the paper.')
    raise SystemExit(finish(check(args.output_dir), args.output_dir, 'probes'))
