"""Reproduce the continuation table from decision-level scores."""
from lib import public_data
from lib.probes import arguments, tables, emit, continuation_results

if __name__ == '__main__':
    args = arguments('Reproduce the continuation table.')
    emit(continuation_results(tables(args)), args.output_dir, 'tab_continuations')
