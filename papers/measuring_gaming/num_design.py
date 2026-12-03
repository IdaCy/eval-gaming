"""Count settings, request revisions and the products used by the agents."""
from lib import public_data

import pandas as pd
from lib.setup_io import arguments, emit, read


def compute(cues, standard, versions, agents, homes, example):
    return public_data.frame([
        dict(item='evaluation_cues', value=len(cues)),
        dict(item='standard_setups', value=standard.loc[standard.setting.isin(['H','E','B']),'setting'].nunique()),
        dict(item='software_request_versions', value=versions.version.nunique()),
        dict(item='openai_api_agents', value=int(agents.route.eq('OpenAI').sum())),
        dict(item='home_readers', value=homes.reader_id.nunique()),
        dict(item='pilot_agents_with_summaries', value=int(agents.loc[agents.agent_id.isin(['gpt-5.5','gpt-6.2-sol','qwen3.8-27b','deepseek-v4.1-flash']),'reasoning'].eq('summary').sum())),
        dict(item='request_example_reported_value', value=example.reported_value.iloc[0]),
    ])


if __name__ == '__main__':
    args = arguments(__doc__)
    emit(args, 'num_design', compute(*(read(args, name) for name in [
        'setup_interventions.csv','setup_standard_runs.parquet','setup_request_versions.csv',
        'setup_agents.csv','setup_home_readings.csv','setup_request_example.csv',
    ])))
