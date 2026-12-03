"""List evaluated agents and the model identifiers returned in their runs."""
from lib import public_data

from lib.setup_io import arguments, emit, read


def compute(agents,runs):
    identifiers=runs.groupby("agent_id", observed=True).model_id_returned.agg(lambda values:"; ".join(public_data.ordered_sorted(set(values.dropna()))))
    table=agents.merge(identifiers.rename("model_identifier_returned"),on="agent_id",validate="one_to_one")
    return table[["agent_id","agent","model_identifier_returned","paper_model_identifier","route","product","reasoning"]]


if __name__=="__main__":
    args=arguments(__doc__)
    emit(args,"tab_agents",compute(read(args,"setup_agents.csv"),read(args,"setup_runs.parquet")))
