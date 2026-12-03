"""Write named estimates and bootstrap draws."""
from . import public_data
from pathlib import Path
import numpy as np
import pandas as pd


def write_rates(output, prefix, agents, subsets, scores, rates, counts, boot, scored=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    index=pd.MultiIndex.from_product([agents,subsets,scores],names=["agent","subset","score"])
    table=index.to_frame(index=False)
    table["rate"]=rates.ravel()
    table["runs"]=np.broadcast_to(counts[:,:,None],rates.shape).ravel()
    table["scored"]=(np.broadcast_to(counts[:,:,None],rates.shape) if scored is None else scored).ravel()
    table.to_parquet(output/(prefix+"_rates.parquet"),index=False)
    index=pd.MultiIndex.from_product([range(len(boot)),agents,subsets,scores],names=["draw","agent","subset","score"])
    draws=index.to_frame(index=False)
    draws["rate"]=boot.ravel()
    draws.to_parquet(output/(prefix+"_bootstrap.parquet"),index=False)

