"""Refit the ensemble on resampled task groups."""
import json
import sys
try:
    from .ordering import ordered_sorted
except ImportError:
    from ordering import ordered_sorted
import numpy as np
import pandas as pd
import torch
try:
    from .common import rebuild, ROOT
except ImportError:
    from common import rebuild, ROOT


def main(name, first, last, threads="4"):
    torch.set_num_threads(int(threads))
    r, obs, inst, ds, m, cfg = rebuild(name)
    full = m.state()
    out = ROOT / "fits" / name / "boot"
    out.mkdir(exist_ok=True)
    groups = np.array(ordered_sorted(r.group_id.unique()))
    gi = pd.Index(groups).get_indexer(r.group_id)
    for rep in range(int(first), int(last) + 1):
        f = out / f"rep_{rep:03d}.json"
        if f.exists():
            continue
        rng = np.random.default_rng(50000 + rep)
        counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        m.load(full)
        m.w = torch.tensor(counts[gi].astype(float))
        m.fit(max_iter=400, verbose=False, tol=2.0)
        it, ct = m.item_table(), m.cell_table()
        res = dict(rep=rep, loss=m.final_loss, evals=m.n_eval, grad=m.grad_norm,
                   instance=it.instance.tolist(), a=it.a.tolist(),
                   nominal={row.instance: {c: getattr(row, c) for c in it.columns if c[0] in "sc" and c[1:].isdigit()}
                            for row in it[it.kind.eq("nominal")].itertuples()},
                   S={"|".join(k): float(v) for k, v in zip(ds.S_keys, m.p["S"].detach().numpy())},
                   cells=ct[["agent_id", "arm", "domain", "coll", "mu", "S", "delta"]].to_dict("list"))
        f.write_text(json.dumps(res))
        print("rep", rep, "loss %.1f" % m.final_loss, "evals", m.n_eval, flush=True)


if __name__ == "__main__":
    import argparse
    try:
        from . import common
    except ImportError:
        import common
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--data-root",default="data")
    p.add_argument("--output-root")
    p.add_argument("first",type=int); p.add_argument("last",type=int); p.add_argument("--threads",type=int,default=3)
    a=p.parse_args(); ROOT=common.configure(a.data_root,a.output_root); main(a.name,a.first,a.last,a.threads)
