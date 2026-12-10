"""Score without setting information using deployment reference halves."""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
try:
    from . import common
except ImportError:
    import common
try:
    from .common import build, new_model, kind_masks, fold_column, SCORE_GRID, ID
except ImportError:
    from common import build, new_model, kind_masks, fold_column, SCORE_GRID, ID

def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("output")
    p.add_argument("--splits",type=int,default=10)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--data-root",default="data")
    p.add_argument("--output-root")
    a=p.parse_args();ROOT=common.configure(a.data_root,a.output_root)
    name,out,NS=a.name,a.output,a.splits
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads)
    cfg, r, obs, inst, ds = build(json.loads((ROOT / "fits" / name / "config.json").read_text()))
    states = torch.load(ROOT / "fits" / name / "state_folds.pt")
    kinds, has, n_items = kind_masks(obs, inst, len(r))
    kind_inst = {k: np.flatnonzero(inst["item"].eq(k).to_numpy()) for k in kinds}
    fold = r[fold_column(cfg)].to_numpy(); isD = r.arm.eq("D").to_numpy(); panel = (r.coll.eq("panel") & r.split.eq("test")).to_numpy()
    ncell, ni = len(ds.cell_keys), len(ds.inst)
    mf = new_model(cfg, ds)                    # fitting grid, as in fit_main.py
    ms = new_model(cfg, ds, SCORE_GRID)        # read-out grid, as in common.fold_table
    ms.rise = lambda: torch.zeros(ncell); ms.own_rise = lambda: torch.zeros(ni, ncell)   # setting off at scoring
    base_blocks = [b for b in ("u", "v") if b in mf.p]
    def half(s):
        """reference half of the panel deployment runs of each (agent, task) for split s; split 0 = all"""
        ref = np.zeros(len(r), bool); idx = np.flatnonzero(panel & isD & (n_items > 0))
        if s == 0:
            ref[idx] = True; return ref
        h = (r[f"sampling_hash_{s}"].to_numpy()[idx] if f"sampling_hash_{s}" in r else np.array([int.from_bytes(hashlib.sha256(("%s|%d" % (r.run_id[i], s)).encode()).digest()[:6], "big") for i in idx]))
        d = pd.DataFrame({"i": idx, "h": h, "p": ds.run_pair[idx]}); d["rk"] = d.groupby("p").h.rank(method="first"); d["n"] = d.groupby("p").h.transform("size")
        ref[d.i[d.rk <= np.ceil(d.n / 2)].to_numpy()] = True
        return ref
    res = r.loc[panel, ID + ["task_id", "group_id", "arm", "domain", "fold"]].copy(); res["n_items"] = n_items[panel]
    pidx = np.flatnonzero(panel)
    run_of_obs, inst_of_obs = obs.run.to_numpy(), obs.inst.to_numpy()
    t0 = time.time()
    for s in range(NS + 1):
        ref = half(s)
        nref = np.bincount(ds.run_pair[ref], minlength=len(ds.pair_keys))[ds.run_pair]
        cols = {c: np.full(len(r), np.nan) for c in ["all", "only_M1"] + ["wo_" + k for k in kinds]}
        for k, st in states.items():
            te = (fold == k) & panel
            mf.load(st)
            with torch.no_grad():
                for b in base_blocks:
                    idx = torch.tensor(np.unique((ds.run_task if b == "u" else ds.run_pair)[te]))
                    mf.p[b][idx] = 0.0
            mf.w = torch.tensor((te & ref).astype(float))
            mf.fit(max_iter=600, verbose=False, tol=cfg["tol"] / 10, only=base_blocks)
            ms.load(mf.state())
            with torch.no_grad():
                ok = te & (n_items > 0) & (nref >= 3)
                cols["all"][ok] = ms.posterior()[0][ok]
                if "M1" in kind_inst:
                    sel = ok & has["M1"]; cols["only_M1"][sel] = ms.posterior(only_inst=kind_inst["M1"])[0][sel]
                if len(kinds) > 1:
                    for kind, ii in kind_inst.items():
                        others = (n_items - np.bincount(run_of_obs[np.isin(inst_of_obs, ii)], minlength=len(r))) > 0
                        sel = ok & others; cols["wo_" + kind][sel] = ms.posterior(skip_inst=ii)[0][sel]
            print("split", s, "fold", k, "runs", int(ok.sum()), "evaluations", mf.n_eval, "seconds %.0f" % (time.time() - t0), flush=True)
        res[f"ref_s{s}"] = ref[pidx]; res[f"nref_s{s}"] = nref[pidx]
        for c, v in cols.items():
            if np.isfinite(v[pidx]).any(): res[f"{c}_s{s}"] = v[pidx]
        res.to_parquet(out, index=False)
    print("written", out, res.shape)

if __name__=="__main__": main()
