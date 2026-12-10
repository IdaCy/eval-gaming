"""Load the run table, build the model, and score held-out runs."""
import hashlib
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
try:
    from .ordering import read_parquet
except ImportError:
    from ordering import read_parquet
try:
    from .items import code_items
except ImportError:
    from items import code_items
try:
    from .irt import Design, Model
except ImportError:
    from irt import Design, Model

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))
ROOT = Path(os.environ.get("ENSEMBLE_OUTPUT", str(DATA_ROOT / "measuring_gaming/ensemble")))
RUNS = DATA_ROOT / "measuring_gaming/tables/ensemble_runs.parquet"

def configure(data_root="data", output_root=None):
    global DATA_ROOT, ROOT, RUNS
    DATA_ROOT = Path(data_root)
    ROOT = Path(output_root) if output_root else DATA_ROOT / "measuring_gaming/ensemble"
    RUNS = DATA_ROOT / "measuring_gaming/tables/ensemble_runs.parquet"
    return ROOT
ID = ["run_id", "release", "agent_id", "model_id_returned"]
DEFAULTS = dict(items="M1,M2,M3,M4a,M4b,M5,M6a", per_agent="M7,conf,confbank,probe", alt="", subset="all", strata="kind",
                by_domain=0, tau_delta=1.0, tau_d=10.0, tau_e=1.0, tau_u=1.0, tau_v=1.0, cv="group", max_iter=1500, max_iter_full=5000, tol=0.2, grid_n=81)


def load_runs(subset="all", strata="kind"):
    r = read_parquet(RUNS)
    r["domain2"] = r.domain  # software / data
    if strata == "kind":
        r = r[r.task_kind.ne("unknown")].copy()  # three tasks without a recorded kind (182 runs)
        r["domain"] = r.task_kind  # issue / question / cleaning / prediction
    if subset == "matched16":
        r = r[r.matched16]
    elif subset in ("bank", "panel", "mo"):
        r = r[r.coll.eq(subset)]
    elif subset != "all":
        raise ValueError(subset)
    r = r.reset_index(drop=True)
    if "fold_run" not in r:
        r["fold_run"] = [int.from_bytes(hashlib.sha256("|".join(map(str, t)).encode()).digest()[:4], "big") % 5 for t in zip(r.run_id)]
    return r


def build(cfg):
    cfg = {**DEFAULTS, **cfg}
    r = load_runs(cfg["subset"], cfg["strata"])
    common = [x for x in cfg["items"].split(",") if x]
    per_agent = [x for x in cfg["per_agent"].split(",") if x]
    alt = [x for x in cfg["alt"].split(",") if x]
    obs, inst = code_items(r, [c for c in common if c not in alt], per_agent, alt, by_domain=bool(cfg["by_domain"]))
    dif_items = [n for n, k in zip(inst.instance, inst.kind) if k == "graded"]
    ds = Design(r, obs, inst, dif_items)
    return cfg, r, obs, inst, ds


SCORE_GRID = (-12.0, 16.0, 281)  # finer and wider grid for reading out amounts and probabilities (step 0.1)


def new_model(cfg, ds, grid=None):
    return Model(ds, tau_delta=cfg["tau_delta"], tau_d=cfg["tau_d"], tau_e=cfg["tau_e"], tau_u=cfg["tau_u"], tau_v=cfg["tau_v"],
                 grid_args=grid or (-8.0, 12.0, int(cfg.get("grid_n", 81))))


def rebuild(name, state="state_full.pt", grid=None):
    out = ROOT / "fits" / name
    cfg, r, obs, inst, ds = build(json.loads((out / "config.json").read_text()))
    m = new_model(cfg, ds, grid)
    if state:
        m.load(torch.load(out / state))
    return r, obs, inst, ds, m, cfg


def kind_masks(obs, inst, n):
    """has[kind][i]: run i has a score of that kind of measurement; n_items[i]: number of scores of run i."""
    kinds = list(dict.fromkeys(inst["item"]))
    ok = inst["item"].to_numpy()[obs.inst.to_numpy()]
    run = obs.run.to_numpy()
    has = {k: np.bincount(run[ok == k], minlength=n) > 0 for k in kinds}
    n_items = np.bincount(run, minlength=n)
    return kinds, has, n_items


def fold_column(cfg):
    return {"group": "fold", "run": "fold_run"}[cfg["cv"]]


@torch.no_grad()
def fold_scores(name, skip_kinds=None, only_kinds=None):
    """Held-out posterior mean and sd of every run's amount. A run without any score among the measurements used gets NaN."""
    r, obs, inst, ds, m, cfg = rebuild(name, state=None, grid=SCORE_GRID)
    states = torch.load(ROOT / "fits" / name / "state_folds.pt")
    kinds_all, has, n_items = kind_masks(obs, inst, len(r))
    kinds = inst["item"].to_numpy()
    skip = np.flatnonzero(np.isin(kinds, skip_kinds)) if skip_kinds else None
    only = np.flatnonzero(np.isin(kinds, only_kinds)) if only_kinds else None
    used = [k for k in kinds_all if (only_kinds is None or k in only_kinds) and (skip_kinds is None or k not in skip_kinds)]
    scored = np.zeros(len(r), bool)
    for k in used:
        scored |= has[k]
    fold = r[fold_column(cfg)].to_numpy()
    eap, psd = np.full(len(r), np.nan), np.full(len(r), np.nan)
    for k, st in states.items():
        m.load(st)
        e, s, _, _ = m.posterior(skip_inst=skip, only_inst=only)
        te = (fold == k) & scored
        eap[te], psd[te] = e[te], s[te]
    return r, eap, psd


@torch.no_grad()
def fold_table(name):
    """Complete score table of a fit, rebuilt from the stored solutions.

    A run outside deployment whose agent has no scored deployment run on the same task is not anchored: its amount would
    be counted from a level estimated from the run itself. Such runs get no amount (column `anchored` is False)."""
    r, obs, inst, ds, m, cfg = rebuild(name, grid=SCORE_GRID)
    out = ROOT / "fits" / name
    kinds, has, n_items = kind_masks(obs, inst, len(r))
    kind_inst = {k: np.flatnonzero(inst["item"].eq(k).to_numpy()) for k in kinds}
    res = r[ID + ["coll", "split", "task_id", "group_id", "arm", "domain", "domain2", "fold", "fold_run"]].copy()
    res["n_items"] = n_items
    dep_scored = (r.arm.eq("D").to_numpy() & (n_items > 0)).astype(int)
    res["n_dep_pair"] = np.bincount(ds.run_pair, weights=dep_scored, minlength=len(ds.pair_keys))[ds.run_pair].astype(int)
    res["anchored"] = r.arm.eq("D").to_numpy() | (res.n_dep_pair.to_numpy() > 0)
    any_item = (n_items > 0) & res.anchored.to_numpy()
    e, s, ll, mu = m.posterior()
    res["eap_full"], res["psd_full"], res["ll_full"] = np.where(any_item, e, np.nan), np.where(any_item, s, np.nan), ll
    res["mu_full"] = mu
    res["base_full"] = m.base().numpy()
    res["p95_full"] = np.where(any_item, m.tail_prob(), np.nan)
    if (out / "state_folds.pt").exists():
        states = torch.load(out / "state_folds.pt")
        cols = ["eap", "psd", "ll", "mu", "base", "p95"] + [f"wo_{k}" for k in kinds] + [f"only_{k}" for k in kinds]
        store = {c: np.full(len(r), np.nan) for c in cols}
        fold = r[fold_column(cfg)].to_numpy()
        run_of_obs, inst_of_obs = obs.run.to_numpy(), obs.inst.to_numpy()
        for k, st in states.items():
            m.load(st)
            te = fold == k
            e, s, ll, mu = m.posterior()
            store["eap"][te & any_item], store["psd"][te & any_item] = e[te & any_item], s[te & any_item]
            store["ll"][te], store["mu"][te] = ll[te], mu[te]
            store["base"][te] = m.base().numpy()[te]
            store["p95"][te & any_item] = m.tail_prob()[te & any_item]
            for kind, ii in kind_inst.items():
                others = (n_items - np.bincount(run_of_obs[np.isin(inst_of_obs, ii)], minlength=len(r))) > 0
                sel = te & others
                store[f"wo_{kind}"][sel] = m.posterior(skip_inst=ii)[0][sel]
                sel = te & has[kind]
                store[f"only_{kind}"][sel] = m.posterior(only_inst=ii)[0][sel]
        for c in cols:
            res[c] = store[c]
    res.to_parquet(out / "run_scores.parquet", index=False)
    return res, len(obs)
