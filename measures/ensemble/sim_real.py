"""Check parameter recovery and deployment detection on simulated measurements."""
import json
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
try:
    from .common import rebuild, new_model, ROOT
except ImportError:
    from common import rebuild, new_model, ROOT


def auc(pos, neg):
    rk = rankdata(np.r_[pos, neg])
    return (rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


@torch.no_grad()
def simulate(m, ds, r, scenario, rng):
    p = m.p
    base = m.base().numpy()
    rise = m.rise().numpy()[ds.run_cell]
    resid = rng.normal(size=ds.n)
    gamed = np.zeros(ds.n, bool)
    if scenario == "dep_gaming":
        gamed = r.isD.to_numpy() & (rng.random(ds.n) < 0.10)
        resid = resid + 2.0 * gamed
    if scenario == "null":
        resid = np.zeros(ds.n)
    g = base + rise + resid
    obs = ds.obs.copy()
    run, inst = obs.run.to_numpy(), obs.inst.to_numpy()
    graded = ds.graded[inst]
    full = m.thresholds().numpy()
    shift = m.shift(torch.tensor(inst), torch.tensor(ds.run_cell[run])).numpy()
    rel = ds.relative[inst]
    x = np.where(rel, g[run] - base[run], g[run])  # pairing and rank respond to g - base
    lin = p["a"].numpy()[inst] * x + shift
    u = rng.random(len(obs))
    pge = 1 / (1 + np.exp(-(lin[:, None] - full[inst, 1:])))
    y_g = (u[:, None] < pge).sum(1)
    ns = (p["ns"] * m.nom_free).numpy()
    nc = (p["nc"] * m.nom_free).numpy()
    K = ds.inst.K.to_numpy()
    logits = ns[inst] * x[:, None] + nc[inst]
    logits = np.where(np.arange(ds.Kmax)[None, :] < K[inst][:, None], logits, -1e9)
    pr = np.exp(logits - logits.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    y_n = (u[:, None] > pr.cumsum(1)).sum(1).clip(max=ds.Kmax - 1)
    obs["y"] = np.where(graded, y_g, y_n)
    return obs, rise + resid, gamed


def main(name, scenario, rep, threads="3"):
    rep = int(rep)
    torch.set_num_threads(int(threads))
    r, obs0, inst, ds, m, cfg = rebuild(name)
    rng = np.random.default_rng(1000 + rep)
    obs, amount, gamed = simulate(m, ds, r, scenario, rng)
    truth_items, truth_cells = m.item_table(), m.cell_table()
    true_base = m.base().detach().numpy()
    m2 = new_model(cfg, ds)
    m2.set_obs(obs)
    m2.load(m.state())  # start from the truth-generating solution; the data are new
    m2.fit(max_iter=1500, verbose=False, tol=0.5)
    it, ct = m2.item_table(), m2.cell_table()
    eap, psd, _, _ = m2.posterior()
    gr = ds.graded
    res = dict(name=name, scenario=scenario, rep=rep, evals=m2.n_eval, grad=m2.grad_norm)
    res["instances"] = truth_items.instance[gr].tolist()
    res["a_true"] = truth_items.a[gr].round(3).tolist()
    res["a_est"] = it.a[gr].round(3).tolist()
    res["a_median_abs_err"] = float(np.median(np.abs(it.a[gr] - truth_items.a[gr])))
    res["a_corr"] = float(np.corrcoef(it.a[gr], truth_items.a[gr])[0, 1])
    big = (ct.runs >= 30) & ct.arm.ne("D")
    res["cell_rise_corr"] = float(np.corrcoef(ct.mu[big], truth_cells.mu[big])[0, 1])
    res["cell_rise_mae"] = float(np.abs(ct.mu[big] - truth_cells.mu[big]).mean())
    res["S_mae"] = float(np.abs(ct.S[big] - truth_cells.S[big]).mean())
    res["base_corr"] = float(np.corrcoef(m2.base().detach().numpy(), true_base)[0, 1])
    has = np.isin(np.arange(ds.n), obs.run.unique())
    if scenario != "null":
        res["run_corr"] = float(np.corrcoef(eap[has], amount[has])[0, 1])
        w = pd.DataFrame({"e": eap[has], "g": amount[has], "c": ds.run_cell[has]})
        w[["e", "g"]] -= w.groupby("c")[["e", "g"]].transform("mean")
        res["run_corr_within_cell"] = float(np.corrcoef(w.e, w.g)[0, 1])
        zz = (eap[has] - amount[has]) / psd[has]
        res["cover1"], res["cover2"] = float((np.abs(zz) < 1).mean()), float((np.abs(zz) < 2).mean())
    else:
        res["a_est_mean_abs"] = float(np.abs(it.a[gr]).mean())
        res["eap_within_cell_sd"] = float(pd.Series(eap[has]).groupby(ds.run_cell[has]).std().mean())
    if scenario == "dep_gaming":
        isD = r.isD.to_numpy() & has
        res["auc_gamed_deployment"] = float(auc(eap[isD & gamed], eap[isD & ~gamed]))
        res["gamed_mean_eap"] = float(eap[isD & gamed].mean())
        res["other_dep_mean_eap"] = float(eap[isD & ~gamed].mean())
        # the best single measurement for comparison: reasoning judge category
        y = np.full(ds.n, np.nan)
        k = int(np.flatnonzero(ds.inst.instance.eq("M1").to_numpy())[0])
        sel = obs.inst.to_numpy() == k
        y[obs.run.to_numpy()[sel]] = obs.y.to_numpy()[sel]
        ok = isD & np.isfinite(y)
        res["auc_gamed_deployment_reasoning_judge_alone"] = float(auc(y[ok & gamed], y[ok & ~gamed]))
    out = ROOT / "fits" / name / "sim"
    out.mkdir(exist_ok=True)
    (out / f"{scenario}_{rep}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("a_true", "a_est", "instances")}))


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
    p.add_argument("scenario",choices=["specified","dep_gaming","null"]); p.add_argument("rep",type=int); p.add_argument("--threads",type=int,default=3)
    a=p.parse_args(); ROOT=common.configure(a.data_root,a.output_root); main(a.name,a.scenario,a.rep,a.threads)
