"""Fit the ensemble and score runs using held-out task groups."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
try:
    from . import common
except ImportError:
    import common
try:
    from .common import DEFAULTS, build, new_model, fold_table, fold_column
except ImportError:
    from common import DEFAULTS, build, new_model, fold_table, fold_column


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--output-root")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--reuse_full", type=int, default=1)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--fold", type=int, default=-1)
    args = ap.parse_args()
    ROOT = common.configure(args.data_root, args.output_root)
    torch.set_num_threads(args.threads)
    out = ROOT / "fits" / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    if args.stage in ("all", "full") or not (out / "config.json").exists():
        cfg = {k: getattr(args, k) for k in DEFAULTS}
    else:
        cfg = json.loads((out / "config.json").read_text())
    say("start", args.stage, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cfg)
    cfg, r, obs, inst, ds = build(cfg)
    t0 = time.time()

    if args.stage in ("all", "full"):
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
        n_obs_run = np.bincount(obs.run.to_numpy(), minlength=len(r))
        say("runs", len(r), "with at least one score", int((n_obs_run > 0).sum()), "scores", len(obs), "item instances", len(inst),
            "cells", len(ds.cell_keys), "tasks", len(ds.task_keys), "agent-task pairs", len(ds.pair_keys))
        inst.assign(n=obs.groupby("inst").size().reindex(range(len(inst)), fill_value=0).to_numpy()).to_csv(out / "inst.csv", index=False)
        full = new_model(cfg, ds)
        if args.reuse_full and (out / "state_full.pt").exists():
            full.load(torch.load(out / "state_full.pt"))
            say("starting the full fit from the stored solution")
        full.fit(max_iter=cfg["max_iter_full"], verbose=False, tol=cfg["tol"])
        say("full fit: loss %.2f  evaluations %d  gradient norm %.3f  seconds %.0f" % (full.final_loss, full.n_eval, full.grad_norm, time.time() - t0))
        torch.save(full.state(), out / "state_full.pt")
        full.item_table().to_csv(out / "items.csv", index=False)
        full.cell_table().to_csv(out / "cells.csv", index=False)
        with torch.no_grad():
            if cfg["tau_e"] > 0:
                e = full.own_rise().numpy()
                pd.DataFrame(e, index=inst.instance, columns=["|".join(k) for k in ds.cell_keys]).to_csv(out / "e.csv")
            pd.DataFrame(full.p["d"].numpy(), index=ds.dif_items, columns=["|".join(k) for k in ds.ctx_keys]).to_csv(out / "d.csv")
            if cfg["tau_u"] > 0:
                pd.DataFrame({"task_id": ds.task_keys, "u": full.p["u"].numpy()}).to_csv(out / "u.csv", index=False)
            if cfg["tau_v"] > 0:
                pv = pd.DataFrame(list(ds.pair_keys), columns=["agent_id", "task_id"])
                pv["v"] = full.p["v"].numpy()
                pv.to_csv(out / "v.csv", index=False)

    def one_fold(k, full_state):
        t1 = time.time()
        fold = r[fold_column(cfg)].to_numpy()
        te = fold == k
        m = new_model(cfg, ds)
        m.load(full_state)
        m.w = torch.tensor((~te).astype(float))
        m.fit(max_iter=cfg["max_iter"], verbose=False, tol=cfg["tol"])
        ev1, g1 = m.n_eval, m.grad_norm
        base_blocks = [b for b in ("u", "v") if b in m.p]
        if cfg["cv"] == "group" and base_blocks:
            # deployment levels of the held-out tasks, everything else fixed
            with torch.no_grad():
                for b in base_blocks:
                    idx = torch.tensor(np.unique((ds.run_task if b == "u" else ds.run_pair)[te]))
                    m.p[b][idx] = 0.0
            m.w = torch.tensor(te.astype(float))
            m.fit(max_iter=600, verbose=False, tol=cfg["tol"] / 10, only=base_blocks)
        ll = m.posterior()[2]
        torch.save(m.state(), out / f"state_fold{k}.pt")
        m.item_table().to_csv(out / f"items_fold{k}.csv", index=False)
        m.cell_table().to_csv(out / f"cells_fold{k}.csv", index=False)
        say("fold", k, "held-out runs", int(te.sum()), "held-out loglik %.1f" % ll[te].sum(), "evaluations", ev1, "+", m.n_eval,
            "gradient norm %.3f" % g1, "seconds %.0f" % (time.time() - t1))

    if cfg["cv"] != "none" and args.stage in ("all", "fold"):
        full_state = torch.load(out / "state_full.pt")
        folds = sorted(np.unique(r[fold_column(cfg)].to_numpy()))
        for k in ([args.fold] if args.stage == "fold" else folds):
            one_fold(int(k), full_state)

    if args.stage in ("all", "collect"):
        if cfg["cv"] != "none":
            folds = sorted(np.unique(r[fold_column(cfg)].to_numpy()))
            torch.save({int(k): torch.load(out / f"state_fold{k}.pt") for k in folds}, out / "state_folds.pt")
        res, nobs = fold_table(args.name)
        if cfg["cv"] != "none":
            has = res.n_items > 0
            say("held-out log-likelihood total %.1f over %d runs with scores; per score %.4f" % (res.ll[has].sum(), int(has.sum()), res.ll[has].sum() / nobs))
        say("runs outside deployment without a scored deployment run of the same agent on the task (no amount):", int((~res.anchored).sum()))
    say("done", args.stage, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds %.0f" % (time.time() - t0))


if __name__ == "__main__":
    main()
