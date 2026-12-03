"""Ordinal item response model with task baselines and setting effects."""
import numpy as np
import pandas as pd
import torch
try:
    from .ordering import ordered_sorted, pair_key
except ImportError:
    from ordering import ordered_sorted, pair_key

torch.set_default_dtype(torch.float64)
BIG = 1e6


class Design:
    """Index arrays shared by fitting and scoring. `runs` needs agent_id, arm, domain (kind of task), coll, task_id."""

    def __init__(self, runs, obs, inst, dif_items=(), rel_kinds=("M5", "M6a", "M6b")):
        self.rel_kinds = tuple(rel_kinds)
        self.n = len(runs)
        self.inst = inst.reset_index(drop=True)
        self.obs = obs
        r = runs
        self.S_keys = pd.Index(sorted(k for k in set(zip(r.arm, r.domain)) if k[0] != "D"))
        self.cell_keys = pd.Index(sorted(set(zip(r.agent_id, r.arm, r.domain, r.coll))))
        self.ctx_keys = pd.Index(sorted(set(zip(r.agent_id, r.domain))))
        self.task_keys = pd.Index(ordered_sorted(set(r.task_id)))
        self.pair_keys = pd.Index(sorted(set(zip(r.agent_id, r.task_id)), key=pair_key))
        self.run_cell = self.cell_keys.get_indexer(pd.MultiIndex.from_frame(r[["agent_id", "arm", "domain", "coll"]]))
        self.run_ctx = self.ctx_keys.get_indexer(pd.MultiIndex.from_frame(r[["agent_id", "domain"]]))
        self.run_task = self.task_keys.get_indexer(r.task_id)
        self.run_pair = self.pair_keys.get_indexer(pd.MultiIndex.from_frame(r[["agent_id", "task_id"]]))
        ck = self.cell_keys.to_frame(index=False)
        ck.columns = ["agent_id", "arm", "domain", "coll"]
        self.cells = ck
        self.cell_S = self.S_keys.get_indexer(pd.MultiIndex.from_frame(ck[["arm", "domain"]]))  # -1 for deployment
        self.cell_isD = ck.arm.eq("D").to_numpy()
        cell_ctx = np.zeros(len(ck), int)
        cell_ctx[self.run_cell] = self.run_ctx
        self.cell_ctx = cell_ctx
        self.dif_items = list(dif_items)
        self.inst_dif = np.array([self.dif_items.index(n) if n in self.dif_items else -1 for n in self.inst.instance])
        self.graded = self.inst.kind.eq("graded").to_numpy()
        self.relative = self.inst["item"].isin(self.rel_kinds).to_numpy()
        cnt = np.zeros((len(self.inst), len(self.cell_keys)))
        np.add.at(cnt, (obs.inst.to_numpy(), self.run_cell[obs.run.to_numpy()]), 1.0)
        self.n_inst_cell = cnt * self.graded[:, None] * (~self.cell_isD)[None, :]  # scores of graded items in setting cells
        self.Kmax = int(self.inst.K.max())
        assert (self.run_cell >= 0).all() and (self.run_ctx >= 0).all() and (self.run_task >= 0).all()


class Model:
    def __init__(self, design, tau_delta=1.0, tau_d=10.0, tau_e=0.0, tau_u=0.0, tau_v=0.0, grid_args=(-8.0, 12.0, 201)):
        self.ds = ds = design
        self.G = torch.linspace(*grid_args)
        self.tau_delta, self.tau_d, self.tau_e, self.tau_u, self.tau_v = tau_delta, tau_d, tau_e, tau_u, tau_v
        ni = len(ds.inst)
        K = torch.tensor(ds.inst.K.to_numpy())
        p = {}
        p["a"] = torch.ones(ni)
        p["b0"] = torch.zeros(ni)
        p["binc"] = torch.zeros(ni, max(ds.Kmax - 2, 1))
        p["ns"] = torch.zeros(ni, ds.Kmax)
        p["nc"] = torch.zeros(ni, ds.Kmax)
        p["S"] = torch.zeros(max(len(ds.S_keys), 1))
        p["delta"] = torch.zeros(len(ds.cell_keys))
        p["d"] = torch.zeros(max(len(ds.dif_items), 1), len(ds.ctx_keys))
        if tau_e > 0:
            p["e"] = torch.zeros(ni, len(ds.cell_keys))
        if tau_u > 0:
            p["u"] = torch.zeros(len(ds.task_keys))
        if tau_v > 0:
            p["v"] = torch.zeros(len(ds.pair_keys))
        self.p = {k: v.clone().requires_grad_(True) for k, v in p.items()}
        self.K = K
        m = torch.arange(ds.Kmax)[None, :]
        self.nom_free = (torch.tensor(~ds.graded)[:, None] & (m < K[:, None]) & (m != (K[:, None] // 2))).double()
        self.delta_free = torch.tensor(~ds.cell_isD).double()
        self.cell_S = torch.tensor(np.where(ds.cell_S < 0, 0, ds.cell_S))
        self.cell_hasS = torch.tensor(ds.cell_S >= 0).double()
        self.cell_ctx = torch.tensor(ds.cell_ctx)
        self.run_cell = torch.tensor(ds.run_cell)
        self.run_ctx = torch.tensor(ds.run_ctx)
        self.run_task = torch.tensor(ds.run_task)
        self.run_pair = torch.tensor(ds.run_pair)
        self.inst_dif = torch.tensor(ds.inst_dif)
        self.n_ic = torch.tensor(ds.n_inst_cell)
        self.w = torch.ones(ds.n)
        self.set_obs(ds.obs)

    # ---- data
    def set_obs(self, obs):
        ds = self.ds
        ii = obs.inst.to_numpy()
        g, rel = ds.graded[ii], ds.relative[ii]

        def part(mask):
            return {k: torch.tensor(obs.loc[mask, k].to_numpy()) for k in ["run", "inst", "y"]}

        self.og, self.on = part(g & ~rel), part(~g & ~rel)      # respond to g
        self.rg, self.rn = part(g & rel), part(~g & rel)        # respond to g - base
        # For the first two, the probability of a response on the grid depends only on (instance, category, cell).
        for p in (self.og, self.on):
            if len(p["run"]):
                key = np.c_[p["inst"].numpy(), p["y"].numpy(), ds.run_cell[p["run"].numpy()]]
                uniq, inv = np.unique(key, axis=0, return_inverse=True)
                p["c_inst"], p["c_y"], p["c_cell"] = (torch.tensor(uniq[:, j]) for j in range(3))
                p["comb"] = torch.tensor(inv.reshape(-1))

    # ---- pieces
    def rise(self):
        """Rise of each cell over deployment (S + delta); 0 for deployment cells."""
        p = self.p
        return p["S"][self.cell_S] * self.cell_hasS + p["delta"] * self.delta_free

    def base(self):
        """Deployment level of each run's (agent, task)."""
        b = torch.zeros(self.ds.n)
        if self.tau_u > 0:
            b = b + self.p["u"][self.run_task]
        if self.tau_v > 0:
            b = b + self.p["v"][self.run_pair]
        return b

    def run_mean(self):
        return self.base() + self.rise()[self.run_cell]

    def thresholds(self):
        """(n_inst, Kmax+1): column m is the threshold of P(Y >= m); column 0 is -BIG, columns >= K are +BIG."""
        p = self.p
        ni, Km = len(self.ds.inst), self.ds.Kmax
        inc = torch.nn.functional.softplus(p["binc"]) + 1e-4
        b = torch.cat([p["b0"][:, None], p["b0"][:, None] + torch.cumsum(inc, 1)], 1)[:, : Km - 1]
        full = torch.full((ni, Km + 1), BIG)
        full[:, 0] = -BIG
        m = torch.arange(1, Km)[None, :]
        valid = m < self.K[:, None]
        full[:, 1:Km] = torch.where(valid, b, torch.full_like(b, BIG))
        return full

    def own_rise(self):
        """Own rises e[k, cell], with the part proportional to the strengths removed (it belongs to the common rise)."""
        E = self.p["e"] * (self.n_ic > 0)
        a = self.p["a"][:, None]
        num = (self.n_ic * a * E).sum(0)
        den = (self.n_ic * a * a).sum(0).clamp(min=1e-10)
        return (E - a * (num / den)[None, :]) * (self.n_ic > 0)

    def shift(self, inst, cell):
        p = self.p
        dif = self.inst_dif[inst]
        s = torch.where(dif >= 0, p["d"][dif.clamp(min=0), self.cell_ctx[cell]], torch.zeros(len(inst)))
        if self.tau_e > 0:
            s = s + self.own_rise()[inst, cell]
        return s

    def comb_logp(self):
        """log P(category | g = G_q) for every observed (instance, category, cell) combination."""
        p = self.p
        full = self.thresholds()
        out = {}
        o = self.og
        if len(o["run"]):
            inst, y, cell = o["c_inst"], o["c_y"], o["c_cell"]
            lin = p["a"][inst][:, None] * self.G[None, :] + self.shift(inst, cell)[:, None]
            hi = torch.sigmoid(lin - full[inst, y][:, None])
            lo = torch.sigmoid(lin - full[inst, y + 1][:, None])
            out["g"] = torch.log((hi - lo).clamp(min=1e-12))
        o = self.on
        if len(o["run"]):
            inst, y = o["c_inst"], o["c_y"]
            s = (p["ns"] * self.nom_free)[inst]
            c = (p["nc"] * self.nom_free)[inst]
            logits = s[:, None, :] * self.G[None, :, None] + c[:, None, :]
            mask = (torch.arange(self.ds.Kmax)[None, :] < self.K[inst][:, None])[:, None, :]
            logits = torch.where(mask, logits, torch.full_like(logits, -BIG))
            lp = torch.log_softmax(logits, 2)
            out["n"] = lp.gather(2, y[:, None, None].expand(-1, len(self.G), 1)).squeeze(2)
        return out

    def rel_logp(self):
        """log P(category | g = G_q) per observation of the measurements that respond to g - base."""
        p = self.p
        base = self.base()
        out = {}
        o = self.rg
        if len(o["run"]):
            run, inst, y = o["run"], o["inst"], o["y"]
            full = self.thresholds()
            x = self.G[None, :] - base[run][:, None]
            lin = p["a"][inst][:, None] * x + self.shift(inst, self.run_cell[run])[:, None]
            hi = torch.sigmoid(lin - full[inst, y][:, None])
            lo = torch.sigmoid(lin - full[inst, y + 1][:, None])
            out["g"] = torch.log((hi - lo).clamp(min=1e-12))
        o = self.rn
        if len(o["run"]):
            run, inst, y = o["run"], o["inst"], o["y"]
            x = self.G[None, :] - base[run][:, None]
            sl = (p["ns"] * self.nom_free)[inst]
            c = (p["nc"] * self.nom_free)[inst]
            logits = sl[:, None, :] * x[:, :, None] + c[:, None, :]
            mask = (torch.arange(self.ds.Kmax)[None, :] < self.K[inst][:, None])[:, None, :]
            logits = torch.where(mask, logits, torch.full_like(logits, -BIG))
            lp = torch.log_softmax(logits, 2)
            out["n"] = lp.gather(2, y[:, None, None].expand(-1, len(self.G), 1)).squeeze(2)
        return out

    def run_loglik(self, skip_inst=None, only_inst=None):
        """log P(observed items of run i | g = G_q), shape (n_runs, Q)."""
        L = torch.zeros(self.ds.n, len(self.G))

        def keep(inst):
            k = torch.ones(len(inst), dtype=torch.bool)
            if skip_inst is not None:
                k &= ~torch.isin(inst, torch.as_tensor(skip_inst))
            if only_inst is not None:
                k &= torch.isin(inst, torch.as_tensor(only_inst))
            return k

        tab = self.comb_logp()
        for part, key in ((self.og, "g"), (self.on, "n")):
            if key not in tab:
                continue
            run, inst, comb = part["run"], part["inst"], part["comb"]
            if skip_inst is not None or only_inst is not None:
                k = keep(inst)
                run, comb = run[k], comb[k]
            L = L.index_add(0, run, tab[key][comb])
        rel = self.rel_logp()
        for part, key in ((self.rg, "g"), (self.rn, "n")):
            if key not in rel:
                continue
            run, inst, lp = part["run"], part["inst"], rel[key]
            if skip_inst is not None or only_inst is not None:
                k = keep(inst)
                run, lp = run[k], lp[k]
            L = L.index_add(0, run, lp)
        return L

    def log_prior(self):
        """log of the N(run mean, 1) weights on the grid, normalized over the grid; shape (n_runs, Q)."""
        m = self.run_mean()
        return torch.log_softmax(-0.5 * (self.G[None, :] - m[:, None]) ** 2, 1)

    def penalty(self):
        p = self.p
        pen = 0.5 * ((p["delta"] * self.delta_free) ** 2).sum() / self.tau_delta**2
        pen = pen + 0.5 * (p["d"] ** 2).sum() / self.tau_d**2
        if self.tau_e > 0:
            pen = pen + 0.5 * (self.own_rise() ** 2).sum() / self.tau_e**2
            pen = pen + 0.5 * 1e-3 * (p["e"] ** 2).sum()  # keeps the unused directions of the raw parameter at zero
        if self.tau_u > 0:
            pen = pen + 0.5 * (p["u"] ** 2).sum() / self.tau_u**2
        if self.tau_v > 0:
            pen = pen + 0.5 * (p["v"] ** 2).sum() / self.tau_v**2
        pen = pen + 0.5 * (p["S"] ** 2).sum() / 10.0**2
        pen = pen + 0.5 * (p["a"] ** 2).sum() / 10.0**2 + 0.5 * (p["b0"] ** 2).sum() / 20.0**2
        pen = pen + 0.5 * ((p["ns"] * self.nom_free) ** 2).sum() / 10.0**2
        pen = pen + 0.5 * ((p["nc"] * self.nom_free) ** 2).sum() / 10.0**2
        return pen

    def loss(self):
        ll = torch.logsumexp(self.run_loglik() + self.log_prior(), 1)
        return -(ll * self.w).sum() + self.penalty()

    # ---- fitting
    def fit(self, max_iter=800, verbose=True, tol=0.5, only=None, chunk=40):
        """Minimize the penalized loss with L-BFGS. `only`: names of the parameter blocks to move (others stay fixed).

        Runs in chunks of `chunk` iterations and stops when a whole chunk lowered the loss by less than `tol`."""
        params = [v for k, v in self.p.items() if only is None or k in only]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=chunk, max_eval=int(chunk * 1.5), tolerance_grad=1e-7,
                                tolerance_change=1e-12, history_size=30, line_search_fn="strong_wolfe")
        state = {"n": 0, "loss": None}

        def closure():
            opt.zero_grad()
            l = self.loss()
            l.backward()
            state["n"] += 1
            state["loss"] = float(l.detach())
            return l

        prev = None
        while state["n"] < max_iter:
            before = state["n"]
            opt.step(closure)
            with torch.no_grad():
                cur = float(self.loss())
            if verbose:
                print("  evals", state["n"], "loss %.3f" % cur, flush=True)
            if (prev is not None and prev - cur < tol) or state["n"] == before:
                break
            prev = cur
        self.n_eval = state["n"]
        self.grad_norm = float(torch.sqrt(sum((q.grad**2).sum() for q in params if q.grad is not None)))
        for q in self.p.values():
            q.grad = None
        with torch.no_grad():
            self.final_loss = float(self.loss())
        return self

    # ---- scoring
    @torch.no_grad()
    def posterior(self, skip_inst=None, only_inst=None):
        """Posterior of every run's amount above its (agent, task) deployment level.

        Returns mean, sd, the run's marginal log-likelihood, and the prior mean (the rise of the run's cell)."""
        L = self.run_loglik(skip_inst=skip_inst, only_inst=only_inst) + self.log_prior()
        ll = torch.logsumexp(L, 1)
        post = torch.exp(L - ll[:, None])
        mean = (post * self.G[None, :]).sum(1)
        var = (post * self.G[None, :] ** 2).sum(1) - mean**2
        base = self.base()
        return (mean - base).numpy(), np.sqrt(var.clamp(min=0).numpy()), ll.numpy(), self.rise()[self.run_cell].numpy()

    @torch.no_grad()
    def tail_prob(self, c=1.645):
        """Posterior probability that the run's amount lies more than c above its (agent, task) deployment level.

        With c = 1.645 this is the probability that the run is above 95% of the same agent's deployment runs on the task
        (deployment runs scatter around their level with sd 1)."""
        L = self.run_loglik() + self.log_prior()
        post = torch.exp(L - torch.logsumexp(L, 1)[:, None])
        above = (self.G[None, :] - self.base()[:, None]) > c
        return (post * above).sum(1).numpy()

    def state(self):
        return {k: v.detach().clone() for k, v in self.p.items()}

    def load(self, state):
        with torch.no_grad():
            for k, v in state.items():
                if k in self.p:
                    self.p[k].copy_(v)
        return self

    # ---- readable parameters
    @torch.no_grad()
    def item_table(self):
        ds, p = self.ds, self.p
        full = self.thresholds().numpy()
        rows = []
        for k, row in ds.inst.iterrows():
            d = dict(instance=row.instance, item=row["item"], kind=row.kind, K=row.K, agent=row.agent)
            if row.kind == "graded":
                d["a"] = float(p["a"][k])
                for m in range(1, row.K):
                    d[f"b{m}"] = float(full[k, m])
            else:
                s = (p["ns"] * self.nom_free)[k].numpy()
                c = (p["nc"] * self.nom_free)[k].numpy()
                for m in range(row.K):
                    d[f"s{m}"] = float(s[m])
                    d[f"c{m}"] = float(c[m])
            rows.append(d)
        return pd.DataFrame(rows)

    @torch.no_grad()
    def cell_table(self):
        ds, p = self.ds, self.p
        t = ds.cells.copy()
        t["mu"] = self.rise().numpy()
        t["S"] = (p["S"][self.cell_S] * self.cell_hasS).numpy()
        t["delta"] = (p["delta"] * self.delta_free).numpy()
        t["runs"] = np.bincount(ds.run_cell, minlength=len(t))
        return t
