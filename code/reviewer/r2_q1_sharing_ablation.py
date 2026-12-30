"""Reviewer 2, Q1 (Code11): does sharing the hidden layers between modes cause
the extra compression of emergence spread at depth?

  "What mathematical feature of the deep factorization compresses emergence
   spread?"  (Q1)

In the eigenbasis of M = A^T A the loss separates by mode,

    L = sum_k  1/2 lambda_k ||e_k - e*_k||^2 + const,   e_k = q_k^T E,

so modes interact ONLY through the d x d layers W_1 .. W_{N-1}, which every
mode multiplies (the first layer's rows z_k = q_k^T W_0 are already private).
This script integrates the paper's full vector ODE (theory.ode_rhs, rewritten
in the mode basis) with the d x d layers shared within groups of modes:

  shared      one group: the paper's ODE.  Checked against the stored
              full-ODE t* (`results/_timing_summary.npz`, d{N}_pred).
  private     every mode has its own copy of W_1 .. W_{N-1}
  within_law  the modes of each law share one copy; modes of different laws
              share nothing

Every copy starts from the network's own initial weights, so each mode keeps
its initial embedding row, its target and its eigenvalue; only the coupling
changes.  The group update is the sum of its modes' contributions, so the
shared case is exactly Eq. 23.  Same lr and emergence criterion as the paper, RK4 with 8 substeps per
epoch (the paper uses 32 at N = 3; 8 gives identical t*) (Exp. 1, eval every 25 epochs).

  usage:  python r2_q1_sharing_ablation.py --worlds 0-4 --nproc 4
          python r2_q1_sharing_ablation.py --summarize
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import glob  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from common import cell_dir, write_outputs  # noqa: E402
from _paths import result  # noqa: E402
import r2_w2_depth_controls as dc  # noqa: E402
from r2_q1_shared_gain import t_stars  # noqa: E402
from relspec import System, models, worlds  # noqa: E402
from relspec.config import override  # noqa: E402
from relspec.measure import law_plan  # noqa: E402

NAME = "r2_q1_sharing_ablation"
QUESTION = ("Q1, 'What mathematical feature of the deep factorization compresses "
            "emergence spread?' (with W2)")
CONDS = ("shared", "within_law", "private")
DEPTHS = (2, 3)
SUBSTEPS = 8   # RK4 substeps per epoch; at N = 3 the paper uses 32, and 8 gives the
               # identical shared-model t* (world 1: max difference 0 epochs)
EXTEND = {"shared": 1, "within_law": 4, "private": 4}   # x the paper's epoch budget


def mode_law(world, system, laws):
    """Group index per mode: the law whose tokens hold most of the mode's mass
    (Exp. 1 laws use disjoint tokens, so the eigenvectors are block-local)."""
    ti = world.tok_index
    own = np.full(world.P, -1)
    for j, name in enumerate(laws):
        law = world.law(name)
        toks = set(worlds.law_entities(world, law)) | {law.x_rel, law.y_rel, law.z_rel}
        for t in toks:
            own[ti[t]] = j
    Q2 = system.Q ** 2
    mass = np.stack([Q2[own == j].sum(0) for j in range(len(laws))] + [Q2[own < 0].sum(0)])
    return mass.argmax(0), float(mass.max(0).min())


class Grouped:
    """Deep linear chain per mode in the eigenbasis, with layers 1..N-1 shared
    within groups.  State: Z (P x d) first-layer rows, L[l] (G x d x d)."""

    def __init__(self, Ws, Q, lam, b, groups):
        self.lam, self.b = lam, b                      # b_k = q_k^T A^T C (P x d)
        self.g = np.asarray(groups)
        self.G = int(self.g.max()) + 1
        self.onehot = np.zeros((self.G, len(self.g)))
        self.onehot[self.g, np.arange(len(self.g))] = 1.0
        self.private = self.G == len(self.g) and np.array_equal(self.g, np.arange(len(self.g)))
        self.state = [Q.T @ Ws[0]] + [np.repeat(W[None], self.G, axis=0) for W in Ws[1:]]

    def rhs(self, S):
        """Eq. 23 (theory.ode_rhs) in the mode basis, with grouped hidden layers.
        Ls[l] is W_{l+1}; mode k uses copy g(k) of every hidden layer."""
        Z, Ls = S[0], S[1:]
        n = len(Ls)
        # suffix products per group: suf[l] = Ls[l+1] ... Ls[n-1] (None for the last)
        suf = [None] * n
        s = None
        for l in range(n - 1, 0, -1):
            s = Ls[l] if s is None else Ls[l] @ s
            suf[l - 1] = s
        full = Ls[0] if suf[0] is None else Ls[0] @ suf[0]       # Ls[0] ... Ls[n-1]
        Fk = full[self.g]                                        # P x d x d
        E = np.einsum("kd,kde->ke", Z, Fk)
        Gm = self.lam[:, None] * E - self.b                      # q_k^T (M E - B)
        out = [-np.einsum("ke,kde->kd", Gm, Fk)]                 # -g_k full^T
        p = Z                                                    # running prefix row per mode
        for l in range(n):
            Tk = p[:, :, None] * Gm[:, None, :]                  # p_k^T g_k per mode
            Tg = Tk if self.private else (self.onehot @ Tk.reshape(len(Tk), -1)).reshape(
                self.G, Tk.shape[1], Tk.shape[2])                # summed within groups
            out.append(-(Tg if suf[l] is None else Tg @ np.swapaxes(suf[l], 1, 2)))
            if l + 1 < n:
                p = np.einsum("kd,kde->ke", p, Ls[l][self.g])
        return out

    def embedding_modes(self, S=None):
        S = self.state if S is None else S
        Z, Ls = S[0], S[1:]
        X = Z
        for L in Ls:
            X = np.einsum("kd,kde->ke", X, L[self.g])
        return X                                       # q_k^T E, P x d

    def step(self, h):
        S = self.state
        k1 = self.rhs(S)
        k2 = self.rhs([S[i] + 0.5 * h * k1[i] for i in range(len(S))])
        k3 = self.rhs([S[i] + 0.5 * h * k2[i] for i in range(len(S))])
        k4 = self.rhs([S[i] + h * k3[i] for i in range(len(S))])
        self.state = [S[i] + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
                      for i in range(len(S))]


def run_one(w, s, plan, laws, S, N, groups):
    lr = s.lr(N, settings=S)
    Ws = models.make_model(w, N, S).W
    b = s.Q.T @ (s.A.T @ s.C)
    m = Grouped([x.copy() for x in Ws], s.Q, s.evals_M, b, groups)
    return m, lr


CHUNK = 2000   # epochs between checks of whether every law has emerged


def integrate(m, s, lr, epochs, every, sub, S, done=None):
    """RK4 at the paper's substeps; stops early once `done(ep, Es)` is true
    (checked every CHUNK epochs), else at `epochs`."""
    h = lr / sub
    E = s.Q @ m.embedding_modes()
    ep, Es, loss = [0.0], [E], [s.loss(E)]
    for e in range(1, epochs + 1):
        for _ in range(sub):
            m.step(h)
        if e % every == 0:
            E = s.Q @ m.embedding_modes()
            if not np.all(np.isfinite(E)):
                break
            ep.append(float(e))
            Es.append(E)
            loss.append(s.loss(E))
        if done is not None and e % CHUNK == 0 and done(np.array(ep), Es):
            break
    return np.array(ep), Es, np.array(loss)


def run_cell(spec):
    seed, N, cond = spec
    path = os.path.join(cell_dir(NAME), "w%03d_d%d_%s.npz" % (seed, N, cond))
    if os.path.exists(path):
        return spec, "cached"
    S = override(init_seed=1000 + seed, eval_every=worlds.F1_EVERY[N])
    w = worlds.emergence_world(seed)
    s = System.build(w, settings=S)
    plan = law_plan(w, worlds.held_composites(w))
    laws = list(plan["names"])
    own, purity = mode_law(w, s, laws)
    groups = {"shared": np.zeros(w.P, int), "private": np.arange(w.P),
              "within_law": own}[cond]
    m, lr = run_one(w, s, plan, laws, S, N, groups)
    every = worlds.F1_EVERY[N]
    def done(ep, Es):
        t = t_stars(w, s, plan, laws, ep, Es, S)
        return bool(np.all(np.isfinite(t)))
    ep, Es, loss = integrate(m, s, lr, EXTEND[cond] * worlds.F1_EPOCHS[N], every,
                             min(S.substeps(N), SUBSTEPS), S, done=None if cond == "shared" else done)
    t = t_stars(w, s, plan, laws, ep, Es, S)
    np.savez_compressed(path + ".tmp.npz", seed=seed, depth=N, cond=cond, laws=np.array(laws),
                        t=t, epochs=ep, loss=loss, n_groups=int(groups.max()) + 1,
                        purity=purity)
    os.replace(path + ".tmp.npz", path)
    return spec, "done"


def sign_p(k, n):
    """Two-sided exact binomial (sign test) p-value for k of n at p = 1/2."""
    from math import comb
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
    return float(min(1.0, 2 * tail))


def logr2(o, p):
    m = np.isfinite(o) & np.isfinite(p)
    o, p = np.log10(o[m]), np.log10(p[m])
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)) if m.sum() > 2 else np.nan


def corr(o, p):
    m = np.isfinite(o) & np.isfinite(p)
    return float(np.corrcoef(np.log10(o[m]), np.log10(p[m]))[0, 1]) if m.sum() > 2 else np.nan


def summarize():
    files = sorted(f for f in glob.glob(os.path.join(glob.escape(cell_dir(NAME)), "w*.npz"))
                   if ".tmp" not in f)
    if not files:
        raise SystemExit("no cells yet")
    ref = np.load(result("_timing_summary.npz"), allow_pickle=True)
    laws = [str(x) for x in ref["laws"]]
    C = {}
    for f in files:
        z = np.load(f)
        assert list(z["laws"]) == laws
        C.setdefault((int(z["depth"]), str(z["cond"])), {})[int(z["seed"])] = z
    rep = ["Exp. 1 worlds, paper settings. Each condition integrates the full vector ODE "
           "in the mode basis; only which modes share the hidden d x d layers changes. "
           "Spread ratio (the paper's statistic) = max / min over laws of the median t* "
           "across worlds. Cells: "
           "condition value, with the network in brackets where shown.", "",
           "| Depth | Condition | Worlds | Spread (net) | R² log t* vs net | corr log t* vs net "
           "| median t* / net | median t* / shared | Law-worlds reached | loss at net's last "
           "law t*, median |", "|" + "---|" * 10]
    summ, rows = {}, []
    for N in DEPTHS:
        base = C.get((N, "shared"), {})
        for cond in CONDS:
            Z = C.get((N, cond))
            if not Z:
                continue
            seeds = sorted(Z)
            T = np.array([Z[s]["t"] for s in seeds])
            net = ref["d%d_net" % N][seeds]
            pred = ref["d%d_pred" % N][seeds]
            Tsh = np.array([base[s]["t"] if s in base else np.full(16, np.nan) for s in seeds])
            tlast = np.nanmax(net, axis=1)
            lo = []
            for i, s in enumerate(seeds):
                ep, l = Z[s]["epochs"], Z[s]["loss"]
                lo.append(np.interp(tlast[i], ep, l))
            S_ = dict(worlds=len(seeds), spread=dc.spread(T)[0], spread_net=dc.spread(net)[0],
                      spread_pred=dc.spread(pred)[0], r2=logr2(net.ravel(), T.ravel()),
                      corr=corr(net.ravel(), T.ravel()),
                      ratio_net=float(np.nanmedian(T / net)),
                      ratio_shared=float(np.nanmedian(T / Tsh)),
                      reached=int(np.isfinite(T).sum()), total=int(T.size),
                      loss_at_net_end=float(np.median(lo)),
                      r2_shared_vs_pred=logr2(pred.ravel(), T.ravel()) if cond == "shared" else None,
                      n_groups=int(Z[seeds[0]]["n_groups"]),
                      purity=float(min(Z[s]["purity"] for s in seeds)))
            summ["N%d_%s" % (N, cond)] = S_
            rep.append("| N = %d | %s | %d | %.2f (%.2f) | %.3f | %.3f | %.2f | %.2f | %d/%d | %.2e |" % (
                N, cond, S_["worlds"], S_["spread"], S_["spread_net"], S_["r2"], S_["corr"],
                S_["ratio_net"], S_["ratio_shared"], S_["reached"], S_["total"],
                S_["loss_at_net_end"]))
            for i, s in enumerate(seeds):
                for j, l in enumerate(laws):
                    rows.append(dict(seed=s, depth=N, cond=cond, law=l, t=T[i, j],
                                     t_net=net[i, j], t_pred=pred[i, j]))
    # main test: paired per-world spread (max / min over the world's 16 laws)
    rep += ["", "**Paired test: per-world spread.** For each world, spread = max / min of t* over "
            "its 16 laws, under each condition. Ratio = condition spread / shared spread in the "
            "same world (> 1: less compressed than with full sharing). Sign test: worlds where "
            "the shared spread is the smaller one, with the two-sided binomial p-value.", "",
            "| Depth | Comparison | Worlds | Per-world spread, shared, median | Per-world spread, "
            "other condition, median | Paired ratio, median (range) | Worlds with shared smaller "
            "| Sign test p |", "|" + "---|" * 8]
    for N in DEPTHS:
        base = C.get((N, "shared"), {})
        for cond in ("private", "within_law"):
            Z = C.get((N, cond), {})
            seeds = sorted(set(Z) & set(base))
            if not seeds:
                continue
            ws = lambda t: np.nanmax(t) / np.nanmin(t)
            sh = np.array([ws(base[x]["t"]) for x in seeds])
            ot = np.array([ws(Z[x]["t"]) for x in seeds])
            ratio = ot / sh
            k, n = int((sh < ot).sum()), len(seeds)
            p = sign_p(k, n)
            summ["paired_N%d_%s" % (N, cond)] = dict(worlds=n, shared_median=float(np.median(sh)),
                                                    other_median=float(np.median(ot)),
                                                    ratio_median=float(np.median(ratio)),
                                                    ratio_range=[float(ratio.min()), float(ratio.max())],
                                                    shared_smaller=k, sign_p=p)
            rep.append("| N = %d | %s vs shared | %d | %.2f | %.2f | %.2f (%.2f to %.2f) | %d/%d | %.1e |" % (
                N, cond, n, np.median(sh), np.median(ot), np.median(ratio), ratio.min(),
                ratio.max(), k, n, p))
    chk = ["N = %d: R² %.4f" % (N, summ["N%d_shared" % N]["r2_shared_vs_pred"])
           for N in DEPTHS if "N%d_shared" % N in summ]
    rep += ["", "Check: the 'shared' condition against the paper's stored full-ODE t*: %s."
            % "; ".join(chk),
            "Groups: shared 1; within_law 16 laws (+1 for modes outside every law); "
            "private one per mode. Mode-to-law assignment purity (smallest share of a "
            "mode's mass on its own law): %.3f." % min(v["purity"] for v in summ.values() if "purity" in v)]
    write_outputs(NAME, "Reviewer 2, Q1: hidden-layer sharing ablation (Code11)", QUESTION,
                  rep, summ, rows, "Exp. 1 worlds rebuilt by `worlds.emergence_world`, initial "
                  "weights from `models.make_model`; stored t* from "
                  "`results/_timing_summary.npz`. New ODE integrations")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-4")
    ap.add_argument("--depths", default="2,3")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv if argv is not None else [])
    if not a.summarize:
        lo, hi = (int(x) for x in a.worlds.split("-"))
        specs = [(s, int(N), c) for c in a.conds.split(",") for N in a.depths.split(",")
                 for s in range(lo, hi + 1)]
        if a.nproc > 1:
            with Pool(a.nproc) as p:
                for sp, st in p.imap_unordered(run_cell, specs):
                    print(sp, st, flush=True)
        else:
            for sp in specs:
                print(*run_cell(sp), flush=True)
    summarize()


if __name__ == "__main__":
    main(sys.argv[1:])
