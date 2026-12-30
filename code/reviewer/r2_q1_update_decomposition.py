"""Reviewer 2, Q1 (Code11, part 2): where does the help between modes come from?

  "What mathematical feature of the deep factorization compresses emergence
   spread?"  (Q1)

The paper's deep ODE, written in the eigenbasis of M (see r2_q1_sharing_ablation),
has private first-layer rows z_k = q_k^T W_0 and hidden layers W_1 .. W_{N-1}
shared by every mode.  Mode k's output e_k = q_k^T E = z_k F (F = W_1 ... W_{N-1})
changes as

    de_k/dt = -g_k F^T F  -  sum_l sum_m (p_k^l . p_m^l) g_m S_l^T S_l,

where g_m = lambda_m e_m - b_m is mode m's gradient, p_m^l = z_m W_1 ... W_{l}
is mode m's input to hidden layer l+1, and S_l is the product of the layers
after it.  The first term and the m = k terms are mode k's OWN update; the
m != k terms are what other modes' updates of the shared layers do to mode k.
They split into modes of the same law (WITHIN) and modes of other laws (OTHER).
The three parts add up exactly to de_k/dt (checked against the ODE itself).

Error changes (signed, so interference shows up as positive):
  per mode   d(1/2 ||e_k - e*_k||^2)/dt = r_k . de_k/dt, r_k = e_k - e*_k
  per law    the sum over the law's own modes (Exp. 1 laws use disjoint tokens, so
             every mode belongs to one law).  The law's composition residual
             ell^T E is not used: it is zero at E* and near zero at the start, so
             it measures nothing monotone.

Rates are evaluated every DECOMP_EVERY epochs along the shared ODE (RK4, 8
substeps, which reproduces the stored t*), and integrated (trapezoid) up to
each law's emergence.  The integral of the three parts is checked against the
actual change in the error.  Correlations are left to later analysis: this
saves per-mode and per-law contributions and t*.

  usage:  python r2_q1_update_decomposition.py --worlds 0-9 --nproc 4
          python r2_q1_update_decomposition.py --summarize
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
import r2_q1_sharing_ablation as sa  # noqa: E402
from r2_q1_shared_gain import t_stars  # noqa: E402
from relspec import System, models, worlds  # noqa: E402
from relspec.config import override  # noqa: E402
from relspec.measure import law_plan  # noqa: E402

_trapz = getattr(np, "trapezoid", None) or np.trapz
NAME = "r2_q1_update_decomposition"
QUESTION = sa.QUESTION
DEPTHS = (2, 3)
DECOMP_EVERY = 5      # epochs between evaluations of the decomposition
SOURCES = ("own", "within", "other")


def decompose(m, own_law):
    """de_k/dt split into own / within-law / other-law parts (each P x d), plus
    the direct ODE value for the check.  Shared condition (one group)."""
    Z, Ls = m.state[0], [L[0] for L in m.state[1:]]
    n = len(Ls)
    suf = [None] * n
    s = None
    for l in range(n - 1, 0, -1):
        s = Ls[l] if s is None else Ls[l] @ s
        suf[l - 1] = s
    F = Ls[0] if suf[0] is None else Ls[0] @ suf[0]
    E = Z @ F
    Gm = m.lam[:, None] * E - m.b
    same = own_law[:, None] == own_law[None, :]
    eye = np.eye(len(Z), dtype=bool)
    parts = {"own": -(Gm @ (F.T @ F)), "within": 0.0, "other": 0.0}
    p = Z
    for l in range(n):
        K = np.eye(F.shape[1]) if suf[l] is None else suf[l].T @ suf[l]
        Pi = p @ p.T                                   # p_k . p_m
        GK = Gm @ K
        parts["own"] = parts["own"] - (np.diag(Pi)[:, None] * GK)
        parts["within"] = parts["within"] - (np.where(same & ~eye, Pi, 0.0) @ GK)
        parts["other"] = parts["other"] - (np.where(~same, Pi, 0.0) @ GK)
        if l + 1 < n:
            p = p @ Ls[l]
    # direct: de_k = dZ_k F + sum_l p_k^l dL_l S_l from the ODE itself
    d = m.rhs(m.state)
    direct = d[0] @ F
    p = Z
    for l in range(n):
        dL = d[l + 1][0]
        direct = direct + p @ (dL if suf[l] is None else dL @ suf[l])
        if l + 1 < n:
            p = p @ Ls[l]
    return parts, direct, E


def run_cell(spec):
    seed, N = spec
    path = os.path.join(cell_dir(NAME), "w%03d_d%d.npz" % (seed, N))
    if os.path.exists(path):
        return spec, "cached"
    S = override(init_seed=1000 + seed, eval_every=worlds.F1_EVERY[N])
    w = worlds.emergence_world(seed)
    s = System.build(w, settings=S)
    plan = law_plan(w, worlds.held_composites(w))
    laws = list(plan["names"])
    own_law, _ = sa.mode_law(w, s, laws)
    lr = s.lr(N, settings=S)
    b = s.Q.T @ (s.A.T @ s.C)
    m = sa.Grouped([x.copy() for x in models.make_model(w, N, S).W], s.Q, s.evals_M, b,
                   np.zeros(w.P, int))
    Estar_m = s.Q.T @ s.Estar
    Lsum = (own_law[None, :] == np.arange(len(laws))[:, None]).astype(float)   # 16 x P
    every, sub, epochs = worlds.F1_EVERY[N], sa.SUBSTEPS, worlds.F1_EPOCHS[N]
    h = lr / sub

    ep_dec, rate_mode, rate_law, err_mode, err_law, chk = [], [], [], [], [], []
    ep_ev, Es = [], []

    def record(e):
        parts, direct, Em = decompose(m, own_law)
        R = Em - Estar_m                                          # r_k
        tot = parts["own"] + parts["within"] + parts["other"]
        chk.append(float(np.abs(tot - direct).max() / (np.abs(direct).max() + 1e-300)))
        rm = np.stack([np.sum(R * parts[k], 1) for k in SOURCES], 1)   # P x 3
        rl = Lsum @ rm                                            # 16 x 3, summed over the law's modes
        ep_dec.append(float(e))
        rate_mode.append(lr * rm)                                 # per epoch
        rate_law.append(lr * rl)
        err_mode.append(0.5 * np.sum(R * R, 1))
        err_law.append(Lsum @ err_mode[-1])
        if e % every == 0:
            ep_ev.append(float(e))
            Es.append(s.Q @ Em)

    record(0)
    for e in range(1, epochs + 1):
        for _ in range(sub):
            m.step(h)
        if e % DECOMP_EVERY == 0:
            record(e)
    ep_dec = np.array(ep_dec)
    t = t_stars(w, s, plan, laws, np.array(ep_ev), Es, S)
    rate_mode, rate_law = np.array(rate_mode), np.array(rate_law)    # T x P x 3, T x 16 x 3
    err_mode, err_law = np.array(err_mode), np.array(err_law)

    def integ(rate, upto):
        """Trapezoid of rate (T x 3) from 0 to `upto` epochs."""
        k = int(np.searchsorted(ep_dec, upto, side="right"))
        return _trapz(rate[:k], ep_dec[:k], axis=0) if k > 1 else np.zeros(3)

    t_end = np.where(np.isfinite(t), t, ep_dec[-1])
    law_int = np.array([integ(rate_law[:, j], t_end[j]) for j in range(len(laws))])
    law_change = np.array([np.interp(t_end[j], ep_dec, err_law[:, j]) - err_law[0, j]
                           for j in range(len(laws))])
    mode_t = np.array([t_end[j] if j < len(laws) else t_end.max() for j in own_law])
    mode_int = np.array([integ(rate_mode[:, k], mode_t[k]) for k in range(w.P)])
    mode_change = np.array([np.interp(mode_t[k], ep_dec, err_mode[:, k]) - err_mode[0, k]
                            for k in range(w.P)])
    # law-level time series on the 25-epoch grid, for later analysis
    pick = np.isin(ep_dec, np.array(ep_ev))
    np.savez_compressed(path + ".tmp.npz", seed=seed, depth=N, laws=np.array(laws), t=t,
                        own_law=own_law, lam=s.evals_M, law_int=law_int,
                        law_change=law_change, law_err0=err_law[0], mode_int=mode_int,
                        mode_change=mode_change, mode_err0=err_mode[0],
                        sum_check_max=float(max(chk)), ep_series=ep_dec[pick],
                        law_rate_series=rate_law[pick], law_err_series=err_law[pick])
    os.replace(path + ".tmp.npz", path)
    return spec, "done"


def summarize():
    files = sorted(f for f in glob.glob(os.path.join(glob.escape(cell_dir(NAME)), "w*.npz"))
                   if ".tmp" not in f)
    if not files:
        raise SystemExit("no cells yet")
    ref = np.load(result("_timing_summary.npz"), allow_pickle=True)
    C = {}
    for f in files:
        z = np.load(f)
        C.setdefault(int(z["depth"]), []).append(z)
    rep = ["Shared condition (the paper's ODE), Exp. 1 worlds, paper settings. Each law's "
           "composition-error change up to its emergence is split into its modes' own "
           "updates, help from other modes of the same law, and help from modes of other "
           "laws, all through the shared hidden layers. Values are fractions of the law's "
           "total error change up to t* (own + within + other = 1 up to integration "
           "error); a positive fraction helped reduce the error (assistance), a negative "
           "one pushed it up (interference).", "",
           "| Depth | Worlds | Own, median (range) | Within law, median (range) | Other laws, "
           "median (range) | Laws where other laws interfere | Max sum check (instantaneous) "
           "| Max integration error | t* vs stored full-ODE t*, max abs diff (epochs) |",
           "|" + "---|" * 9]
    summ, rows = {}, []
    for N in sorted(C):
        Z = C[N]
        fr, ierr, dt = [], [], []
        for z in Z:
            li, lc = z["law_int"], z["law_change"]
            fr.append(li / li.sum(1, keepdims=True))
            ierr.append(np.abs(li.sum(1) - lc) / np.abs(lc))
            dt.append(np.nanmax(np.abs(z["t"] - ref["d%d_pred" % N][int(z["seed"])])))
            for j, l in enumerate(z["laws"]):
                rows.append(dict(seed=int(z["seed"]), depth=N, law=str(l), t=z["t"][j],
                                 own=li[j, 0], within=li[j, 1], other=li[j, 2],
                                 change=lc[j], err0=z["law_err0"][j]))
        fr = np.concatenate(fr)
        S_ = dict(worlds=len(Z),
                  own=[float(np.median(fr[:, 0])), float(fr[:, 0].min()), float(fr[:, 0].max())],
                  within=[float(np.median(fr[:, 1])), float(fr[:, 1].min()), float(fr[:, 1].max())],
                  other=[float(np.median(fr[:, 2])), float(fr[:, 2].min()), float(fr[:, 2].max())],
                  other_interferes=int((fr[:, 2] < 0).sum()), n_laws=int(len(fr)),
                  sum_check=float(max(z["sum_check_max"] for z in Z)),
                  integ_err=float(np.max(np.concatenate(ierr))),
                  t_vs_stored=float(np.max(dt)))
        summ["N%d" % N] = S_
        f3 = lambda v: "%.2f (%.2f to %.2f)" % tuple(v)
        rep.append("| N = %d | %d | %s | %s | %s | %d/%d | %.1e | %.1e | %.0f |" % (
            N, S_["worlds"], f3(S_["own"]), f3(S_["within"]), f3(S_["other"]),
            S_["other_interferes"], S_["n_laws"], S_["sum_check"], S_["integ_err"],
            S_["t_vs_stored"]))
    rep += ["", "Fractions use the law's mode error, the sum over its modes of ||e_k - e*_k||^2 / 2. "
            "A negative fraction means that source pushed the law's error up (interference). "
            "Per-mode contributions, law time series and t* are in the cells for later "
            "correlation analysis."]
    write_outputs(NAME, "Reviewer 2, Q1: decomposition of the updates (Code11, part 2)",
                  QUESTION, rep, summ, rows, "Exp. 1 worlds rebuilt, initial weights from "
                  "`models.make_model`; the paper's ODE integrated in the mode basis")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-9")
    ap.add_argument("--depths", default="2,3")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv if argv is not None else [])
    if not a.summarize:
        lo, hi = (int(x) for x in a.worlds.split("-"))
        specs = [(s, int(N)) for N in a.depths.split(",") for s in range(lo, hi + 1)]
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
