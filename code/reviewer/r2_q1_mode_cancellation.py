"""Reviewer 2, Q1 (follow-up to r2_q1_shared_gain): does a per-mode
cancellation explain why depth compresses emergence spread?

  "What mathematical feature of the deep factorization compresses emergence
   spread?"  (Q1)

Hypothesis.  Shallow learning time of eigenmode k of M is set by its eigenvalue,
t_k ~ 1 / (lr lambda_k).  In a deep linear network whose layers stay aligned
with the modes (the decoupled, balanced approximation of Saxe et al.), mode k's
strength sigma_k grows as

    d sigma_k / dt = N lr sigma_k^(2 - 2/N) (c_k - lambda_k sigma_k),

where s_k = ||q_k^T E*|| is the mode's target strength and c_k = lambda_k s_k
is the data correlation on that mode (||q_k^T A^T C||).  Its learning time then
goes as 1 / (lr c_k) at every N >= 2 (times a log at N = 2 and an init-scale
factor at N >= 3).  Because E* = M^+ A^T C, small-lambda modes carry large
targets, s_k ~ 1 / lambda_k, so c_k varies far less than lambda_k: the factor
that spreads shallow times cancels.

Two checks, both without training:

  A. Mode level (200 worlds).  For each law, over the modes that load on it
     significantly (gating weight >= mode_significance x max, as in
     System.identifiability): the span max/min of lambda_k and of c_k, and the
     slope of log s_k on log lambda_k (-1 = exact cancellation).

  B. Law level (decoupled per-mode model).  E(t) = E* - sum_k q_k u_k(t) v_k^T,
     v_k = q_k^T E*, with u_k(t) = 1 - sigma_k(t) / s_k from the scalar ODE
     above.  Two choices of sigma_k(0):
       typical   the same for every mode, the rms entry of the network's E(0)
                 (isolates the cancellation: only c_k differs between modes)
       aligned   the projection of the network's actual E(0) on the mode's
                 target direction (differs by mode and world)  At N = 1 this is the shallow closed form from
     E(0) = 0.  Scored with the paper's emergence criterion on the Exp. 1 grid
     (every 25 epochs) and compared with the stored network and full-ODE t*
     (`results/_timing_summary.npz`).  Paper settings: lr_target 0.03, init sd
     0.01 (N = 1) and 0.05 (N > 1), init seed 1000 + world.

  usage:  python r2_q1_mode_cancellation.py --worlds 0-49 --nproc 4
          python r2_q1_mode_cancellation.py --summarize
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

NAME = "r2_q1_mode_cancellation"
QUESTION = ("Q1, 'What mathematical feature of the deep factorization compresses "
            "emergence spread?' (with W2)")
DEPTHS = (1, 2, 3)
EXTEND = 4          # the reduced model runs to EXTEND x the network budget
VARIANTS = ("typical", "aligned")
XGRID = 4000        # points of the x = sigma / s grid used to invert t(x) at N >= 3


def settings(seed):
    return override(init_seed=1000 + seed, eval_every=worlds.F1_EVERY[1])


def remaining(kappa, x0, N, T):
    """u_k(t) = 1 - x_k(t), modes x times, for dx/dt = kappa x^p (1 - x), p = 2 - 2/N."""
    if N == 1:
        return np.exp(-np.outer(kappa, T))
    if N == 2:
        return 1.0 - 1.0 / (1.0 + (1.0 / x0 - 1.0)[:, None] * np.exp(-np.outer(kappa, T)))
    p = 2.0 - 2.0 / N
    out = np.empty((len(kappa), len(T)))
    for i in range(len(kappa)):
        xs = np.exp(np.linspace(np.log(x0[i]), np.log1p(-1e-9), XGRID))
        f = 1.0 / (kappa[i] * xs ** p * (1.0 - xs))
        tt = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(xs))])
        out[i] = 1.0 - np.interp(T, tt, xs)
    return out


def mode_stats(s, laws, S):
    """Part A for one world: per law, spans of lambda and c and the log-log slope."""
    lam = s.evals_M
    sk = np.linalg.norm(s.Q.T @ s.Estar, axis=1)
    out = []
    for l in laws:
        g = s.gating_weights(l, settings=S)
        k = np.where(g > 0)[0]
        sig = k[g[k] >= S.mode_significance * g[k].max()]
        c = lam[sig] * sk[sig]
        slope = (np.polyfit(np.log(lam[sig]), np.log(sk[sig]), 1)[0]
                 if len(sig) > 1 else np.nan)
        out.append((len(sig), lam[sig].max() / lam[sig].min(), c.max() / c.min(), slope,
                    1.0 / lam[sig].min(), 1.0 / c.min()))
    return np.array(out)


def run_cell(seed):
    path = os.path.join(cell_dir(NAME), "w%03d.npz" % seed)
    if os.path.exists(path):
        return seed, "cached"
    S = settings(seed)
    w = worlds.emergence_world(seed)
    s = System.build(w, settings=S)
    plan = law_plan(w, worlds.held_composites(w))
    laws = list(plan["names"])
    lam, Q, Estar = s.evals_M, s.Q, s.Estar
    _, mask = s.row_basis(S)
    V = Q.T @ Estar                       # mode targets, P x d
    sk = np.linalg.norm(V, axis=1)
    k = np.where(mask & (sk > 1e-12 * sk.max()))[0]
    vhat = V[k] / sk[k, None]
    out = dict(seed=seed, laws=np.array(laws), modes=mode_stats(s, laws, S))
    for N in DEPTHS:
        lr = s.lr(N, settings=S)
        step = worlds.F1_EVERY[N]
        ep = np.arange(0, EXTEND * worlds.F1_EPOCHS[N] + step / 2, step, dtype=float)
        kappa = N * lr * lam[k] * sk[k] ** (2.0 - 2.0 / N)
        Qk, Vk = Q[:, k], V[k]
        if N == 1:
            inits = {"typical": None, "aligned": None}
        else:
            E0 = models.embed(models.make_model(w, N, S).W)
            inits = {"typical": np.full(len(k), np.sqrt(np.mean(E0 ** 2))),
                     "aligned": np.abs(np.sum((Q[:, k].T @ E0) * vhat, axis=1))}
        for name, sig0 in inits.items():
            if N == 1 and name == "aligned":
                out["t_d1_aligned"] = out["t_d1_typical"]   # identical at N = 1
                continue
            x0 = None if sig0 is None else np.clip(sig0 / sk[k], 1e-12, 0.5)
            U = remaining(kappa, x0, N, ep)
            Es = (Estar - Qk @ (U[:, i:i + 1] * Vk) for i in range(len(ep)))
            out["t_d%d_%s" % (N, name)] = t_stars(w, s, plan, laws, ep, Es, S)
    np.savez_compressed(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    return seed, "done"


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
    Z = [np.load(f) for f in files]
    seeds = np.array([int(z["seed"]) for z in Z])
    ref = np.load(result("_timing_summary.npz"), allow_pickle=True)
    laws = [str(x) for x in ref["laws"]]
    assert all(list(z["laws"]) == laws for z in Z)
    M = np.array([z["modes"] for z in Z])          # worlds x laws x 6
    summ, rows = {}, []

    # part A
    med = np.median(M, axis=0)
    span_l, span_c = M[..., 1].ravel(), M[..., 2].ravel()
    slope = M[..., 3].ravel()
    t_l = np.median(M[..., 4], axis=0)
    t_c = np.median(M[..., 5], axis=0)
    summ["modes"] = dict(n_sig_median=float(np.median(M[..., 0])),
                         lam_span_median=float(np.median(span_l)),
                         lam_span_range=[float(span_l.min()), float(span_l.max())],
                         c_span_median=float(np.median(span_c)),
                         c_span_range=[float(span_c.min()), float(span_c.max())],
                         slope_median=float(np.nanmedian(slope)),
                         slope_range=[float(np.nanmin(slope)), float(np.nanmax(slope))],
                         slowest_mode_spread_lambda=float(t_l.max() / t_l.min()),
                         slowest_mode_spread_c=float(t_c.max() / t_c.min()))
    A = summ["modes"]
    rep = ["%d worlds of Exp. 1 (paper settings). No training: everything below is computed "
           "from the training constraints, plus the network's initial weights in part B."
           % len(Z), "",
           "**A. Mode level.** For each law, the modes that load on it significantly "
           "(median %.0f per law). Span = max / min over those modes. c = lambda x target "
           "strength. Slope = least-squares slope of log target strength on log lambda "
           "(-1 means the two cancel exactly)." % A["n_sig_median"], "",
           "| Quantity | Median over law-worlds | Range |", "|---|---|---|",
           "| Span of lambda (sets shallow mode times) | %.0f | %.0f–%.0f |"
           % (A["lam_span_median"], *A["lam_span_range"]),
           "| Span of c = lambda x target strength (sets deep mode times) | %.1f | %.1f–%.1f |"
           % (A["c_span_median"], *A["c_span_range"]),
           "| Slope of log target strength on log lambda | %.2f | %.2f to %.2f |"
           % (A["slope_median"], *A["slope_range"]), ""]

    # part B
    rep += ["**B. Law level: decoupled per-mode model** (each mode follows its own deep "
            "scalar ODE; no coupling between modes), scored with the paper's emergence "
            "criterion. Spread ratio = max / min over laws of the median t* across worlds. "
            "R² is on log10 t*, all law-worlds, nothing fitted.", "",
            "| Depth | Initial strength | Spread: net | full ODE (paper) | per-mode model | "
            "R² per-mode vs net | R² full ODE vs net | corr(log t*), per-mode vs net | "
            "median t*, per-mode / net | Law-worlds reached, per-mode |", "|" + "---|" * 10]
    for N, var in [(N, v) for N in DEPTHS for v in (("typical",) if N == 1 else VARIANTS)]:
        net = ref["d%d_net" % N][seeds]
        pred = ref["d%d_pred" % N][seeds]
        pm = np.array([z["t_d%d_%s" % (N, var)] for z in Z])
        S_ = dict(spread_net=dc.spread(net)[0], spread_pred=dc.spread(pred)[0],
                  spread_mode=dc.spread(pm)[0], r2_mode=logr2(net.ravel(), pm.ravel()),
                  r2_pred=logr2(net.ravel(), pred.ravel()),
                  corr_mode=corr(net.ravel(), pm.ravel()),
                  reached=int(np.isfinite(pm).sum()), total=int(pm.size),
                  median_ratio_mode_over_net=float(np.nanmedian(pm / net)))
        summ["N%d_%s" % (N, var)] = S_
        rep.append("| N = %d | %s | %.2f | %.2f | %.2f | %.3f | %.3f | %.3f | %.2f | %d/%d |" % (
            N, "n/a (shallow)" if N == 1 else var, S_["spread_net"], S_["spread_pred"],
            S_["spread_mode"], S_["r2_mode"], S_["r2_pred"], S_["corr_mode"],
            S_["median_ratio_mode_over_net"], S_["reached"], S_["total"]))
        if var == "aligned":
            continue
        for i, z in enumerate(Z):
            for j, l in enumerate(laws):
                rows.append(dict(seed=int(seeds[i]), depth=N, law=l, t_net=net[i, j],
                                 t_pred=pred[i, j], t_mode_typical=pm[i, j],
                                 t_mode_aligned=z["t_d%d_aligned" % N][j],
                                 lam_span=M[i, j, 1], c_span=M[i, j, 2], slope=M[i, j, 3]))
    rep += ["", "Typical = every mode starts at the rms entry of the network's E(0); aligned = "
            "each mode starts at the projection of E(0) on its own target direction. "
            "At N = 1 the per-mode model is the shallow closed form from E(0) = 0, so it checks "
        "the construction."]
    write_outputs(NAME, "Reviewer 2, Q1: per-mode cancellation behind depth compression",
                  QUESTION, rep, summ, rows,
                  "Exp. 1 worlds rebuilt by `worlds.emergence_world`, initial weights from "
                  "`models.make_model`; stored network and full-ODE t* from "
                  "`results/_timing_summary.npz`. No training")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-49")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv if argv is not None else [])
    if not a.summarize:
        lo, hi = (int(x) for x in a.worlds.split("-"))
        seeds = list(range(lo, hi + 1))
        if a.nproc > 1:
            with Pool(a.nproc) as p:
                for sd, st in p.imap_unordered(run_cell, seeds):
                    print(sd, st, flush=True)
        else:
            for sd in seeds:
                print(*run_cell(sd), flush=True)
    summarize()


if __name__ == "__main__":
    main(sys.argv[1:])
