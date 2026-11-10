"""Reviewer 2, Q1 (with W2): what compresses emergence spread with depth?
A shared-gain reduced model.

  "What mathematical feature of the deep factorization compresses emergence
   spread?"  (Q1)

The end-to-end deep dynamics (theory.py, Eq. 23) are

    dE/dt = -lr * sum_k  L_k L_k^T  G  R_k^T R_k ,   G = M E - B,
    L_k = W_0 ... W_{k-1} (P x d),  R_k = W_{k+1} ... W_{N-1} (d x d).

Hypothesis: the layer products act, to first order, as ONE scalar gain shared
by every mode, L_k L_k^T ~ a_k I and R_k^T R_k ~ b_k I, so

    dE/dt = -lr g(t) G,    g = sum_k a_k b_k.

Then E follows the shallow closed form along a common clock s(t) = int g dt,
E(t) = E* + Q diag((1 - lr lambda)^s(t)) Q^T (E(0) - E*), and every law's
emergence is the shallow emergence in s.  If g grows during learning, laws
that need a large s are reached at proportionally smaller extra t, which
compresses the spread.  Two versions are tested:

  measured gain   g(t) from the network's own layer norms, logged every
                  evaluation by r2_w2_depth_controls (so only as long as that
                  run, which stopped once the network's laws had emerged):  f_0 = ||W_0||_F^2 / P,
                  f_j = ||W_j||_F^2 / d (j >= 1),  g = sum_k prod_{j != k} f_j
  closed          no network information after t = 0.  Each ||W_j||_F^2 changes
                  at the same rate, -2 lr <E, G> (an exact identity of the deep
                  dynamics), so f_0 += -2 lr <E,G>/P and f_j += -2 lr <E,G>/d,
                  with <E, G> computed from the eigenvalues and initial
                  projections along the clock.  Inputs: lambda_k, the initial
                  projections Q^T E(0) and the initial layer norms.

Both are scored with the same emergence criterion as the network and compared
with the network t* and the full deep integration (stored in the
r2_w2_depth_controls cells).  Reads only those cells and rebuilt worlds;
writes `results/reviewer_outputs/r2_q1_shared_gain/`.

  usage:  python r2_q1_shared_gain.py --nproc 4            worlds 0-9 of every condition
          python r2_q1_shared_gain.py --summarize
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
import r2_w2_depth_controls as dc  # noqa: E402
from relspec import System, models, worlds  # noqa: E402
from relspec.config import override  # noqa: E402
from relspec.measure import detect_emergence, law_plan, trajectory_from_embeddings  # noqa: E402

NAME = "r2_q1_shared_gain"
QUESTION = ("Q1, 'What mathematical feature of the deep factorization compresses "
            "emergence spread?' (with W2)")
SUB = 25          # integration steps per evaluation interval for the closed model
EXTEND = 4        # reduced models run to EXTEND x the network run's length
MAX_DS = 0.5      # largest clock step, in units of 1 / (lr lambda_max)
MAX_STEPS = 2_000_000   # beyond this the gain has run away; the cell is marked 'closed_blown'


def clock_E(s, E0, Estar, Q, base):
    """Shallow closed form at (real) clock s."""
    return Estar + Q @ ((base ** s)[:, None] * (Q.T @ (E0 - Estar)))


def t_stars(world, system, plan, laws, ep, Es, S):
    tr = trajectory_from_embeddings(world, ep, Es, system=system, plan=plan)
    out = []
    for l in laws:
        i = detect_emergence(tr.retrieval[l], tr.geometric[l], S.hold, S.tau)
        out.append(ep[int(i)] if np.isfinite(i) else np.nan)
    return np.array(out)


def gain_from_f(f):
    N = len(f)
    return sum(np.prod([f[j] for j in range(N) if j != k]) for k in range(N))


def run_cell(path):
    out_path = os.path.join(cell_dir(NAME), os.path.basename(path))
    if os.path.exists(out_path):
        return os.path.basename(path), "cached"
    z = np.load(path)
    seed, depth = int(z["seed"]), int(z["depth"])
    init, lr_t = float(z["init"]), float(z["lr_target"])
    S = override(init_seed=1000 + seed, eval_every=dc.EVERY, init_scale_deep=init,
                 lr_target=lr_t)
    w = worlds.emergence_world(seed)
    s = System.build(w, settings=S)
    plan = law_plan(w, worlds.held_composites(w))
    laws = [str(x) for x in z["laws"]]
    lr = s.lr(depth, settings=S)
    net = models.make_model(w, depth, S)
    W0 = [x.copy() for x in net.W]
    E0 = models.embed(W0)
    P, d = E0.shape
    Q, Estar = s.Q, s.Estar
    lam = s.evals_M
    base = 1.0 - lr * lam
    ep = z["epochs"].astype(float)

    # measured gain: trapezoid of g over the evaluation grid
    fro = z["gain_fro"] ** 2
    f = fro / np.array([P] + [d] * (depth - 1))[None, :]
    g = np.array([gain_from_f(r) for r in f])
    s_meas = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(ep))])
    t_meas = t_stars(w, s, plan, laws, ep, (clock_E(x, E0, Estar, Q, base) for x in s_meas), S)

    # closed scalar model
    c0 = Q.T @ (E0 - Estar)
    e_star = Q.T @ Estar
    fj = np.array([np.sum(W0[0] ** 2) / P] + [np.sum(Wk ** 2) / d for Wk in W0[1:]])
    dims = np.array([P] + [d] * (depth - 1), float)
    # the network run stopped once its own laws had emerged; the reduced models
    # may be slower, so they are run on the same grid extended EXTEND-fold
    step = ep[1] - ep[0]
    ep_long = np.arange(0, EXTEND * ep[-1] + step / 2, step)
    sc, s_closed, g_closed = 0.0, [0.0], [gain_from_f(fj)]
    steps, blown = 0, False
    for k in range(1, len(ep_long)):
        left = ep_long[k] - ep_long[k - 1]
        while left > 1e-12 and not blown:
            steps += 1
            if steps > MAX_STEPS or not np.isfinite(gain_from_f(fj)):
                blown = True   # gain runs away: the closed model has no finite clock
                break
            ck = (base ** sc)[:, None] * c0
            EG = float(np.sum(lam[:, None] * ck * (e_star + ck)))   # <E, M(E - E*)>
            gg = gain_from_f(fj)
            # step so the clock never advances by more than MAX_DS / (lr lambda_max):
            # E is exact along the clock, only the gain is stepped (Euler)
            h = min(left, left / SUB, MAX_DS / (gg * lr * lam[0]))
            sc += h * gg
            fj = fj + h * (-2.0 * lr * EG) / dims
            left -= h
        s_closed.append(sc if not blown else np.nan)
        g_closed.append(gain_from_f(fj) if not blown else np.nan)
    s_closed = np.array(s_closed)
    good = np.isfinite(s_closed)
    t_closed = t_stars(w, s, plan, laws, ep_long[good],
                       (clock_E(x, E0, Estar, Q, base) for x in s_closed[good]), S)
    # no gain growth: constant g(0)
    t_const = t_stars(w, s, plan, laws, ep_long,
                      (clock_E(g[0] * t, E0, Estar, Q, base) for t in ep_long), S)

    np.savez_compressed(out_path + ".tmp.npz", seed=seed, depth=depth, init=init,
                        lr_target=lr_t, laws=np.array(laws), epochs=ep,
                        t_net=z["t_net"], t_pred=z["t_pred"], t_meas=t_meas,
                        t_closed=t_closed, t_const=t_const, closed_blown=int(blown), g_meas=g,
                        g_closed=np.array(g_closed), s_meas=s_meas, s_closed=s_closed)
    os.replace(out_path + ".tmp.npz", out_path)
    return os.path.basename(path), "done"


def r2(o, p):
    m = np.isfinite(o) & np.isfinite(p)
    o, p = np.log10(o[m]), np.log10(p[m])
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)) if m.sum() > 2 else np.nan


def summarize():
    files = sorted(f for f in glob.glob(os.path.join(glob.escape(cell_dir(NAME)), "w*.npz"))
                   if ".tmp" not in f)
    if not files:
        raise SystemExit("no cells yet")
    C = {}
    for f in files:
        z = np.load(f)
        C.setdefault((int(z["depth"]), float(z["init"]), float(z["lr_target"])), []).append(z)
    keys = ("net", "pred", "meas", "closed", "const")
    rep = ["Each row: %d worlds of Exp. 1. Spread ratio = max / min over laws of the median t* "
           "across worlds. 'Full ODE' is the paper's prediction; 'measured gain' and 'closed' are "
           "the shared-gain model (shallow closed form along a clock s(t) = ∫g dt); 'constant "
           "gain' keeps g at its initial value. R² is on log10 t* against the network, all "
           "law-worlds." % len(C[next(iter(C))]), "",
           "| Depth | Init sd | lr_target | Spread: net | full ODE | measured gain | closed | "
           "constant gain | R², full ODE | R², measured gain | R², closed | R², constant gain | "
           "Laws with t*, closed |", "|" + "---|" * 13]
    summ, rows = {}, []
    for key in sorted(C):
        Z = C[key]
        T = {k: np.array([z["t_" + k] for z in Z]) for k in keys}
        sp = {k: dc.spread(T[k])[0] for k in keys}
        late = {k: dc.spread(T[k])[1] for k in keys}
        rr = {k: r2(T["net"].ravel(), T[k].ravel()) for k in keys[1:]}
        summ["N%d_init%g_lr%g" % key] = dict(spread=sp, unreached=late, r2=rr)
        rep.append("| N = %d | %g | %g | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.3f | %.3f | %.3f | %d/16 |" % (
            *key, sp["net"], sp["pred"], sp["meas"], sp["closed"], sp["const"],
            rr["pred"], rr["meas"], rr["closed"], rr["const"], 16 - late["closed"]))
        for z in Z:
            rows.append(dict(seed=int(z["seed"]), depth=key[0], init=key[1], lr_target=key[2],
                             g_start=float(z["g_meas"][0]), g_end_meas=float(z["g_meas"][-1]),
                             g_end_closed=float(z["g_closed"][-1]),
                             **{"t_%s_min" % k: float(np.nanmin(z["t_" + k])) if np.isfinite(z["t_" + k]).any() else np.nan for k in keys},
                             **{"t_%s_max" % k: float(np.nanmax(z["t_" + k])) if np.isfinite(z["t_" + k]).any() else np.nan for k in keys}))
    rep += ["", "g(t) = Σ_k Π_{j≠k} f_j with f_0 = ‖W_0‖²_F / P and f_j = ‖W_j‖²_F / d. "
            "`cells.csv` gives g at the start and end of each run (measured and closed)."]
    write_outputs(NAME, "Reviewer 2, Q1: shared-gain reduced model of depth compression",
                  QUESTION, rep, summ, rows,
                  "cells of `r2_w2_depth_controls` (network t*, full-ODE t*, layer norms) and "
                  "rebuilt Exp. 1 worlds")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--worlds", type=int, default=10, help="use worlds 0..n-1 of each condition")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv if argv is not None else [])
    if not a.summarize:
        src = sorted(f for f in glob.glob(os.path.join(glob.escape(cell_dir(dc.NAME)), "w*.npz"))
                     if ".tmp" not in f)
        src = [f for f in src if int(os.path.basename(f)[1:3]) < a.worlds]
        if a.nproc > 1:
            with Pool(a.nproc) as p:
                for t, st in p.imap_unordered(run_cell, src):
                    print(t, st, flush=True)
        else:
            for f in src:
                print(*run_cell(f), flush=True)
    summarize()


if __name__ == "__main__":
    main(sys.argv[1:])
