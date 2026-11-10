"""Reviewer 2, W3 / Q2: topology, presentation frequency and retrieval geometry,
on randomly generated designs rather than the 8 hand-picked lattice specs.

  "the 3,200 law-world pairs come from a few selected topologies"; "how do
   topology, presentation frequency and retrieval geometry separately
   contribute ... ?"  (W3, Q2)

Designs.  40 law specs are drawn ONCE by fixed rules from
`np.random.default_rng(DESIGN_SEED)`, before any timing is looked at:

  m, n        lattice size, each uniform on {3, 4, 5, 6}
  z_frac      fraction of diagonals trained on, uniform on {0.25, 0.5, 0.75}
  rep_x, rep_y, z_rep
              presentation counts, each uniform on {1, 2, 4, 8}  (unequal regime)
              all 1                                              (uniform regime)

Every spec is run in both regimes, so topology is held fixed while frequency
changes, and within the uniform regime topology varies at fixed frequency.  The
40 specs are split into 5 groups of 8 (by index); each group is one world, as
Exp. 1 is, built by `worlds.lattice_world` with a private x, y, z per law, so
laws in one world are independent apart from the shared learning rate.  Each
group is built under several world seeds, which redraw the ground-truth
geometry (relation vectors, origins) and so the retrieval geometry.

Runs.  As `run_experiments.run_f1` (init seed 1000 + s, order 2000 + s,
evaluation every 25 epochs at N = 1 and 5 at N = 2, 3 (uniform-count worlds
emerge within a few hundred epochs there), `measure.detect_emergence` with
hold 10 evaluations and tau 0.5, `theory.predict` from the network's own initial state, `lr_target` 0.03,
default init scales), in chunks until every law has a t* in network and
prediction with `hold` evaluations after it, or until a cap (N = 2: 20,000;
N = 1: 100,000 epochs).

Time is measured as t* x lr (gradient-flow time): `lr` is set per world by
lr * lambda_max = 0.03, and lambda_max is set by the densest law in the world,
so epochs are not comparable across worlds or regimes.

Analysis per depth, on log10 (t* x lr):
  spectral       the theory prediction, no fitted parameters: R^2 against the net
  frequency only an OLS fit of log t* on [1, log n_x, log n_y, log n_z], with
                 n_r the presentations per epoch of the law's r-facts; scored out
                 of sample (leave one group out, so a spec is never in its own fit)
  regimes        R^2 of the spectral prediction within each regime, and the
                 change in log t* between regimes for the same spec and seed
  geometry       retrieval geometry: candidate spacing of the law (smallest
                 distance between two of its ground-truth entities) and its
                 relation norms; correlation with the spectral residual and with
                 the frequency-only residual

Per-cell arrays go to `results/reviewer_outputs/r2_q2_random_designs/cells/`.

  usage:  python r2_q2_random_designs.py --nproc 4
          python r2_q2_random_designs.py --summarize
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from common import cell_dir, out_dir, write_outputs  # noqa: E402
from relspec import System, models, theory, train, worlds  # noqa: E402
from relspec.config import override  # noqa: E402
from relspec.measure import detect_emergence, law_plan  # noqa: E402

NAME = "r2_q2_random_designs"
QUESTION = ("W3, 'the 3,200 law-world pairs come from a few selected topologies'; Q2, "
            "'how do topology, presentation frequency and retrieval geometry separately "
            "contribute to emergence timing?'")
DESIGN_SEED = 9000
N_SPECS, GROUP = 40, 8
SIZES = (3, 4, 5, 6)
ZFRACS = (0.25, 0.5, 0.75)
REPS = (1, 2, 4, 8)
REGIMES = ("uniform", "unequal")
EVERY = {1: 25, 2: 5, 3: 5}
CHUNK = 2000
CAP = {1: 100000, 2: 20000, 3: 20000}
SEEDS = {1: range(0, 2), 2: range(0, 10), 3: range(0, 5)}


def design():
    """The 40 specs, drawn by fixed rules (see module docstring)."""
    rng = np.random.default_rng(DESIGN_SEED)
    out = []
    for i in range(N_SPECS):
        m, n = (int(v) for v in rng.choice(SIZES, 2))
        zf = float(rng.choice(ZFRACS))
        rx, ry, rz = (int(v) for v in rng.choice(REPS, 3))
        out.append(dict(id=i, m=m, n=n, z_frac=zf, rep_x=rx, rep_y=ry, z_rep=rz))
    return out


def world_for(group, regime, seed):
    specs = []
    for c in design()[group * GROUP:(group + 1) * GROUP]:
        reps = (c["rep_x"], c["rep_y"], c["z_rep"]) if regime == "unequal" else (1, 1, 1)
        k = c["id"]
        specs.append(dict(name="D%02d" % k, x="x%02d" % k, y="y%02d" % k, z="z%02d" % k,
                          prefix="D%02d" % k, m=c["m"], n=c["n"], rep_x=reps[0],
                          rep_y=reps[1], z_rep=reps[2], z_frac=c["z_frac"]))
    return worlds.lattice_world(specs, d=worlds.D, seed=seed)


def tag(group, regime, seed, depth):
    return "g%d_%s_w%02d_d%d" % (group, regime, seed, depth)


def law_features(w, law):
    """Presentations per epoch of each of the law's relations, and its
    retrieval geometry from ground truth."""
    cnt = {r: sum(1 for f in w.facts if f[1] == r) for r in (law.x_rel, law.y_rel, law.z_rel)}
    ents = sorted(worlds.law_entities(w, law))
    X = np.array([w.meta["gt_ent"][e] for e in ents])
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    gx, gy = w.meta["gt_rel"][law.x_rel], w.meta["gt_rel"][law.y_rel]
    return dict(n_x=cnt[law.x_rel], n_y=cnt[law.y_rel], n_z=cnt[law.z_rel],
                spacing=float(D[np.triu_indices(len(ents), 1)].min()),
                norm_x=float(np.linalg.norm(gx)), norm_y=float(np.linalg.norm(gy)),
                norm_z=float(np.linalg.norm(gx + gy)), n_cand=len(ents))


def run_cell(spec):
    group, regime, seed, depth = spec
    name = tag(group, regime, seed, depth)
    path = os.path.join(cell_dir(NAME), name + ".npz")
    if os.path.exists(path):
        return name, "cached"
    t0 = time.time()
    every = EVERY[depth]
    S = override(init_seed=1000 + seed, eval_every=every)
    w = world_for(group, regime, seed)
    s = System.build(w, settings=S)
    plan = law_plan(w, worlds.held_composites(w))
    laws = sorted(plan["names"])
    lr = s.lr(depth, settings=S)
    net = models.make_model(w, depth, S)
    E0 = net.embedding().copy()
    pred = E0 if depth == 1 else [x.copy() for x in net.W]
    order, rng, start = 2000 + seed, None, 0
    ser = {k: {l: [] for l in laws} for k in ("net_ret", "net_geo", "pred_ret", "pred_geo")}
    ep, ok = [], True
    while start < CAP[depth]:
        end = start + CHUNK
        obs = train.train(net, s, lr, end, S, order_seed=order, eval_every=every,
                          plan=plan, start=start, rng_state=rng)
        tp, st = theory.predict(s, depth, lr, end, pred, settings=S, eval_every=every,
                                plan=plan, start=start)
        if tp is None:
            ok = False
            break
        cut = 0 if start == 0 else 1
        ep += list(obs.epochs[cut:])
        for l in laws:
            ser["net_ret"][l] += list(obs.retrieval[l][cut:])
            ser["net_geo"][l] += list(obs.geometric[l][cut:])
            ser["pred_ret"][l] += list(tp.retrieval[l][cut:])
            ser["pred_geo"][l] += list(tp.geometric[l][cut:])
        rng, start = obs.rng_state, end
        if depth > 1:
            pred = st
        n = len(ep)
        if all(np.isfinite(i) and i <= n - S.hold
               for src in ("net", "pred") for l in laws
               for i in [detect_emergence(ser[src + "_ret"][l], ser[src + "_geo"][l],
                                          S.hold, S.tau)]):
            break
    ep = np.array(ep, float)
    out = dict(epochs=ep, laws=np.array(laws), budget=start, lr=lr, pred_ok=int(ok),
               rows=s.A.shape[0], lam_max=float(s.evals_M[0]))
    for src in ("net", "pred"):
        T = []
        for l in laws:
            r, g = ser[src + "_ret"][l], ser[src + "_geo"][l]
            i = detect_emergence(r, g, S.hold, S.tau) if len(r) == len(ep) else np.nan
            T.append(ep[int(i)] if np.isfinite(i) else np.nan)
        out["t_" + src] = np.array(T)
        if len(ser[src + "_geo"][laws[0]]) == len(ep):
            out["geo_" + src] = np.array([ser[src + "_geo"][l] for l in laws]).T
    byname = {l.name: l for l in w.laws}
    feats = [law_features(w, byname[l]) for l in laws]
    for k in feats[0]:
        out["f_" + k] = np.array([f[k] for f in feats], float)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return name, "done %.0f s, %d epochs, %d rows" % (time.time() - t0, start, out["rows"])


# ------------------------------------------------------------------------- #

def _r2(o, p):
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else np.nan


def summarize():
    files = sorted(f for f in glob.glob(os.path.join(glob.escape(cell_dir(NAME)), "g*.npz"))
                   if ".tmp" not in f)
    if not files:
        raise SystemExit("no cells yet; run without --summarize first")
    spec = {"D%02d" % c["id"]: c for c in design()}
    rows = []
    for f in files:
        z = np.load(f)
        b = os.path.basename(f)[:-4].split("_")
        g, regime, seed, depth = int(b[0][1:]), b[1], int(b[2][1:]), int(b[3][1:])
        for k, l in enumerate(z["laws"]):
            l = str(l)
            rows.append(dict(depth=depth, group=g, regime=regime, seed=seed, law=l,
                             m=spec[l]["m"], n=spec[l]["n"], z_frac=spec[l]["z_frac"],
                             t_net=float(z["t_net"][k] * z["lr"]), t_pred=float(z["t_pred"][k] * z["lr"]),
                             t_net_epochs=float(z["t_net"][k]),
                             budget=int(z["budget"]), lr=float(z["lr"]),
                             **{key[2:]: float(z[key][k]) for key in z.files if key.startswith("f_")}))
    rep = ["Designs: %d law specs drawn by fixed rules (seed %d), each run with uniform counts "
           "(all 1) and unequal counts (each of rep_x, rep_y, z_rep from {1, 2, 4, 8}). "
           "8 specs per world, 5 worlds; world seeds redraw the ground-truth geometry. "
           "Time is t* x lr (gradient-flow time; lr differs between worlds). All R² are on log10 time; the frequency-only fit is scored leaving one world group out."
           % (N_SPECS, DESIGN_SEED), ""]
    rep += ["| Depth | Regime | Law-worlds | Emerged, net (pred) | t* range, net (epochs) | "
            "R², spectral (no fit) | R², frequency only (fitted, held-out group) | "
            "R², frequency only (fitted, in sample) | "
            "corr(spectral residual, spacing) | corr(frequency-only residual, spacing) |",
            "|" + "---|" * 10]
    summ = {}
    for depth in sorted({r["depth"] for r in rows}):
        for regime in REGIMES + ("both",):
            R = [r for r in rows if r["depth"] == depth and (regime == "both" or r["regime"] == regime)]
            if not R:
                continue
            tn = np.array([r["t_net"] for r in R]); tp = np.array([r["t_pred"] for r in R])
            m = np.isfinite(tn) & np.isfinite(tp)
            R = [r for r, k in zip(R, m) if k]
            o, p = np.log10(tn[m]), np.log10(tp[m])
            X = np.column_stack([np.ones(len(R))] + [np.log10([r[k] for r in R])
                                                     for k in ("n_x", "n_y", "n_z")])
            grp = np.array([r["group"] for r in R])
            fq = np.empty(len(R))
            for g in np.unique(grp):
                tr, te = grp != g, grp == g
                beta = np.linalg.lstsq(X[tr], o[tr], rcond=None)[0]
                fq[te] = X[te] @ beta
            beta_all = np.linalg.lstsq(X, o, rcond=None)[0]
            fq_in = X @ beta_all
            sp = np.log10([r["spacing"] for r in R])
            te_ = np.array([r["t_net_epochs"] for r in R])
            S = dict(n=int(m.size), emerged_net=int(np.isfinite(tn).sum()),
                     emerged_pred=int(np.isfinite(tp).sum()),
                     t_min=float(te_.min()), t_max=float(te_.max()),
                     r2_spectral=_r2(o, p), r2_frequency=_r2(o, fq), r2_frequency_insample=_r2(o, fq_in),
                     corr_spec_resid_spacing=_corr(o - p, sp),
                     corr_freq_resid_spacing=_corr(o - fq, sp))
            summ["N%d_%s" % (depth, regime)] = S
            rep.append("| N = %d | %s | %d | %d (%d) | %s–%s | %.3f | %.3f | %.3f | %.2f | %.2f |" % (
                depth, regime, S["n"], S["emerged_net"], S["emerged_pred"],
                "{:,.0f}".format(S["t_min"]), "{:,.0f}".format(S["t_max"]), S["r2_spectral"],
                S["r2_frequency"], S["r2_frequency_insample"], S["corr_spec_resid_spacing"],
                S["corr_freq_resid_spacing"]))
    # same spec and seed, uniform vs unequal
    rep += ["", "Same spec and world seed, unequal minus uniform counts (log10 of t* x lr, network):", "",
            "| Depth | Pairs | Median change | Range | R² of the spectral prediction of the change |",
            "|---|---|---|---|---|"]
    for depth in sorted({r["depth"] for r in rows}):
        idx = {(r["law"], r["seed"], r["regime"]): r for r in rows if r["depth"] == depth}
        dn, dp = [], []
        for (l, s, reg), r in idx.items():
            if reg != "uniform" or (l, s, "unequal") not in idx:
                continue
            u = idx[(l, s, "unequal")]
            v = [r["t_net"], u["t_net"], r["t_pred"], u["t_pred"]]
            if np.all(np.isfinite(v)):
                dn.append(np.log10(v[1] / v[0])); dp.append(np.log10(v[3] / v[2]))
        dn, dp = np.array(dn), np.array(dp)
        if len(dn):
            summ["N%d_regime_change" % depth] = dict(pairs=len(dn), median=float(np.median(dn)),
                                                     r2=_r2(dn, dp))
            rep.append("| N = %d | %d | %+.3f | %+.3f to %+.3f | %.3f |" % (
                depth, len(dn), np.median(dn), dn.min(), dn.max(), _r2(dn, dp)))
    rep += ["", "Spacing = smallest distance between two ground-truth entities of the law's "
            "candidate pool. Frequency-only predictors: presentations per epoch of the law's "
            "x, y and z facts."]
    with open(os.path.join(out_dir(NAME), "design.json"), "w") as f:
        json.dump(design(), f, indent=1)
    write_outputs(NAME, "Reviewer 2, W3/Q2: random designs, topology vs frequency vs geometry",
                  QUESTION, rep, summ, rows,
                  "new worlds from `worlds.lattice_world` with specs drawn in this script "
                  "(saved as design.json); new runs")


def parse_range(s):
    lo, _, hi = s.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="1-3")
    ap.add_argument("--groups", default="0-4")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv if argv is not None else [])
    if not a.summarize:
        specs = [(g, reg, s, d) for d in parse_range(a.depths) for g in parse_range(a.groups)
                 for reg in REGIMES for s in SEEDS[d]]
        specs.sort(key=lambda x: -CAP[x[3]])  # depth 1 (longest) first
        if a.nproc > 1:
            with Pool(a.nproc) as p:
                for t, st in p.imap_unordered(run_cell, specs):
                    print(t, st, flush=True)
        else:
            for sp in specs:
                print(*run_cell(sp), flush=True)
    summarize()


if __name__ == "__main__":
    main(sys.argv[1:])
