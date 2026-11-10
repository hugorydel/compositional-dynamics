"""Reviewer 2, W2 (and the data for Q1): is the depth compression of emergence
spread a depth effect, or an initialisation-scale / learning-rate effect?

  "the observed compression of emergence-time spreads with depth (5.4x to
   1.2x) is not isolated from initialisation scale or effective learning
   rate."  (W2)

Experiment 1 (`worlds.emergence_world`, the 16-law ladder) is rerun at
N = 2 and 3 for every combination of

  init scale  sd of each W_l entry      {0.025, 0.05, 0.1}    (paper: 0.05)
  lr_target   lr * sigma_max            {0.015, 0.03}         (paper: 0.03)

with everything else as in `run_experiments.run_f1`: init seed 1000 + s,
presentation order 2000 + s, evaluation every 25 epochs, the same emergence
criterion (`measure.detect_emergence`, hold 10, tau 0.5) and the same
prediction (`theory.predict`, RK4 from the network's own initial weights).

Budget: the stored cells ran 10,000 epochs.  Smaller inits and rates are
slower, so each cell runs in chunks of 2,000 epochs until every law has a t*
in both network and prediction, with at least `hold` evaluations after it,
or until a cap of 10,000 x (0.03 / lr_target) x (0.05 / init)^(N-1) epochs.
t* never depends on the budget once found, so the paper condition reproduces
the stored t* exactly; this is checked against `results/_timing_summary.npz`
(--verify-worlds, default 0-4).

Recorded per evaluation (network): training loss, and per layer the spectral
and Frobenius norms of W_l ("layer gain"), for Code08.  The prediction's loss
is recorded too.  Spread ratio = max / min over laws of the median t* across
worlds (as in `analysis/f1_emergence.law_spread`).

Per-cell arrays go to `results/reviewer_outputs/r2_w2_depth_controls/cells/`.

  usage:  python r2_w2_depth_controls.py --nproc 4         worlds 0-29, all conditions
          python r2_w2_depth_controls.py --summarize       report from existing cells
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import glob  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from common import cell_dir, write_outputs  # noqa: E402
from _paths import RESULTS  # noqa: E402
from relspec import System, models, theory, train, worlds  # noqa: E402
from relspec.config import override  # noqa: E402
from relspec.measure import detect_emergence, law_plan  # noqa: E402

NAME = "r2_w2_depth_controls"
QUESTION = ("W2, 'the observed compression of emergence-time spreads with depth "
            "(5.4x to 1.2x) is not isolated from initialisation scale or effective "
            "learning rate'; data for Q1, 'what mathematical feature ... compresses "
            "emergence spread'")
DEPTHS = (2, 3)
INITS = (0.025, 0.05, 0.1)
LRS = (0.015, 0.03)
PAPER = (0.05, 0.03)
EVERY = 25
CHUNK = 2000
BASE = 10000


def cap(depth, init, lr_t):
    c = BASE * (0.03 / lr_t) * (0.05 / init) ** (depth - 1)
    return int(np.ceil(c / CHUNK) * CHUNK)


class GainLog:
    """Wraps a DeepModel; every `embedding()` call (one per evaluation, from
    `train.record`) also logs per-layer spectral and Frobenius norms."""

    def __init__(self, net):
        self.net, self.spec, self.fro = net, [], []

    def embedding(self):
        self.spec.append([np.linalg.norm(W, 2) for W in self.net.W])
        self.fro.append([np.linalg.norm(W) for W in self.net.W])
        return self.net.embedding()

    def __getattr__(self, k):
        return getattr(self.net, k)


def tag(seed, depth, init, lr_t):
    return "w%02d_d%d_i%s_lr%s" % (seed, depth, ("%g" % init).replace(".", "p"),
                                   ("%g" % lr_t).replace(".", "p"))


def t_index(ret, geo, S):
    return detect_emergence(ret, geo, S.hold, S.tau)


def run_cell(spec):
    seed, depth, init, lr_t = spec
    name = tag(seed, depth, init, lr_t)
    path = os.path.join(cell_dir(NAME), name + ".npz")
    if os.path.exists(path):
        return name, "cached"
    t0 = time.time()
    S = override(init_seed=1000 + seed, eval_every=EVERY, init_scale_deep=init,
                 lr_target=lr_t)
    w = worlds.emergence_world(seed)
    s = System.build(w, settings=S)
    plan = law_plan(w, worlds.held_composites(w))
    laws = sorted(plan["names"])
    lr = s.lr(depth, settings=S)
    net = models.make_model(w, depth, S)
    log = GainLog(net)
    pred = [x.copy() for x in net.W]
    order, rng, start, limit = 2000 + seed, None, 0, cap(depth, init, lr_t)
    ser = {k: {l: [] for l in laws} for k in ("net_ret", "net_geo", "pred_ret", "pred_geo")}
    ep, loss_n, loss_p = [], [], []
    while start < limit:
        end = start + CHUNK
        obs = train.train(log, s, lr, end, S, order_seed=order, eval_every=EVERY,
                          plan=plan, start=start, rng_state=rng)
        tp, pred = theory.predict(s, depth, lr, end, pred, settings=S,
                                  eval_every=EVERY, plan=plan, start=start)
        cut = 0 if start == 0 else 1
        if start > 0:  # drop the duplicated first evaluation and its gain row
            del log.spec[-len(obs.epochs)]
            del log.fro[-len(obs.epochs)]
        ep += list(obs.epochs[cut:])
        loss_n += list(obs.loss[cut:])
        loss_p += list(tp.loss[cut:]) if tp is not None else [np.nan] * (len(obs.epochs) - cut)
        for l in laws:
            ser["net_ret"][l] += list(obs.retrieval[l][cut:])
            ser["net_geo"][l] += list(obs.geometric[l][cut:])
            ser["pred_ret"][l] += list(tp.retrieval[l][cut:]) if tp is not None else []
            ser["pred_geo"][l] += list(tp.geometric[l][cut:]) if tp is not None else []
        rng, start = obs.rng_state, end
        if tp is None:
            break
        n = len(ep)
        done = True
        for src in ("net", "pred"):
            for l in laws:
                i = t_index(ser[src + "_ret"][l], ser[src + "_geo"][l], S)
                if not (np.isfinite(i) and i <= n - S.hold):
                    done = False
        if done:
            break
    ep = np.array(ep, float)
    out = dict(epochs=ep, laws=np.array(laws), loss_net=np.array(loss_n),
               loss_pred=np.array(loss_p), gain_spec=np.array(log.spec),
               gain_fro=np.array(log.fro), budget=start, cap=limit,
               lr=lr, init=init, lr_target=lr_t, seed=seed, depth=depth,
               pred_ok=int(len(ser["pred_ret"][laws[0]]) == len(ep)))
    for src in ("net", "pred"):
        T = []
        for l in laws:
            r, g = ser[src + "_ret"][l], ser[src + "_geo"][l]
            i = t_index(r, g, S) if len(r) == len(ep) else np.nan
            T.append(ep[int(i)] if np.isfinite(i) else np.nan)
        out["t_" + src] = np.array(T)
        if len(ser[src + "_geo"][laws[0]]) == len(ep):
            out["geo_" + src] = np.array([ser[src + "_geo"][l] for l in laws]).T
            out["ret_" + src] = np.array([ser[src + "_ret"][l] for l in laws]).T
    assert out["gain_spec"].shape[0] == len(ep), (out["gain_spec"].shape, len(ep))
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return name, "done %.0f s, %d epochs" % (time.time() - t0, start)


def verify(seeds):
    z = np.load(os.path.join(RESULTS, "_timing_summary.npz"), allow_pickle=True)
    stored_laws = [str(x) for x in z["laws"]]
    bad = []
    for seed in seeds:
        for depth in DEPTHS:
            c = np.load(os.path.join(cell_dir(NAME), tag(seed, depth, *PAPER) + ".npz"))
            laws = [str(x) for x in c["laws"]]
            assert laws == stored_laws, (laws, stored_laws)
            for src in ("net", "pred"):
                a, b = c["t_" + src], z["d%d_%s" % (depth, src)][seed]
                if not np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1)):
                    bad.append((seed, depth, src, a, b))
    if bad:
        for b in bad:
            print("MISMATCH", b)
        raise SystemExit("paper condition does not reproduce stored t*")
    print("verified: paper condition reproduces stored t* for worlds %s" % list(seeds))


def spread(T):
    med = np.median(np.where(np.isfinite(T), T, np.inf), axis=0)
    fin = med[np.isfinite(med)]
    return (fin.max() / fin.min() if len(fin) else np.nan), int((~np.isfinite(med)).sum()), med


def r2(o, p):
    m = np.isfinite(o) & np.isfinite(p)
    o, p = np.log10(o[m]), np.log10(p[m])
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)) if m.sum() > 2 else np.nan


def summarize():
    files = sorted(f for f in glob.glob(os.path.join(glob.escape(cell_dir(NAME)), "w*_d*.npz"))
                   if ".tmp" not in f)
    if not files:
        raise SystemExit("no cells yet; run without --summarize first")
    C = {}
    for f in files:
        z = np.load(f)
        key = (int(z["depth"]), float(z["init"]), float(z["lr_target"]))
        C.setdefault(key, []).append(z)
    zs = np.load(os.path.join(RESULTS, "_timing_summary.npz"), allow_pickle=True)
    cells, summ = [], {}
    rep = ["Experiment 1 rerun at N = 2, 3 under each init scale x lr_target; %d worlds per "
           "condition. Spread ratio = max / min over laws of the median t* across worlds "
           "(network). The paper condition is init 0.05, lr_target 0.03." % len(C[next(iter(C))]),
           "",
           "| Depth | Init sd | lr_target | Worlds | Laws with median t* | Median t*, fastest–slowest law | "
           "Spread ratio, net (pred) | log t* R², net vs pred | Cap (epochs) | Init end-to-end scale |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(C):
        depth, init, lr_t = key
        Z = C[key]
        tn = np.array([z["t_net"] for z in Z])
        tp = np.array([z["t_pred"] for z in Z])
        rn, late_n, med = spread(tn)
        rp, late_p, _ = spread(tp)
        fin = med[np.isfinite(med)]
        scale = init ** depth * 16 ** ((depth - 1) / 2)
        S = dict(depth=depth, init=init, lr_target=lr_t, worlds=len(Z),
                 spread_net=rn, spread_pred=rp, unreached_net=late_n, unreached_pred=late_p,
                 t_fast=float(fin.min()) if len(fin) else np.nan,
                 t_slow=float(fin.max()) if len(fin) else np.nan,
                 r2_log_t=r2(tn.ravel(), tp.ravel()), cap=int(Z[0]["cap"]),
                 end_to_end_sd=scale)
        summ["N%d_init%g_lr%g" % key] = S
        rep.append("| N = %d | %g | %g | %d | %d/16 | %s–%s | %.2f (%.2f) | %.3f | %s | %.1e |" % (
            depth, init, lr_t, len(Z), 16 - late_n,
            "{:,.0f}".format(S["t_fast"]), "{:,.0f}".format(S["t_slow"]), rn, rp,
            S["r2_log_t"], "{:,}".format(S["cap"]), scale))
        for z in Z:
            g = z["gain_spec"]
            cells.append(dict(seed=int(z["seed"]), depth=depth, init=init, lr_target=lr_t,
                              budget=int(z["budget"]), pred_ok=int(z["pred_ok"]),
                              t_net_min=float(np.nanmin(z["t_net"])) if np.isfinite(z["t_net"]).any() else np.nan,
                              t_net_max=float(np.nanmax(z["t_net"])) if np.isfinite(z["t_net"]).any() else np.nan,
                              unreached_net=int((~np.isfinite(z["t_net"])).sum()),
                              unreached_pred=int((~np.isfinite(z["t_pred"])).sum()),
                              gain_start=float(np.prod(g[0])), gain_end=float(np.prod(g[-1])),
                              loss_end=float(z["loss_net"][-1])))
    s1 = spread(zs["d1_net"])[0]
    rep += ["", "Stored reference (paper settings, 200 worlds): spread ratio N = 1 %.2f, "
            "N = 2 %.2f, N = 3 %.2f." % (s1, spread(zs["d2_net"])[0], spread(zs["d3_net"])[0]),
            "Init end-to-end scale = sd^N x sqrt(16)^(N-1), the typical entry size of the "
            "product W_0...W_{N-1} at init (N = 1 uses sd 0.01)."]
    summ["stored"] = dict(N1=s1, N2=spread(zs["d2_net"])[0], N3=spread(zs["d3_net"])[0])
    write_outputs(NAME, "Reviewer 2, W2: depth compression vs init scale and learning rate",
                  QUESTION, rep, summ, cells,
                  "Experiment 1 worlds rebuilt by `worlds.emergence_world`; new runs; "
                  "stored reference `results/_timing_summary.npz`")


def parse_range(s):
    lo, _, hi = s.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-29")
    ap.add_argument("--depths", default="2-3")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--verify-worlds", default="0-4")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args(argv if argv is not None else [])
    if not args.summarize:
        ver = list(parse_range(args.verify_worlds))
        depths = list(parse_range(args.depths))
        # paper condition for the verify worlds first, so a mismatch stops the run early
        first = [(s, d) + PAPER for s in ver for d in depths]
        rest = [(s, d, i, l) for i in INITS for l in LRS for d in depths
                for s in parse_range(args.worlds) if (s, d, i, l) not in first]
        rest.sort(key=lambda x: -cap(x[1], x[2], x[3]))  # longest first
        for batch, check in ((first, True), (rest, False)):
            if args.nproc > 1:
                with Pool(args.nproc) as pool:
                    for name, status in pool.imap_unordered(run_cell, batch):
                        print(name, status, flush=True)
            else:
                for spec in batch:
                    print(*run_cell(spec), flush=True)
            if check:
                verify([s for s in ver if s in parse_range(args.worlds)])
    summarize()


if __name__ == "__main__":
    main(sys.argv[1:])
