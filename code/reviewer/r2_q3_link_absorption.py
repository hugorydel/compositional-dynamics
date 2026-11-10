"""Reviewer 2, Q3 / W5 (follow-up to r2_q3_rehearsal): where does the link go
when background facts are not rehearsed?

In `r2_q3_rehearsal` every reduced-rehearsal condition ends with about 12 of
24 premises.  This script tests one explanation: without rehearsal the link
(A_2_0 -x-> B_0_0) is fitted by moving the shared relation token `x` and the
two linked entities, instead of translating lattice B, so every premise that
uses `x` breaks while the `y` premises survive.

Each cell starts from the same state as `r2_q3_rehearsal` (stored network at
the intervention), trains `full` and `link_only` for the same number of link
presentations, and records:

  premises correct at the end, split by relation token (x: 12, y: 12)
  ||Delta e_r|| / ||e_r|| for the relation tokens x, y, z
  mean ||Delta e|| over A entities, over B entities, and for A_2_0 and B_0_0
  how much of B's required translation was made: the mean displacement of
    the 9 B entities projected on the translation `full` reaches, divided by
    that translation's length

Network only (the prediction matches the network in r2_q3_rehearsal).

  usage:  python r2_q3_link_absorption.py --worlds 0-9 --nproc 2
          python r2_q3_link_absorption.py --summarize
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from common import cell_dir, write_outputs  # noqa: E402
import r2_q3_rehearsal as base  # noqa: E402
from _paths import RESULTS  # noqa: E402
from controls import block_of, fact_hits, fact_queries  # noqa: E402
from relspec import System, checkpoint, models, train, worlds  # noqa: E402
from relspec.config import override  # noqa: E402

NAME = "r2_q3_link_absorption"
QUESTION = base.QUESTION
CONDS = ("full", "link_only")


def premise_order(world, facts):
    """The facts in the order `controls.fact_queries` scores them."""
    pools = {}
    for e in world.entities:
        pools.setdefault(block_of(e), []).append(e)
    out = []
    for b, names in sorted(pools.items()):
        pos = set(names)
        out += [f for f in facts if block_of(f[0]) == b and f[2] in pos]
    return out


def run_cell(spec):
    seed, depth = spec
    tag = "w%02d_d%d" % (seed, depth)
    path = os.path.join(cell_dir(NAME), tag + ".npz")
    if os.path.exists(path):
        return tag, "cached"
    rec = json.load(open(os.path.join(RESULTS, "f3", tag + ".json")))
    ep0 = rec["arms"]["insert"]["net"]["epochs"]
    S = override(init_seed=rec["init_seed"], eval_every=int(ep0[1] - ep0[0]),
                 lr_target=rec["lr_target"], ode_substeps={depth: rec.get("substeps", 1)})
    ctrl = np.load(os.path.join(RESULTS, "f3", "controls_%s.npz" % tag))
    T = int(np.asarray(ctrl["epochs"])[-1])
    w0 = worlds.integration_world(seed, link=False)
    w1 = worlds.integration_world(seed, link=True)
    s0 = System.build(w0, settings=S)
    systems, link = base.build_systems(w0, w1, seed, S)
    facts = list(dict.fromkeys(w0.facts))
    prem = [f for f in facts if f[1].startswith(("x", "y"))]
    q = fact_queries(w0, prem)
    order = premise_order(w0, prem)
    rel = np.array([f[1] for f in order])
    lr = s0.lr(depth, target=rec["lr_target"], settings=S)
    net = models.make_model(w0, depth, S)
    if "pre.0" in ctrl.files:
        checkpoint.restore(net, [ctrl["pre.%d" % i] for i in range(depth)])
    else:
        train.train(net, s0, lr, rec["t_switch"], S, order_seed=rec["order_seed"],
                    eval_every=rec["t_switch"])
    ti = w0.tok_index
    E0 = net.embedding()
    A = [ti[e] for e in w0.entities if e.startswith("A_")]
    B = [ti[e] for e in w0.entities if e.startswith("B_")]
    ends = {}
    for c in CONDS:
        mm = copy.deepcopy(net)
        train.train(mm, systems[c], lr, T, S, order_seed=rec["order_seed"] + 1, eval_every=T)
        ends[c] = mm.embedding()
    shift = (ends["full"][B] - E0[B]).mean(0)
    out = dict(T=T)
    for c in CONDS:
        E1 = ends[c]
        h = fact_hits(q, E1)[0]
        h = np.concatenate([np.atleast_1d(x) for x in h]) if isinstance(h, list) else np.asarray(h)
        assert len(h) == len(rel), (len(h), len(rel))
        D = E1 - E0
        out.update({
            "%s.prem_x" % c: int(h[rel == "x"].sum()), "%s.prem_y" % c: int(h[rel == "y"].sum()),
            "%s.n_x" % c: int((rel == "x").sum()), "%s.n_y" % c: int((rel == "y").sum()),
            **{"%s.drel_%s" % (c, r): float(np.linalg.norm(D[ti[r]]) / np.linalg.norm(E0[ti[r]]))
               for r in ("x", "y", "z")},
            "%s.dA" % c: float(np.linalg.norm(D[A], axis=1).mean()),
            "%s.dB" % c: float(np.linalg.norm(D[B], axis=1).mean()),
            "%s.d_A20" % c: float(np.linalg.norm(D[ti["A_2_0"]])),
            "%s.d_B00" % c: float(np.linalg.norm(D[ti["B_0_0"]])),
            "%s.B_translation_frac" % c: float(D[B].mean(0) @ shift / (shift @ shift)),
        })
    out["shift_norm"] = float(np.linalg.norm(shift))
    np.savez(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    return tag, "done"


def summarize():
    files = sorted(glob.glob(os.path.join(glob.escape(cell_dir(NAME)), "w*_d*.npz")))
    if not files:
        raise SystemExit("no cells yet")
    rows = []
    for f in files:
        z = np.load(f)
        b = os.path.basename(f)
        rows.append(dict(seed=int(b[1:3]), depth=int(b[5]), **{k: z[k].item() for k in z.files}))
    rep = ["%d worlds per depth; both conditions run for the same link presentations as "
           "r2_q3_rehearsal. Means over worlds." % len({r["seed"] for r in rows}), "",
           "| Depth | Condition | x premises /12 | y premises /12 | ‖Δx‖/‖x‖ | ‖Δy‖/‖y‖ | ‖Δz‖/‖z‖ | "
           "mean ‖Δe‖, A entities | mean ‖Δe‖, B entities | ‖Δe‖ A_2_0 | ‖Δe‖ B_0_0 | "
           "share of B's translation made |", "|" + "---|" * 12]
    summ = {}
    for d in sorted({r["depth"] for r in rows}):
        R = [r for r in rows if r["depth"] == d]
        m = lambda k: float(np.mean([r[k] for r in R]))
        for c in CONDS:
            ks = ("prem_x", "prem_y", "drel_x", "drel_y", "drel_z", "dA", "dB", "d_A20",
                  "d_B00", "B_translation_frac")
            summ["N%d_%s" % (d, c)] = {k: m("%s.%s" % (c, k)) for k in ks}
            v = summ["N%d_%s" % (d, c)]
            rep.append("| N = %d | %s | %.1f | %.1f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |"
                       % (d, c, *[v[k] for k in ks]))
    rep += ["", "Share of B's translation = mean displacement of the 9 B entities projected on "
            "the mean B displacement under `full`, divided by that displacement's squared norm "
            "(1 = the whole lattice moved as under full rehearsal; 0 = it did not move)."]
    write_outputs(NAME, "Reviewer 2, Q3/W5: where the link goes without rehearsal", QUESTION,
                  rep, summ, rows, "stored intervention states `results/f3/controls_w*_d*.npz`; "
                  "new runs (full and link_only, as in r2_q3_rehearsal)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-9")
    ap.add_argument("--depths", default="1-3")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv if argv is not None else [])
    if not a.summarize:
        pr = base.parse_range
        specs = [(s, d) for d in pr(a.depths) for s in pr(a.worlds)]
        if a.nproc > 1:
            with Pool(a.nproc) as p:
                for t, st in p.imap_unordered(run_cell, specs):
                    print(t, st, flush=True)
        else:
            for s in specs:
                print(*run_cell(s), flush=True)
    summarize()


if __name__ == "__main__":
    main(sys.argv[1:])
