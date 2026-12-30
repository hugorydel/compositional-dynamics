# Reviewer analyses

Analyses written in response to the ICLR 2027 reviews. They read the stored
records and the repository's own code; none of them changes `relspec/`,
the experiment runners, or any stored result.

Each analysis is one script, `<reviewer>_<question>_<topic>.py`, and writes
only to `results/reviewer_outputs/<same name>/`:

- `report.md`: the numbers, under the reviewer's wording
- `summary.json`: the same numbers, machine-readable
- `cells.csv`: one row per world (and depth, arm, ...)

Run everything with `python code/reviewer/run_reviewer.py`, or one script on its own.

| Script | Question | Reads | Time |
|---|---|---|---|
| `r2_q4_construction.py` | Reviewer 2, Q4: disjoint tokens, null space, rho = 1/sqrt(15), two consistent solutions, effect of the link | rebuilt Exp. 2 worlds | seconds |
| `r2_q4_selection.py` | Reviewer 2, Q4: non-identifiability vs optimizer selection | `results/f2/controls_w*_d*_[AB].npz` | about 1 min |
| `r2_q2_variance.py` | Reviewer 2, Q2: between-law vs within-law agreement | `results/_timing_summary.npz` | under 1 s |
| `r2_q3_rehearsal.py` | Reviewer 2, Q3/W5: inference and premise retention after the link under full, 25%, anchors + link, and link-only rehearsal (plus link-only at a higher rate) | `results/f3/controls_w*_d*.npz` (pretrained weights), `controls_pred_*.npz` | about 1 core-minute per world and depth |
| `r2_q5_partial.py` | Reviewer 2, Q5/W4: three lattices, two free translations, one link; resolved vs unresolved queries, theory vs network | new worlds built in the script | about 1 core-minute per world and depth |
| `r2_q3_link_absorption.py` | Reviewer 2, Q3/W5: which premises break and which tokens move when the link is trained without rehearsal | as `r2_q3_rehearsal.py` | about 1 core-minute per world and depth |
| `r2_w2_depth_controls.py` | Reviewer 2, W2 (data for Q1): Exp. 1 at N = 2, 3 under init sd {0.025, 0.05, 0.1} x lr_target {0.015, 0.03}; spread ratio, loss and layer gains; the paper condition is checked against `results/_timing_summary.npz` | new runs of Exp. 1 worlds | 2–7 core-minutes per cell; 360 cells for 30 worlds |
| `r2_q1_shared_gain.py` | Reviewer 2, Q1: replaces the layer products by one shared scalar gain (measured from the layer norms, or closed from the spectrum and initial norms) and compares t* and spread with the network and the full ODE | `r2_w2_depth_controls` cells (worlds 0-9 by default) | 0.5-2 core-minutes per cell |
| `r2_q1_mode_cancellation.py` | Reviewer 2, Q1: checks whether lambda x target strength varies less than lambda across the modes of each law, then runs a decoupled per-mode deep model (each mode on its own scalar ODE) through the paper's emergence criterion | Exp. 1 worlds rebuilt, `results/_timing_summary.npz` (worlds 0-49 by default) | about 1.5 core-minutes per world |
| `r2_q1_sharing_ablation.py` | Reviewer 2, Q1 (Code11): integrates the full vector ODE in the mode basis with the hidden d x d layers shared by all modes (the paper's ODE), shared within each law, or private per mode; compares t* and spread | Exp. 1 worlds rebuilt, `results/_timing_summary.npz` (worlds 0-4 by default; the report uses shared and private on 0-29, within-law on 0-9) | shared 1-3 min, private up to ~10 min per world and depth |
| `r2_q1_update_decomposition.py` | Reviewer 2, Q1 (Code11): in the paper's ODE, splits each mode's error change into its own update, other modes of its law and modes of other laws (through the shared layers), integrated to each law's emergence | Exp. 1 worlds rebuilt (worlds 0-9 by default) | 2-6 min per world and depth |
| `r2_q2_random_designs.py` | Reviewer 2, W3/Q2: 40 law specs drawn by fixed rules (saved as design.json), uniform vs unequal counts; spectral vs frequency-only predictor, regime change, retrieval geometry | new worlds built in the script | about 1 h on 4 cores for N = 1-3 |

The scripts marked "new runs" (r2_q2_random_designs, r2_q3_*, r2_q5_*, r2_w2_*) run new training. They store one file per world and depth in
`results/reviewer_outputs/<name>/cells/`, skip cells that already exist, and
then summarize all cells. Typical use:

    python code/reviewer/r2_q3_rehearsal.py --worlds 0-49 --depths 1-3 --nproc 4
    python code/reviewer/r2_q5_partial.py --worlds 0-49 --depths 1-3 --nproc 4
    python code/reviewer/r2_q5_partial.py --summarize      # tables from existing cells only

`r2_q3_rehearsal.py` also checks, on `--verify-worlds` (default 0-4), that its
full-rehearsal condition reproduces the stored network and prediction exactly.
`r2_q3_rehearsal.py` takes its learning rate and schedule from the stored
records (the paper's settings). `r2_q5_partial.py` uses the current
`relspec.worlds` Exp. 3 defaults (`lr_target` 0.03 and the shorter
F3_SWITCH / F3_AFTER schedule), not the paper's 0.003.

To add an analysis:
1. Write `<reviewer>_<question>_<topic>.py` with a `main()` that ends in `common.write_outputs(...)`.
2. Register it in `ANALYSES` in `run_reviewer.py`.
