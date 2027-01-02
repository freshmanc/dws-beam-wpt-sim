# Perturbed Deficit-Weighted Scheduling (P-DWS) of phased-array wireless power transfer: code, data, and preregistration

Release v2.1. This package accompanies the paper "Perturbed Deficit-Weighted Scheduling of Phased-Array Wireless Power
Transfer to Mobile Nodes" by Jing Li and Ming Zhu. It contains the simulator, all scheduling methods, the experiment
configurations, the raw outputs of every formal run, the preregistration with its revision and four addenda, and the
scripts that compute the tests, tables, and figures. All results are from simulation.

The manuscript text is not part of this package. Version 1 (an earlier manuscript) is kept unchanged in `v1/` and is superseded.

## 1. Contents

| Path | Content |
|---|---|
| `code/sim_v2/` | Simulator, methods (`policies.py`), exact LP/MILP (`exact.py`), drivers (`run.py`, `exact_run.py`), frozen test script (`summ_s6.py`), geometry and calibration tables (`frozen/`, `assets/`) |
| `code/addendum/`, `_F/`, `_G/`, `_H/` | Methods, drivers, specifications, and summary scripts of addenda E, F, G, and H |
| `code/prereg_frozen/` | Copies of the preregistration that the code checks before a formal run |
| `code/PUBLIC_EDITS.json` | Checksums of code files whose comments or messages were edited for release (Section 6) |
| `configs/main/` | Specifications of the main experiments. The specifications of the addenda are in `code/addendum*/specs/` |
| `results/main/` | Raw outputs of the preregistered experiments (one JSON object per line and instance) |
| `results/main_summary/` | Test results (718 tests), descriptive summary, and diagnostics computed from them |
| `results/small_instances_rerun/` | Rerun of the small-instance experiment under the revised preregistration |
| `results/addendum_E/` ... `addendum_H/` | Raw outputs, selected parameters, reports, and logs of the four addenda |
| `results/probe_spillover/`, `probe_horizon/`, `probe_overload/` | Exploratory probes on development seeds. For `probe_overload` only the per-cell summary is available |
| `preregistration/` | Preregistration, revision, four addenda with appendices (Chinese originals with checksums), and an English translation of the main preregistration and its revision (PDF and LaTeX) |
| `analysis/summaries/` | Descriptive summary of the main experiment and evaluation of the small-instance rerun |
| `analysis/figs/`, `analysis/supp/figs/` | Scripts for the figures and tables of the paper and of the Supplementary Material, with their outputs |
| `analysis/audit/` | Independent recomputation of the reported numbers from the raw outputs |
| `analysis/constructed_examples/` | Scripts and outputs of the constructed examples |
| `analysis/exact_maximization/` | Small comparison of the greedy per-slot step with exact maximization: branch-and-bound solver, driver, raw outputs, logs (Section 5) |
| `analysis/solver_check/` | Independent check of that comparison, and check of the HiGHS solver with a minimal failing example (Section 5) |
| `analysis/theory_constants/` | Recomputation of the constants in Section S19 of the Supplementary Material (no simulation) |
| `examples/run_small.py` | Small example that runs every method |
| `tools/` | Helpers used in Section 3 |
| `FILE_MAP.csv` | For each file: checksums of the original and of the public copy, and what was changed |
| `SHA256SUMS` | Checksums of all files of this package |
| `v1/` | Superseded earlier version |

Comments, log messages, and some reports are in Chinese. Method names in the files and in the paper:

| Files | Paper |
|---|---|
| `pdws` | P-DWS |
| `dws0` | backlog variant |
| `greedy`, `greedy_pred` / `gpred` | Greedy, Greedy-P |
| `soc0`, `soc02` | SoC-0, SoC-0.2 |
| `fluid`, `fluid_rs` | Fluid, Fluid-RS |
| `xu_all` | TUSA |
| `haste_h1`, `haste_fn1` | HASTE with H = 1 s and H = 60 s |
| `sawada_rr`, `sawada_mm`, `sawada_mmw` | Group-RR, Group-MM, Group-MMW |
| suffix `_adopt`, `_F`, `_G` | version adopted after tuning (in addendum E/F/G) |
| `A` / `lin` (labels) | measured rectifier / linear rectifier |

`合并Holm.*` in the addendum reports is the joint Holm correction over all supplementary tests up to that addendum.

Seeds: 80000-80999 regression; 81000-81039 main experiments; 82000-82079, 83000-83079, 84000-84079, 85000-85039 formal
runs of addenda E, F, G, H; 90000 and above development, tuning, and probes. Section 5 uses development seeds only (91000-91003, and
93000-93003 in one solver test).

## 2. Environment and small example

Python 3.12 with the packages in `requirements.txt`. No GPU and no commercial solver are needed.
Section 5 also needs a C compiler (`cc`).

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS          # or: sha256sum -c SHA256SUMS
python examples/run_small.py small.json
```

The example runs all methods of the main study and of the four addenda, and the clairvoyant LP and integer program, on
instances with 4 transmitters, 8 nodes, and 600 s, under ten model settings. It took about one to three minutes with four
processes. `--full` adds one instance with 9 transmitters and 20 nodes (several more minutes).
`--compare A.json B.json` compares two outputs bit by bit, without the wall-clock fields.
These instances are for checking the installation; they are not results of the paper.

## 3. Recomputing the reported results from the raw outputs

No simulation is needed.

```
# tests, selections, and summaries: recomputed with the frozen scripts and compared with results/
python tools/make_workspace.py work
python tools/recompute_summaries.py work

# independent recomputation of the reported numbers
cd analysis/audit
for f in a1_main_tables a2_robust_setup a3_scale_opt a4_figdata a5_examples a6_params a7_theory a8_w5 a9_w6 \
         a10_addendum a11_addendum_F a12_addendum_G a13_addendum_H a14_theory_ext; do python $f.py > $f.txt; done
grep -l '不一致\*\*' *.txt           # lists scripts with a mismatch; prints nothing if all agree

# figures and tables (files are rewritten in place)
cd ../figs       && for f in mk_*.py; do python $f; done
cd ../supp/figs  && for f in mk_*.py; do python $f; done
```

In the audit output, `一致` means that the recomputed value agrees with the table or number given in the script, and
`只列重算值` marks values that are only listed. The project versions of `a8`-`a13` also searched the manuscript for the
corresponding sentences. The manuscript is not distributed, so these text comparisons were removed; the recomputation and
the comparison with the generated tables remain. File names such as `sec7_results.tex` in the output only indicate where a
number appears in the manuscript.
`a14` covers Section S19 of the Supplementary Material (constants, exact maximization, solver check). Its expected values are the numbers
of the paper, written in the script. It reruns `recompute_consts.py` and recomputes the comparison from the raw outputs; for the solver
check with other versions and the envelope bound it reads the logs in `analysis/solver_check/logs/`.

Figures and tables:

| Script (in `analysis/`) | Output |
|---|---|
| `figs/mk_tab_main.py` | `tab_main.tex`: main comparison |
| `figs/mk_tab_ablation.py` | `tab_ablation.tex`: ablations |
| `figs/mk_fig_examples.py` | `fig_examples`: constructed examples (reruns them, a few minutes) |
| `figs/mk_fig_robust.py` | `fig_robust`: non-ideal conditions |
| `figs/mk_fig_scale.py` | `fig_scale`: scale, objective weight, storage |
| `figs/mk_tab_decomp.py`, `mk_tab_threshold.py` | `tab_decomp.tex`, `tab_threshold.tex` |
| `figs/mk_tab_ideal_desc.py` | `supp/figs/tab_s_ideal_desc.tex` |
| `figs/mk_energy.py`, `mk_text_numbers.py`, `mk_probe_r25.py` | `*_numbers.json`: numbers quoted in the text |
| `supp/figs/mk_supp_addendum.py` | addendum E: `tab_s_tune_*`, `tab_s_tuned_*`, `tab_s_energy_*`, `tab_s_rejoin*`, `fig_s_energy` |
| `supp/figs/mk_supp_addendum_F.py` | addendum F: `tab_s_tuneF_*`, `tab_s_tunedF_*` |
| `supp/figs/mk_supp_addendum_G.py` | addendum G: `tab_s_tuneG_*`, `tab_s_tunedG_*`, and `figs/tab_spill.tex` of the main text |
| `supp/figs/mk_supp_addendum_H.py` | addendum H: `tab_s_cond_*`, and `figs/tab_tuned_cond.tex` of the main text |
| `supp/figs/mk_supp_cells.py` | per-cell tables of the preregistered experiments |
| `supp/figs/mk_supp_tests.py` | `tab_all_tests.tex`: all 718 tests |
| `supp/figs/mk_supp_examples.py`, `mk_supp_probes.py`, `mk_supp_bconst.py`, `mk_supp_scene.py` | examples, probes, bound constant, deployment layouts |

What we checked for v2.1: in a fresh copy of this package with a new virtual environment and the versions in `requirements.txt`, on macOS (arm64), we ran all
commands of Sections 2 and 3 and the `--dry` command of Section 4.

- The 29 test, selection, and summary files of `recompute_summaries.py` agree with `results/`: 27 are byte-identical, and two
  (`E1.json` and `合并Holm.json` of addendum E) differ only in the last floating-point digits (relative difference below 1e-14).
- The audit scripts report no mismatch (771 comparisons, 66 of them in `a14`; `a5`-`a7` only print values).
- All regenerated tables (`.tex`), number files (`.json`), and PNG figures are byte-identical to those included. Regenerated PDF
  figures differ in the file (time stamp) but not in the rendered image.
- The small example ran without errors. For v2.0 it gave bit-identical results with the original frozen code and with this public copy (wall-clock fields
  excluded); the simulator and the methods have not changed since, and we did not repeat that comparison.
- Section 5: all 28 runs of `out/main` and the MILP comparison for seed 91001 were repeated and are bit-identical to the included outputs (time fields excluded).
  Branch and bound was compared with enumeration again: 400 and 2,000 random small instances, 204 and 848 reduced slots, and 143 + 8 complete slots (9 transmitters,
  20 nodes); the largest relative difference is 5e-16.
- Solver check: repeated for HiGHS 1.12.0 (minimal example, 300 small instances, options, the 48 + 300 slots, the earlier per-slot check for both rectifiers, the sample-path relaxation), with the
  same results as in the logs. The runs with other HiGHS versions and SCIP
  and the scripts `b3_min.py`, `b7_1161.py`, `c2_build.py`, `c2_solve.py`, and `c3_cmp.py` were not repeated with this public copy.

No formal experiment was repeated.

## 4. Running the experiments again

The formal runs took days on a multi-core server; we did not repeat them with this public copy. To run them, work in a
directory made by `tools/make_workspace.py`. Each driver documents its command line in its header, for example

```
cd work/sim_v2
python run.py ../../configs/main/M1_fast.json OUT.jsonl 8 --formal ../prereg_frozen/S6_预注册_v3.md --dry
```

With `--dry` the driver checks the code, the specification, and the preregistration and lists the number of jobs; without it, the runs start.

- The drivers refuse a formal seed unless the code, the specification, and the preregistration match their frozen checksums.
- The batch drivers of the addenda (`add_run.py`, `F_run.py`, `G_run.py`, `H_run.py`) and the `start_*.sh` scripts need Linux:
  they bind processes to fixed processor cores. Adapt the core list to your machine.
- `code/sim_v2/regress.py` compares with outputs of an earlier code version that are not included, so it does not run here.
  Its original report is `code/sim_v2/results/REGRESS_RESULT.md`.

## 5. Exact per-slot maximization and solver check

Added in v2.1; Sections S19.4 and S19.5 of the Supplementary Material.

**What was compared.** P-DWS chooses the targets in each 1 s slot with a greedy procedure. Here the same scheduler is run with exact
maximization of the per-slot objective under the measured rectifier, on four instances with 9 transmitters and 20 nodes.
**There is one development seed per load level (91000-91003 at ratios 0.9, 1.0, 1.1, 1.2). The results are descriptive: no test was made,
and nothing was tuned on them.** The comparison was run after all other experiments and was not preregistered. The exact version uses the
true rectifier curve when it selects targets, which the evaluated greedy procedure does not; `gtrue` (greedy with the true curve) separates the two effects.
The solver times are those of C code and Python code and do not compare the algorithms.

| Path in `analysis/exact_maximization/` | Content |
|---|---|
| `code/bnb.c`, `code/slot_solver.py` | Branch and bound (no piecewise-linear error, pruning tolerance 1e-12); the per-slot objective; a piecewise-linear MILP used only for comparison |
| `code/drive.py` | Closed-loop run. Modes: `frozen` (scheduler of `code/sim_v2`, unchanged), `greedy` (new driver, original greedy step), `gtrue`, `bnb` (exact), `chk` (greedy trajectory, all solvers evaluated in each slot) |
| `code/fullenum.c`, `t_small.py`, `t_real.py`, `t_full.py` | Comparison of branch and bound with exhaustive enumeration |
| `code/t_n16.py` | Solver time at 16 transmitters, 40 nodes (first 400 slots, no closed-loop run) |
| `code/ana.py`, `code/ana_milp.py` | Summaries of `out/` |
| `code/compare_runs.py` | Comparison of two outputs without the time fields |
| `out/main/`, `out/milpchk/`, `out/time/` | Raw outputs per slot and schedules: closed loop; MILP comparison; two partial timing runs |
| `logs/` | Logs. In `small*.log` the label `MILP(0.01%)` is a misprint for 0.1%. `*first_*` are earlier runs: one with presolve on, one that stopped with a division by zero in a slot whose optimum is 0 |

In the file names, `xiaoA` is the measured rectifier and `lin` the linear one.

```
cd analysis/exact_maximization
cc -O3 -shared -fPIC -o code/bnb.so code/bnb.c -lm
cc -O3 -shared -fPIC -o code/fullenum.so code/fullenum.c -lm
cc -O3 -shared -fPIC -o ../solver_check/code/a1_enum.so ../solver_check/code/a1_enum.c -lm

python code/ana.py; python code/ana_milp.py                   # summaries of the included outputs

mkdir new                                                      # rerun one instance (seconds) and compare
python code/drive.py 91001 1.0 xiaoA bnb new
python code/compare_runs.py new out/main
NO_MILP=1 xargs -P 4 -L 1 sh -c 'python code/drive.py $0 $1 $2 $3 new' < out/main/jobs.txt     # all 28 runs of out/main (about 1 min)
mkdir new_chk                                                  # out/milpchk, about 30 min per seed
python code/drive.py 91001 1.0 xiaoA chk new_chk
python code/compare_runs.py new_chk out/milpchk

python code/t_small.py; python code/t_real.py                  # t_small overwrites out/small.json
python code/t_full.py 91000 0.9                                # all 9 transmitters and 20 nodes, minutes per seed
cd ../solver_check                                             # second, independently written enumeration
python code/a1_check.py ../exact_maximization code/a1_enum.so small       # also: real; full 91000 0.9
python code/a3_recalc.py ../exact_maximization ../exact_maximization      # tables recomputed from the raw outputs
```

**The solver problem.** HiGHS 1.12.0, the version inside SciPy 1.17.1 and 1.18.1, can report a worse solution of a piecewise-linear MILP as optimal,
with a bound below the true optimum. To reproduce it with NumPy and SciPy only:

```
python analysis/solver_check/code/highs_version.py
python analysis/solver_check/code/b3_reproduce.py
```

The example (62 variables, 53 constraints) includes a feasible solution with objective -47.436 (largest violation 8e-10). With default settings,
SciPy 1.17.1 and 1.18.1 return -45.316 as "optimal"; with `presolve=False` they return -48.381. SciPy 1.15.3 and 1.16.3 (HiGHS 1.8.0) return -48.381 in both cases.

What we found (details in `analysis/solver_check/logs/`):

- *Trigger.* The errors occurred when the first breakpoint of the piecewise-linear curve equals the power of a single transmitter, so that
  one constraint has no slack. With the first breakpoint at 0.999 times that value, version 1.12.0 made no error in the same tests. This was inferred from controlled
  runs; the cause in the HiGHS source was not traced.
- *Small instances* (300 instances, breakpoint error 1% and 0.1%; `b5all.out`). With the original breakpoints, 1.11.0 and 1.12.0 failed with presolve on and, at 0.1%, also with presolve
  off; 1.13.1 and 1.14.0 failed in 3 cases at 0.1%. 1.16.1 made other errors, which the shifted breakpoint did not remove. 1.10.0 and SCIP 10.0.1 made none
  (two models without a reference value in the SCIP run are not counted).
  In the formulation with input equalities, 1.12.0 was correct with presolve on and failed in 3 of 600 runs with presolve off.
- *Slots of the comparison* (version 1.12.0). Presolve off: 48 errors in 14,799 slots, the worst solution at 0.851 of the optimum. Default settings:
  errors in 5 of these 48 slots and in 7 of 300 other sampled slots. Shifted breakpoint: none in these 348 slots.
- *Consequence.* Exact P-DWS uses branch and bound, not the MILP.
- *Other results of the paper.* The MILPs of the earlier per-slot check have no segment-selection variables; recomputed with 1.12.0 and 1.16.1 they agree with the exact
  optimum (linear rectifier) or stay above it (envelope bound). For the 20 small instances (`R25`) and the LPs of the storage study we only checked that the stored
  values are consistent; they were not solved again. The optimality gaps of `R25` therefore rely on the bound reported by HiGHS. The preregistration lists SciPy 1.17.1
  for the formal runs; the installed solver version was not checked separately.

| Script in `analysis/solver_check/code/` | Purpose; log |
|---|---|
| `b1_repro.py`, `b2_settings.py`, `b3_min.py` | Find failing instances, try versions and options, reduce one to the minimal example; `b2.out`, `b3.out`, `b3rep.out` |
| `b5_dump.py`, `b5_solve.py`, `b7_1161.py` | 300 instances in three formulations, by solver version; `b5all.out` |
| `b4_dump.py`, `b4_hull.py`, `per_slot_bounds.py` | Slots of the four trajectories (about 115 MB each, not included) and the earlier per-slot check; `b4_dump.out`, `b4_hull.out` |
| `b6_real.py` | The 48 failing slots and 300 others; `b6.out` (needs the slots from `b4_dump.py`) |
| `c1_stored.py`, `c2_build.py`, `c2_solve.py`, `c3_cmp.py`, `c4_jrt.py` | Clairvoyant MILP and LPs: stored values, short development instances in several solvers, sample-path relaxation; `c1.out`, `lp*.out`, `mip*.out`, `c3.out`, `c4.out` |

```
cd analysis/solver_check
pip install highspy==1.12.0                                    # or another version; only for b2, b5_solve, b7, c2_solve
python code/b5_dump.py ../exact_maximization b5.pkl
python code/b5_solve.py b5.pkl
python code/b4_dump.py ../exact_maximization 91001 1.0 xiaoA . ../exact_maximization/out/main/sched_xiaoA_91001_frozen.npy
python code/b4_hull.py code/per_slot_bounds.py ../exact_maximization/code/bnb.so slots_xiaoA_91001.npz scipy hull.json
python code/c1_stored.py ../..
```

In the logs, `原` is the original formulation, `让开` the shifted breakpoint, `等式` the formulation with input equalities, `默认` default settings, `关预处理`
presolve off, and `错` the number of errors.

## 6. Code version and changes made for release

**Code version `a2a4f352f7ba`.** This identifier, recorded in every raw output as `code_sha` and quoted in the paper, is not a
Git commit. It is the first 12 hexadecimal digits of a SHA-1 over the list of file names and SHA-1 checksums of the 49 files of
the frozen simulator (`code/sim_v2/results/MANIFEST_a2a4f352f7ba.json`). `python code/sim_v2/provenance.py` prints it. The
addenda use the same simulator and add their own modules, whose SHA-256 checksums are listed in the appendices of the addenda.

**Changes.** The following edits were made in the public copies; `FILE_MAP.csv` lists them file by file with both checksums.

- Raw outputs and logs: the host name, the user name, and absolute paths were replaced by `compute-host`, `user`, and
  `/path/to/workdir`. A few log lines had internal role names or a time-zone remark reworded. No other field was changed.
- Code: internal role names in comments and messages were reworded, and one private search path was replaced. The algorithms are unchanged.
- Code checks: an edited comment changes a file's checksum. `code/PUBLIC_EDITS.json` therefore records, for each edited code file, the
  checksums of the original and of the public copy. The checks use the original checksum only if the file is identical
  to the recorded public copy, so any further change to the code is still detected.
- Analysis scripts: input paths follow the layout of this package, text comparisons with the manuscript and internal word filters were removed.
- Files added in v2.1: absolute paths in two logs were replaced, a few comments and one log label were reworded, five files have English names, and paths follow this
  package. No number was changed. `per_slot_bounds.py` contains six functions copied verbatim from the script of the earlier per-slot check; the rest of that script
  is not included. Written for this release: `compare_runs.py`, `highs_version.py`, and the logs `a1_small.out`, `a1_real.out`, `highs_versions.out` (the first
  output of these three checks had not been kept, so they were run again). The script that generated `s3v2_consts.json` is not included either.
- 18 calibration files in `code/sim_v2` (`compliance_ext_q1.json` and 17 `off_expect_*.json`) were regenerated with
  `prep_assets.py`. They contain expected shutdown fractions and compliance tables and no
  scheduling result. All 18 files have the SHA-1 checksums recorded in the frozen manifest.
- Six specification files of addendum E (`E1_scan`, `E1_scan_ext1`, `E1_formal_A`, `E1_formal_lin`, `E2_confirm`, `E2_formal`) were
  rebuilt from the published raw outputs with `add_summ.py`. Their SHA-256 values equal those in the appendix of addendum E.

Comments refer to internal code-review notes (for example `S5_代码审查_v1.md`, "审查 L11") that are not included.

**Preregistration.** The preregistration, its revision, and the addenda are in Chinese and are reproduced byte for byte, because their
checksums are quoted in the paper and recorded in the outputs. They were frozen without a third-party timestamp. They therefore
still contain working names of the project: "Spark" is the compute server, and internal role names and names of internal
documents also occur. The English translation covers the main preregistration and its
revision; the addenda are available only in Chinese. The Chinese originals are authoritative. It states that the theorem covers only the linear rectifier,
which was the scope at that time; the paper later extends the theorem to any nondecreasing rectifier and adds translator's notes at these places in its supplement.

## 7. Changes from v2.0 to v2.1

- Added `analysis/exact_maximization/`, `analysis/solver_check/`, and `analysis/theory_constants/`.
- Added `analysis/audit/a14_theory_ext.py`.
- README: this section, Section 5, and the updated list of checks. `FILE_MAP.csv`, `SHA256SUMS`, and `requirements.txt` were updated.
- `a10`-`a13`: the project versions changed only in their comparisons with the manuscript, which are not part of the public copies. The public copies are
  unchanged; the checksums of the originals in `FILE_MAP.csv` were updated.
- Unchanged: the simulator and all methods, the configurations, all raw outputs and summaries of v2.0, the preregistration, all figures and tables, and `v1/`.

## 8. License

MIT, see `LICENSE`.
