# Code and data for "Deficit-Weighted Online Scheduling of Phased-Array Beam Power Transfer for Mobile Industrial IoT Nodes"

> This release corresponds to an earlier version of the manuscript. An updated release accompanying the revised paper will follow. All results are from simulation.

This package contains the simulator, the proposed method (DWS), all baselines, the experiment drivers, the raw
per-instance results, and the scripts that produce every table and figure in the evaluation section of the paper.

Some log and assertion messages printed at run time are in Chinese; identifiers, interfaces and this README are in English.

## 1. Requirements

* Python 3.12 (tested with 3.12.3)
* numpy 2.4.4, scipy 1.17.1 (the LP/MILP solves use SciPy's bundled HiGHS), matplotlib 3.10.8

```
pip install -r requirements.txt
```

No GPU and no commercial solver are needed. Everything runs on CPU.

## 2. Quick check: regenerate all tables and figures from the included results (about 1 minute)

```
bash make_figures.sh
```

This writes `figures/output/` (PDF + PNG figures, LaTeX tables, `eval_numbers.txt`).
We verified that, in a clean copy of this package, the generated `tab_main.tex`, `tab_lp.tex`, `tab_ablation.tex`,
`tab_time.tex`, `eval_numbers.txt`, `fig_outage_numbers.json` and `fig_scene_numbers.json` are byte-identical to the
files used in the manuscript, and the PNG figures are pixel-identical.
(If the font "Liberation Sans" is not installed, matplotlib falls back to "DejaVu Sans"; only the typeface changes.)

## 3. Where each result in the paper comes from

| Paper item | Figure/table script | Result data used | Experiment that produced the data |
|---|---|---|---|
| Table "Average Composite Outage Metric in Each Setting" (`tab:main`) and Fig. "Average composite outage metric versus load" (`fig:meanJ`) | `figures/scripts/mk_eval.py` | `v4_main_cheap.jsonl` | `run_v4_main.py --group cheap` |
| Wilcoxon tests and win/tie/loss counts quoted with the main table | `mk_eval.py` (printed to `eval_numbers.txt`) | `v4_main_cheap.jsonl` | `run_v4_main.py --group cheap` |
| Per-decision run time of DWS (`tab_time.tex`) | `mk_eval.py` | `v4_time_lyap0.jsonl` | `time_lyap0_v4.py` |
| Per-decision run time of the baselines (run-time paragraph of the evaluation) | read directly from the data file | `timing_all_1025/time_all_seq.jsonl` (`per_decision_ms`) | `TIME_SEQ=1 python timing_all_1025/time_all.py timing_all_1025/time_all_seq.jsonl` |
| Fig. "Methods and the outage-metric lower bound at the small scale" (`fig:lp`) | `mk_eval.py` | `supp3_1019/lp.jsonl`, `supp5_lp_1025/lp2.jsonl` | `supp3_1019/run_supp3.py lp` (rho_net 1.0/1.2); `supp5_lp_1025/run_lp2.py` (rho_net 0.9/1.1) |
| Shutdown (compliance) sets of each transmitter | — | `compliance_q1.json`, `compliance_q2.json` | `compliance.py` |
| Fig. "Ablation of the three designs" (`fig:ablation`) | `mk_eval.py` | `supp3_1019/h.jsonl`, `reviews_1015/supp/supp.jsonl`, `reviews_1015/supp2/supp2.jsonl` | `run_supp3.py h`, `reviews_1015/supp/run_supp.py`, `reviews_1015/supp2/run_supp2.py` |
| Fig. "Robustness of the comparison" (`fig:robust`) | `mk_eval.py` | `supp3_1019/summary_b1.json`, `summary_d.json`, `itest.jsonl`; `supp4_1020/s.jsonl`, `itest2.jsonl` | `run_supp3.py b1/idev/itest/dprep/dcheap` + `summarize_supp3.py`; `supp4_1020/run_supp4.py s/idev2/itest2` |
| Fig. "Assignments and stored energy before and after a shutdown" (`fig:outage`) and Fig. "Average stored energy and cumulative outage ..." (`fig:outage_curve`) | `figures/scripts/demo/mkfig.py` | `demo/trace.npz`, `trace_meta.json`, `persons_snap.json`, `v4_main_cheap.jsonl` | `demo/trace.py`, then `demo/dump_persons.py` |
| Fig. "Assembly-line power transfer scenario" (`fig:scene`) | `figures/scripts/scene2/mkfig.py` | `scene2/trace.npz`, `select.json` | `scene2/trace.py` |

## 4. Code layout

| File | Content |
|---|---|
| `sim.py` | Simulator: transmitter layout, received power, conveyor mobility and dwell at stations, personnel entries and transmitter shutdowns, instance generation, unified scoring of the outage metric J |
| `beam.py` | Phased-array pattern (uniform square array) and beam spill-over between nodes |
| `baselines2.py` | **DWS** (`lyapunov(inst, 0.0)`, labelled `lyap0` in the result files) and the SoC-threshold rules (SoC-0, SoC-0.2) |
| `baselines3.py` | HASTE (`haste_rolling`) and TUSA (`xu_tusa`) adapted to our model |
| `baselines_v4.py` | Sawada-RR / -MM / -MMW (`sawada`) and Fluid / Fluid-RS (`fluid_lp`) |
| `methods.py` | Greedy and look-ahead greedy rules, and the clairvoyant MILP |
| `fast.py`, `predictors.py` | Greedy-P (`greedy_pred`), which uses the route and shutdown predictors in `predictors.py` |
| `gate0_v4.py`, `off_expect.py` | Scenario configuration and load calibration (expected shutdown fraction, cached in `off_expect_N*.json`) |
| `compliance.py` | Computes the per-transmitter shutdown sets `compliance_q*.json` read by `sim.py` |
| `summarize_v4_main.py` | Shared constants and statistics helpers used by the summary scripts |
| `timing_all_1025/` | Run-time measurement of all methods |
| `run_v4_main.py` | Main experiment: N in {9, 16}, rho_net in {0.9, 1.0, 1.1, 1.2}, test seeds 80000-80039 |
| `supp3_1019/`, `supp4_1020/`, `reviews_1015/supp*/`, `supp5_lp_1025/` | Supplementary experiments (LP bound, ablation, robustness, storage capacity, parameter re-tuning) with their raw outputs |
| `figures/scripts/` | Table and figure scripts (set `FIG_LANG=en` for the English figures used in the paper) |

## 5. Re-running the experiments from scratch (optional, hours to days of CPU time)

The drivers resume: instances already present in the output file are skipped. To recompute from scratch, move the
included output file away first (otherwise nothing is run). `NPROC` is the number of worker processes. The scripts
were run on Linux (`time_lyap0_v4.py` reads `/proc/self/status`; `time_all.py` without `TIME_SEQ=1` pins processes
to specific CPU cores).

```
# shutdown sets (optional; the cached compliance_q*.json are included)
python compliance.py

# main table: DWS + 11 baselines
python run_v4_main.py v4_main_cheap.jsonl NPROC --group cheap
python time_lyap0_v4.py v4_time_lyap0.jsonl                                   # run time of DWS, single process
TIME_SEQ=1 python timing_all_1025/time_all.py timing_all_1025/time_all_seq.jsonl  # run time of all methods

# supplementary experiments (outputs go next to each script)
cd supp3_1019 && for s in lp h b1 idev itest dprep dcheap; do python run_supp3.py $s NPROC; done && python summarize_supp3.py && cd ..
cd supp5_lp_1025 && python run_lp2.py NPROC && cd ..
cd supp4_1020 && for s in s idev2 itest2; do python run_supp4.py $s NPROC; done && cd ..
python reviews_1015/supp/run_supp.py NPROC  && python reviews_1015/supp/summarize_supp.py
python reviews_1015/supp2/run_supp2.py NPROC && python reviews_1015/supp2/summarize_supp2.py

# illustrative traces for the scene and shutdown figures
cd figures/scripts/scene2 && python trace.py && cd ../demo && python trace.py && python dump_persons.py && cd ../../..
bash make_figures.sh
```

`demo/dump_persons.py` reads `demo/fig_numbers.json`, which is written by `demo/mkfig.py` in Chinese mode
(`FIG_LANG` unset); the included file can be used as is.

Instances are deterministic given the seeds. The LP lower bound has a wall-clock solver limit, so whether a borderline
instance is solved within the limit can depend on the machine.
