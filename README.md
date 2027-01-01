# Perturbed Deficit-Weighted Scheduling (P-DWS) of phased-array wireless power transfer: code, data, and preregistration

Release v2.0. This package accompanies the paper "Perturbed Deficit-Weighted Scheduling of Phased-Array Wireless Power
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
| `code/PUBLIC_EDITS.json` | Checksums of code files whose comments or messages were edited for release (Section 5) |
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
runs of addenda E, F, G, H; 90000 and above development, tuning, and probes.

## 2. Environment and small example

Python 3.12 with the packages in `requirements.txt`. No GPU and no commercial solver are needed.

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
         a10_addendum a11_addendum_F a12_addendum_G a13_addendum_H; do python $f.py > $f.txt; done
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

What we checked: in a fresh copy of this package with the versions in `requirements.txt`, on macOS (arm64), we ran all
commands of Sections 2 and 3.

- The 29 test, selection, and summary files of `recompute_summaries.py` agree with `results/`: 27 are byte-identical, and two
  (`E1.json` and `合并Holm.json` of addendum E) differ only in the last floating-point digits (relative difference below 1e-14).
- The audit scripts report no mismatch (705 comparisons; `a5`-`a7` only print values).
- All regenerated tables (`.tex`), number files (`.json`), and PNG figures are byte-identical to those included. Regenerated PDF
  figures differ in their time stamps.
- The small example gives bit-identical results with the original frozen code and with this public copy (wall-clock fields excluded).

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

## 5. Code version and changes made for release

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
revision; the addenda are available only in Chinese. The Chinese originals are authoritative.

## 6. License

MIT, see `LICENSE`.
