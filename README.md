# Quantum-Inspired QUBO Approach for Temporal Computation Offloading in UAV Edge Networks

Code, configurations, instance data, and raw results to replicate the experiments of the paper *"Quantum-Inspired QUBO Approach for Temporal Computation Offloading in UAV Edge Networks"* (Diego Medeiros de Abreu, Fabricio Souza Luiz, Antônio Jorge Gomes Abelém, Marcos César de Oliveira, José Erinaldo da Fonseca, Daniel Haro, Erico Souza Teixeira, Anderson Santos).

The repository has no manuscript text or figures. The programs write the generated tables and plots locally.

## Quick start (Windows)

```
git clone https://github.com/DiegoAbreuSWB/qubo-uav-offloading_paper2
cd qubo-uav-offloading_paper2/02_code
python -m venv .venv
.venv\Scripts\python -m pip install --no-deps -r requirements-lock.txt
.venv\Scripts\python reproduce_small.py
```

The last command solves a few instances of each kind and prints `PASS` or `FAIL` for each check, in about one minute. The checked-out files take about 220 MB.

## Contents

| Folder | Content |
|---|---|
| `02_code` | Models and solvers (`uavsched`), one program per battery (`batteries`), data importers (`datasets`), analyses (`analysis`), independent checks (`verify`, `tests`), and the unchanged programs of the first version of the paper (`legacy`) |
| `03_configs` | Configuration of every battery, calibration results, and measured time ratios. Changes made before a run are listed inside each file with their reasons |
| `04_data` | Manifests of the external data (source, version, licence, digests, transformations) and the processed windows used here |
| `05_runs` | Raw results: `rows.jsonl` has one line per instance and method; `jobs.jsonl` has the status and time of every job; `run_history.jsonl` has the calls |
| `06_analysis` | Summaries and paired tests computed from `05_runs` |
| `01_audit/historical_results` | Archived results of the first version, used by the regression checks |
| `experiment_manifest.json` | Hardware, versions, units, commands, and run counts |

| Battery | Question |
|---|---|
| E00 | Regression of the first results, certified optima, explicit QUBOs, second implementation of the physical model |
| E01, E02 | Proposal rule of the annealer; penalty weights |
| E03 | Scalability from 50 to 1000 tasks under several capacity rules |
| E04 | Cost components and shared uplink, in physical units |
| E05 | Controlled scenarios without the preferred edge slot and server |
| E06, E06B | Large tasks; heterogeneous tasks and servers |
| E07, E08 | Link measured in flight (FlyPaw); uplink derived from 5G power measured in flight (Ericsson) |
| E09 | Arrivals, requests, and priorities of the Google 2011 cluster trace |
| E10 | Compact QAOA circuits, with and without noise models |

## 1. Environment

The runs used Python 3.12.14 on Windows 11 (x64). The exact package versions are in `02_code/requirements-lock.txt`.

```
cd 02_code
python -m venv .venv
.venv\Scripts\python -m pip install --no-deps -r requirements-lock.txt      (Windows)
.venv/bin/python -m pip install --no-deps -r requirements-lock.txt          (Linux, macOS)
```

`sspilib` and `colorama` are needed only on Windows; remove these two lines on other systems if they fail to install. We tested the programs only on Windows.

All commands below run from `02_code` with the Python of this environment. No account, token, or quantum hardware is needed; fake backends come with `qiskit-ibm-runtime`.

## 2. Small reproduction (about one minute)

```
python reproduce_small.py
```

It generates or imports a few instances of each kind (normalized scenario of the first version, physical model, measured link, cluster trace) and one QAOA circuit, solves them with every method, re-evaluates every schedule with a second program that shares no code with the model, exports schedules, runs the paired analysis, and draws one figure. It then compares the results with `reference_small.json` and prints `PASS` or `FAIL` for each check: schedules, counts, and feasibility must be equal and costs must agree within 1e-9; the QAOA circuits at the angles stored in `05_runs/E10` must give the recorded success probabilities within 1e-9; and after a new search of the angles the success probability must agree within 0.05 percentage points. The output goes to `05_runs/small_reproduction`. This tests the executable path; it does not replace the batteries.

Unit tests (about one minute): `python -m pytest -q tests`. `tests/test_formulation.py` evaluates the capacity constraints as printed in the paper and compares them with the loads that the program reserves: uploads and processing that overlap like a pipeline, real collisions, servers and cloud behind one access point, separate access points, an upload across an outage, and scenarios without uploads.

## 3. External data

The processed windows are included, so nothing has to be downloaded to run the batteries. To repeat the import:

```
python -m datasets.download google2011 flypaw      (about 24 MB; every file is checked against its SHA-256)
python -m datasets.google2011
python -m datasets.flypaw
python -m datasets.ericsson                         (needs a manual download, see below)
```

* Google cluster-usage traces 2011 (clusterdata-2011-2), CC BY 4.0, https://github.com/google/cluster-data
* AERPAW-FlyPaw flight measurements, CC0 1.0, https://doi.org/10.5061/dryad.0gb5mkm8d (files taken from the repository of the same project; digests equal to those published by Dryad)
* Ericsson 5G NSA measurements on AERPAW, CC0 1.0, https://doi.org/10.5061/dryad.wh70rxx06. Dryad asks for a login, so the download is manual: put `Ericsson_Amir.zip` and `README.md` in `04_data/raw/dryad_ericsson`; the importer checks their SHA-256. We used a public copy on GitHub whose size and digests equal those published by Dryad (address in `04_data/manifests/ericsson.json`). Its measured throughput is **downlink**; the battery derives an uplink rate from the received signal power

## 4. Full batteries

`python -m batteries.<name>` resumes where it stopped: finished jobs are read from `05_runs/<battery>/jobs.jsonl` and skipped. To repeat a battery from zero, move its folder out of `05_runs` first. Run the lines of each block in order. Lines marked **c** repeat a calibration whose result is already stored in `03_configs`; skip them to use the stored settings. The time of a battery is roughly the sum of its job times divided by the number of workers, plus about half a minute for the first compilation.

| Command after `python -m` | Jobs finished | Workers used | Sum of job times | Remark |
|---|---|---|---|---|
| **Checks and certified optima (E00)** | | | | |
| `batteries.e00_regression` | 292 of 292 | 8 | 4 min | recomputes the archived costs and certifies the optima |
| `batteries.e00_qubo` | 120 of 120 | 2 | 46 min | enumerates explicit QUBOs |
| `batteries.e00_physical` | 167 of 167 | 6 | 7 min | second implementation of the physical model |
| **Proposal rule (E01)** | | | | |
| `batteries.e01_ablation` | 650 of 650 | 8 | 43 min |  |
| `batteries.e01_ablation --draws` | 300 of 300 | 5 | 45 min | non-adversarial scenarios |
| `batteries.e01_ablation --time` | 8 of 8 | 1 | 7 min | equal run time |
| **Penalty weights (E02)** | | | | |
| `batteries.e02_penalty` | 880 of 880 | 8 | 3 min | includes its calibration seeds |
| `batteries.e04_components --sweep` | 100 of 100 | 7 | 5 min | physical model, after the E04 calibration |
| **Scalability (E03)** | | | | |
| `batteries.e03_scalability` | 1278 of 1278 | 5 | 175 min |  |
| `batteries.e03_scalability --large --workers 2` | 20 of 20 | 2 | 68 min | largest heterogeneous instances |
| `batteries.e03_scalability --time` | 45 of 45 | 1 | 1 min | run times |
| `batteries.e03_controls --calibrate` | 108 of 108 | 10 | 24 min | **c** |
| `batteries.e03_controls --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e03_controls` | 1170 of 1170 | 10 | 94 min | temperature, budget, equal run time with the first ratios |
| `batteries.e03_controls --large --workers 2` | 20 of 20 | 2 | 4 min |  |
| `batteries.e03_equal_time --ratio` | -- | 1 | -- | **c**, time ratios with the full budget |
| `batteries.e03_equal_time` | 920 of 920 | 4 | 11 min | equal run time, used in the paper |
| `batteries.e03_equal_time --large --workers 1` | 20 of 20 | 1 | 2 min |  |
| **Components and shared uplink (E04)** | | | | |
| `batteries.e04_components --calibrate` | 880 of 880 | 10 | 113 min | **c** |
| `batteries.e04_components --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e04_components` | 1040 of 1040 | 10 | 26 min |  |
| **Controlled scenarios without the preferred edge slot and server (E05)** | | | | |
| `batteries.e05_preference` | 344 of 344 | 8 | 56 min | both versions of every instance |
| **Large tasks (E06)** | | | | |
| `batteries.e06_scenarios E06 --calibrate` | 240 of 240 | 12 | 20 min | **c** |
| `batteries.e06_scenarios E06 --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e06_scenarios E06` | 300 of 300 | 10 | 14 min |  |
| **Heterogeneous tasks and servers (E06B)** | | | | |
| `batteries.e06_scenarios E06B --calibrate` | 240 of 240 | 12 | 12 min | **c** |
| `batteries.e06_scenarios E06B --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e06_scenarios E06B` | 300 of 300 | 10 | 10 min |  |
| **Measured link (E07)** | | | | |
| `batteries.e07_flypaw --calibrate` | 720 of 720 | 10 | 112 min | **c** |
| `batteries.e07_flypaw --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e07_flypaw` | 900 of 900 | 10 | 36 min |  |
| **5G flights (E08)** | | | | |
| `batteries.e08_ericsson --calibrate` | 640 of 640 | 6 | 14 min | **c** |
| `batteries.e08_ericsson --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e08_ericsson` | 800 of 800 | 6 | 171 min |  |
| **Cluster trace (E09)** | | | | |
| `batteries.e09_google --calibrate` | 720 of 720 | 10 | 192 min | **c** |
| `batteries.e09_google --ratio` | -- | 1 | -- | **c**, time ratios |
| `batteries.e09_google` | 900 of 900 | 10 | 37 min |  |
| **Compact QAOA (E10)** | | | | |
| `batteries.e10_qaoa --angles` | 63 of 63 | 3 | 193 min | angle search without noise |
| `batteries.e10_qaoa` | 35 of 35 | 2 | 76 min | noise models |

Commands with `--time` or `--ratio` measure run time. Run them alone, with nothing else active; they use one process. The other commands accept `--workers N`, and the number of workers does not change the results.

What should be identical and what may differ:

* Results with a fixed number of proposals are deterministic: the same instance and seed give the same schedule. `python -m verify.replay` runs recorded jobs again and compares all values by the rules in `verify/compare.py`, which are listed below.
* Samples of noisy circuits (`E10`, rows with `kind` = `sampled` and a fake backend) agree within sampling error and not bit by bit: for the same seed the Qiskit compiler returns one of several equivalent circuits. `verify.replay` compares these rows statistically. Noise-free results are identical.
* Rules of the comparison. (1) Schedules, counts, states, and feasibility must be equal. (2) Real numbers must agree within 1e-9, because processors with other vector instructions round the last digits differently. (3) A numerical search of QAOA angles can stop at a slightly different point on another processor, so its outcome (approximation ratio, probability of success) is compared and not the angles, within 0.0005 (0.05 percentage points, half a unit of the last digit printed in the paper). (4) The searches of the first analysis with two and three layers (`E10`, restricted range) run once from one start with a limit on the evaluations. Their end point depends on the rounding: single success probabilities changed by up to 1.1 percentage points in our check. The verifier recomputes their recorded values at the recorded angles, within 1e-9, and lists every new search that ends elsewhere. No conclusion of the paper rests on them.
* Both kinds of result are in `05_runs`: `replay_check.json` (the processor of the runs) and `replay_check_without_avx2.json` (the same processor with AVX2 and FMA disabled in the numerical libraries, which changes the rounding).
* The rows of `SA_time` use the time ratios in `03_configs/*.time_ratio.json`. They are reproduced with the stored ratios; measuring the ratios again on another machine changes them.
* `E01_time` and `E03_time` contain measured times and vary between runs.
* The MILP has a time limit. On a slower machine some of the largest instances may end without a certificate; the status is recorded in each row.

## 5. Analyses, tables, and figures

```
python -m analysis.report_e00;  python -m analysis.e01;  python -m analysis.report_e01;  python -m analysis.e01_time
python -m analysis.e02;  python -m analysis.report_e02
python -m analysis.e03;  python -m analysis.report_e03;  python -m analysis.e03_controls;  python -m analysis.e03_equal_time;  python -m analysis.e03_time
python -m analysis.report_e10
python -m analysis.calibration_report E04 E06 E06B E07 E08 E09;  python -m analysis.report_calibration
python -m analysis.physical E04 E06 E06B E07 E08 E09
python -m analysis.report_physical E04 E06 E06B E07 E08 E09 tests
python -m analysis.e07_executor;  python -m analysis.e05;  python -m analysis.fig_inputs
python -m analysis.e05_preference;  python -m analysis.report_controlled
python -m analysis.achieved_times;  python -m analysis.text_facts
python -m verify.plan_fallbacks;  python -m analysis.metric_provenance
```

They read `05_runs` and write `06_analysis` and `07_figures_tables`. The second folder is not in the repository; the programs create it with the LaTeX source of the tables and plots. `analysis.achieved_times` reads the run times of the comparisons at approximately equal run time from the records. `analysis.text_facts` writes further numbers quoted in the text. `verify.plan_fallbacks` counts which rule placed each task when a plan made for another link was executed, and what the means would be without the plans that the third rule made feasible; it solves some instances again. `analysis.metric_provenance` writes `06_analysis/metric_provenance.csv`: each summary gain or time ratio quoted in the text with its definition, sample, and unrounded value, under both definitions of a gain. `analysis.inherited_figures` compares the values plotted in the figures kept from the first submission with the records; it needs the figure sources of the paper, which are not here (option `--figures`).

`06_analysis/E10_report.txt` is the text that `analysis.report_e10` prints. Two further programs write to `06_analysis`: `python -m verify.distinct_instances` counts the distinct task sets of each scenario (`analysis.e05` reads its output), and `python -m verify.alternative_optima` repeats part of a battery to see how much waiting and cloud use may differ between schedules of equal, optimal cost.

## 6. Transmission model of the physical batteries

The configured channel fraction is a share of **time**. During an upload, the UAV transmits over the whole channel at power `tx_power_w` for that fraction of each slot and is silent otherwise. The upload therefore advances at the fraction times the full-channel rate, and the energy is the power multiplied by the time during which the radio transmits (`02_code/uavsched/physical.py`; `oracle.py` is an independent implementation of the same rule). Slots without link and the unused part of the last slot use no transmission energy.

| Battery | Fraction per upload | Power while transmitting | Mean power during an uninterrupted upload |
|---|---|---|---|
| E04, E06B, E09 | 1/4 | 0.2 W | 0.05 W |
| E06 | 1/4 | 0.5 W | 0.125 W |
| E07 | 1 | 0.2 W (assumed) | 0.2 W |
| E08 | 1 | 0.2 W | 0.04 W |

In E08 the derived rate already includes the 20% of the time that the carrier gives to the uplink, so the configuration holds the mean power, 0.04 W. The 24 shares of one control of E04 and the 48 shares of E06B remove the uplink limit on purpose and do not represent one physical channel, which holds four uploads of 1/4.

## 7. Scope

* The physical batteries are simulations. Latency, energy, and lateness are model outputs, not measurements. The measured quantities are the uplink of two flights (`E07`), the received 5G power, interruptions, and downlink goodput of two other flights (`E08`), and the arrivals, requests, and priorities of the cluster trace (`E09`). The uplink rate of `E08` is derived and not measured.
* QAOA results come from classical simulation of circuits with at most 8 qubits, with and without noise models.
* Runs replaced before the evaluation are not included, because no result uses them. The reasons are in the configurations (`changes_before_evaluation`, `changes_before_the_run`).
* `run_info.json` records digests of the code and of the configuration at the time of each run. Some descriptive sentences of the configurations were edited later, so the digest of a configuration can differ; no parameter was changed in these edits.

## First version

The programs of the first version of the paper are in `02_code/legacy`, with their own `README.md`.

## Citation

If you use this code, please cite the paper (the full citation will be added after publication).
