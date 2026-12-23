# DA-AVQC: replication package and manuscript source

Replication package for *"DA-AVQC: A Drift-Aware Adaptive Variational Quantum Classifier with
Recovery-Speed Evaluation for Intrusion Detection under Covariate/Data Drift and Quantum Hardware-Noise
Drift"* (Koreddi et al., IEEE Access). Release tag `v1.0-ieee-access` corresponds to the submitted article.

It contains an independent re-implementation of the full pipeline, dataset download and preparation, the
configuration, pinned dependencies, per-seed results of every experiment, and the LaTeX source of the
article, whose tables are built from archived values. All quantum results are simulations; no quantum
processor is used.

The original scripts behind Tables 4-23 of the article are not released. Their cell values are archived in
`manuscript/data/original/`, and every experiment behind them is re-run by this package (Section VI-O and
Table 24 of the article compare the two).

## 1. Install

Tested with **Python 3.12.10** on Windows 11 (x86-64). Linux and macOS work with the same commands.

```bash
git clone https://github.com/venky4321/DA_AVQC-IEEE1.git
cd DA_AVQC-IEEE1
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # exact pinned versions
```

## 2. Download the data

```bash
python download_data.py           # NSL-KDD, UNSW-NB15, ToN-IoT, CICIoT2023 -> data/  (about 115 MB)
```

| File in `data/` | Dataset | Source mirror |
|---|---|---|
| `KDDTrain+.txt`, `KDDTest+.txt` | NSL-KDD (125,973 / 22,544 records) | github.com/defcom17/NSL_KDD |
| `UNSW_NB15_training-set.csv` | UNSW-NB15 official training split (175,341) | GitHub mirror (Nir-J) |
| `train_test_network.csv` | ToN-IoT network dataset (211,043) | huggingface.co/datasets/codymlewis/TON_IoT_network |
| `ciciot_benign.csv`, `ciciot_ddos.csv` | CICIoT2023 benign + DDoS-ACK-Fragmentation captures | huggingface.co/datasets/bencorn/CIC-IoT-2023 |

## 3. Quick test (about 10 minutes, one core)

```bash
python experiments.py --suite principal --seeds 1 --datasets NSL-KDD --workers 1
```

This writes `results/raw/principal_NSL-KDD_s0.json` (one dataset, one seed, all drift conditions and models).
Use `--force` to overwrite archived results.

## 4. Reproduce the tables, one command per table group

Runtimes are wall-clock with `--workers 15` on an AMD Ryzen 7 7435HS (8 cores / 16 threads, 16 GB RAM).
Finished jobs are skipped on rerun, so interrupted runs resume.

| Command | Produces (article numbering) | Runtime |
|---|---|---|
| `python experiments.py --suite principal --seeds 10` | per-seed streams for the analogues of Tables 4-11, 13-17, 20-21; Figs. 1-5, 7-8, 12 | about 30-60 min |
| `python experiments.py --suite real --seeds 5` | Table 12, Fig. 6 (KDDTest+ ordering, CICIoT2023 ramp) | about 1 min |
| `python experiments.py --suite family --seeds 10` | Tables 22-23, Fig. 13 (emerging families at 50/5/1% prevalence) | about 30 min |
| `python experiments.py --suite threshold` | Table 18, Figs. 9-10 (17 calibration profiles) | about 17 min |
| `python experiments.py --suite aer` | Table 19, Fig. 11 (Qiskit Aer density matrix) | about 14 min |
| `python experiments.py --suite timing` | Tables 31-32, Fig. 16 (measured simulator time) | about 1 min |
| `python experiments_rev.py --suite imbalance` | Table 28, Fig. 14 (calibrated thresholds, cost-sensitive adaptation) | about 15 min |
| `python experiments_rev.py --suite disjoint` | Table 29 (pairwise-disjoint subsamples) | about 15 min |
| `python experiments_rev.py --suite long` | Table 30, Fig. 15 (36-batch streams) | about 20 min |
| `python experiments.py --suite all --seeds 10` and `python experiments_rev.py --suite all` | everything above | about 2-3 h |

Tables 26 (per-event and sustained recovery) and 27 (class-sensitive metrics) are computed from the
principal results by `aggregate_rev.py`; they need no extra run.

## 5. Aggregate and rebuild the article tables

```bash
python aggregate.py          # results/tables.md, results/tables.json, results/figures/*
python aggregate_rev.py      # results/rev_tables.json (Tables 26-30), results/figures/rev_*.png
cd manuscript
python build_tables.py       # tables/*.tex; writes data/table23_check.txt (consistency check of Table 23)
python check_refs.py         # every table/figure cited, in numerical order (after compiling once)
```

Or run everything end to end: `./reproduce.sh 15` (Linux/macOS) or `.\reproduce.ps1 -Workers 15` (Windows);
add `--skip-experiments` / `-SkipExperiments` to re-aggregate the archived results only.

## 6. Compile the article

The source uses the IEEE Access template. The template files sit next to `main.tex` (`ieeeaccess.cls`,
`IEEEtran.cls`, `Logo.png`, `notaglineLogo.png`, `bullet.png`; `spotcolor.sty` comes with TeX Live and
MiKTeX, and `xetex/spotcolor.sty` is a stand-in for XeTeX/tectonic only); the copies included here
come from a public mirror of the template, so replace them with the current files from the IEEE Access
author resources before final submission.

```bash
pdflatex main.tex && pdflatex main.tex                       # TeX Live / MiKTeX / Overleaf
tectonic -X compile main.tex -Z search-path=xetex            # tectonic (XeTeX; uses xetex/spotcolor.sty)
python make_highlighted.py PREVIOUS.pdf main.pdf main_highlighted.pdf   # highlighted PDF (needs pymupdf)
python build_response.py                                     # response_to_reviewers.md / .docx
```

## 7. Method details fixed by this package

* **Preparation (`da_avqc/data.py`).** Per seed: 20,000 records at random -> majority-class undersampling
  (exact balance of the balanced set) -> unstratified disjoint splits: training pool 1,200, validation 240
  (a\* only), stream source. Signed log1p, StandardScaler, PCA-6 and [0, pi] scaling are fitted on the pool
  only. Stream batches are 120 random flows without per-batch stratification. `make_split(..., disjoint=True)`
  gives pairwise-disjoint subsamples.
* **Drift (`data_drift`, `posterior_drift`).** Data drift from batch 4: x -> pi - x for every angle feature,
  labels unchanged (Eq. (7) of the article; changes P(x) and P(y|x), preserves P(y)). Noise drift:
  p = 0.01 -> 0.12 at batch 8. Posterior-only drift: labels flipped where x_2 is below its 70th pool
  percentile; P(x) unchanged.
* **Update rules after an adaptation.** Probe reference recomputed; delta_n, delta_d, KS reference and a\*
  unchanged; decision threshold 0.5 (or re-calibrated in variant (b)). Also in `config_principal.json`.
* **Recovery (`aggregate_rev.py`).** First passage R, sustained R_sus (two consecutive batches within eps),
  stable R_stab (all remaining batches of the window within eps), each for batches 4-11, the data event
  (4-7) and the noise event (8-11), plus relapse.

## 8. File map

| Path | Content |
|---|---|
| `da_avqc/quantum.py` | 6-qubit statevector simulator (PyTorch), VQC (RY embedding, 3 strongly-entangling layers, 54 parameters), analytic noise model (Eq. (5)), per-sample empirical Fisher trace |
| `da_avqc/data.py` | loaders, subsampling, balancing, splits, preprocessing, `data_drift`, `posterior_drift`, real-data and emerging-family streams |
| `da_avqc/monitors.py` | KS data monitor, probe divergence, ADWIN / DDM / Page-Hinkley |
| `da_avqc/learners.py` | DA-AVQC (warm-start partial retraining, FI-Select and alternatives, threshold re-calibration, cost-sensitive loss), static VQC, SGD baselines, prequential runner, circuit-cost accounting |
| `da_avqc/metrics.py` | per-batch metrics, R, AORC, AP, TPR at fixed FPR, Student-t CIs, paired t / Wilcoxon, Holm |
| `experiments.py`, `experiments_rev.py` | experiment suites (parallel, resumable) |
| `aer_check.py` | Qiskit Aer gate-level check |
| `aggregate.py`, `aggregate_rev.py` | tables and figures from the per-seed results |
| `gui.py` | desktop GUI for single-stream runs |
| `config_principal.json` | configuration, drift construction, update rules |
| `results/raw/` | per-seed JSON results (one file per suite x dataset x seed) |
| `results/tables.md`, `results/rev_tables.json`, `results/figures/` | aggregated results |
| `manuscript/main.tex`, `manuscript/tables/`, `manuscript/figures/` | article source |
| `manuscript/data/original/` | archived cell values of Tables 4-23 (original implementation) |
| `manuscript/data/table23_check.txt` | numerical check of the Table 23 column assignment |
| `manuscript/build_tables.py`, `check_refs.py`, `make_highlighted.py`, `build_response.py` | build tools for the article |
| `data/` | empty in git; filled by `download_data.py` |

## 9. Differences from the original implementation

Random subsamples and initialisations differ, the simulator is an exact PyTorch statevector instead of
PennyLane `default.qubit` (agreement with Qiskit to about 1e-15), and measured times depend on the CPU.
Details the article leaves open are fixed as above (drift maps, signed log1p preprocessing, minibatch sizes
32 / 20, CICIoT2023 native row order, Qiskit depolarising parameter). Identical by construction: the circuit,
the noise model, the thresholds (delta_d = 0.15, delta_n = 0.08 / 0.05), eps = 0.05, the stream design, the
adaptation budget, and the circuit-cost accounting (51,900 / 58,380 / 77,820 evaluations per cycle).

## License

MIT (see `LICENSE`). The datasets are subject to the licences of their providers.
