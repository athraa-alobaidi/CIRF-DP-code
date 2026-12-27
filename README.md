# CIRF-DP: 1D-CNN-based Incremental Random Forest with Dynamic Pruning for Medical Data Stream Classification

Code, configurations and saved outputs for the paper

> A. A. Al-Obaidi and A. Al-Shammari, "A Hybrid Deep Learning Framework Integrating 1D-CNN-based Incremental Random Forest with Dynamic Pruning for Medical Data Stream Classification", *International Journal of Intelligent Engineering and Systems* (under review).

The framework trains a 1D-CNN once on the initial training data, keeps it fixed as a feature extractor (128 deep features from global average pooling) and classifies the stream with an Incremental Random Forest (River ARF, 10 Hoeffding trees, ADWIN drift detection) under the test-then-train protocol. The Dynamic Redundancy Check (DRC, `prune_arf.py`) compares the recent probability outputs of the trees every K = 200 samples and removes the less accurate tree of each pair with a Pearson correlation of at least τ = 0.95, down to a minimum of m trees.

## Environment

All results were produced on an Intel Core i5-6200U laptop (2 cores, 8 GB RAM, no GPU), Windows 10, one Python process with the default thread settings.

```
python 3.11.4
pip install -r requirements.txt
```

## Data

The datasets are public and are not included in this repository. Download them into the repository folder:

| Dataset | Source | Folder / file expected by the scripts |
|---|---|---|
| PTB-XL 1.0.3 (100 Hz) | https://physionet.org/content/ptb-xl/1.0.3/ | `ptbxl_database.csv`, `scp_statements.csv`, `records100/` |
| MIT-BIH Arrhythmia | https://physionet.org/content/mitdb/1.0.0/ (downloaded by `data_prep_mitdb.py`) | `mitdb/` |
| UCI Heart Disease (processed Cleveland, Hungarian, Switzerland, VA Long Beach) | https://archive.ics.uci.edu/dataset/45/heart+disease | `uci/` |
| Stress-Lysis | Kaggle (Stress-Lysis.csv) | `stress/Stress-Lysis.csv` |
| Heart Failure Prediction | Kaggle (heart.csv) | `heartfail/heart.csv` |

```
python data_prep_raw.py              # PTB-XL  -> raw_signals.npy, raw_labels.npy, raw_folds.npy, raw_amb.npy
python data_prep_mitdb.py            # MIT-BIH -> mitdb_*.npy (AAMI mapping, DS1/DS2 inter-patient split)
python data_prep_uci.py              # UCI Heart Disease -> uci_*.npy
python data_prep_tabular.py stress   # Stress-Lysis -> stress_*.npy
python data_prep_tabular.py heartfail
```

Splits (Section 4.1 of the paper): PTB-XL official folds 1–8 / 9 / 10; MIT-BIH DS1 (initialization, random beat-level validation part, seed 42) and DS2 (test stream, records in the listed order, beats in chronological order); clinical datasets: stratified 10-fold assignment (seed 42), test fold k, validation fold k − 1.

## Reproducing the tables

The dataset is selected with the environment variable `DATASET` (`raw` = PTB-XL, `mitdb`, `uci`, `stress`, `heartfail`) and the test fold of the clinical datasets with `TEST_FOLD` (1–10; default 10). All runs use seed 42 unless stated otherwise.

| Paper | Command | Output |
|---|---|---|
| Table 3 (preliminary comparison) | `python run_exp.py <rf\|vfdt\|cnn1d\|lstm\|gru> <raw\|prep>` | `results*/<model>_<stage>[_fK]_exp.txt` |
| Tables 4–6 (CIRF) | `python run_exp.py hybrid <raw\|prep>` | `results*/hybrid_<stage>[_fK]_exp.txt` |
| CNN features for the matched ablation | `python run_exp.py feats <raw\|prep>` | `results*/feats/<stage>[_fK].npz` (not included, 0.4 GB) |
| Table 7 (CIRF vs. CIRF-DP), Fig. 6–7 | `python run_pruning.py <base\|drc\|arf3> <raw\|prep>`; three timing repetitions with `REP=1,2` | `results*/prune/` |
| Table 8 (threshold τ) | `PRUNE_TAU=0.9` or `0.99`, `python run_pruning.py drc <stage>`; `python sensitivity_pruning.py` | `results*/prune/drc_tau*` |
| Table 9 (minimum trees m) | `python select_min_trees.py mitdb <stage>` (training stream only); `PRUNE_MIN=5` or `7`, `python run_pruning.py drc <stage>` | `results_mitdb/prune/drc_min*` |
| Statistical tests | `python stats_pruning.py`; `python patient_level_ablation.py` (patient-level Wilcoxon, cluster bootstrap) | console |
| Tables 10–13, Fig. 8, Sections 4.11–4.15 | `python run_revision_queue.py` (runs all steps below and skips finished runs) | `results_revision/` |

`run_revision_queue.py` calls

* `revision_cnn.py latency` – per-stage latency (preprocessing, CNN, batch of one beat);
* `revision_cnn.py detect` – causal band-pass filter and causal Pan–Tompkins-type beat detector on MIT-BIH, `causal_detector.json`;
* `revision_cnn.py causal | seed1 | seed2 | seed3` – CNN retrained on the causal windows or with other seeds;
* `revision_exps.py all <group>` – stream experiments on the saved features: A pruning rules, B label availability (static, delayed, missing), C/C2/C3 controlled feature change, D patient orders, E stream comparators on MIT-BIH, F forest seeds, G comparators on PTB-XL and the clinical datasets, H runs on the new CNN features. `python revision_exps.py list` shows all runs.

The tables are summarized by `python analyze_revision.py mit | tab | misc` and `python shift_segments.py`; Figure 8 is produced by `python make_figure8.py`.

## Saved outputs

The saved outputs are distributed as seven archives; extract them in the repository folder (they recreate the `results*/` folders):

```
results_ablation.zip                    # results, results_mitdb, results_uci, results_stress, results_heartfail
results_revision_mitdb_part1.zip ... _part5.zip   # results_revision: MIT-BIH runs, parts 1-5
results_revision_other.zip              # results_revision: PTB-XL and clinical runs, logs and analysis
```

* `results*/<model>_<stage>[_fK]_exp.txt` – metrics, times and validation accuracy of every baseline and CIRF run.
* `results*/prune/*.npz|txt` – predictions, probabilities, memory and tree-count traces of the pruning experiments.
* `results_revision/<run>.json|npz` – metrics, predictions, labels, stream order, per-sample time, tree counts, memory trace, drift events and pruning events of every additional run; `queue.log` is the complete log.
* `results_revision/analysis/` – analysis outputs and the patient identifier of every MIT-BIH test beat (`rid.npy`).

Not included: the datasets, the extracted CNN features (`results*/feats`), the causal beat windows (`results_revision/causal_windows.npz`, 0.3 GB) and the cached trained forests; they are regenerated by the commands above.

## Repository

https://github.com/athraa-alobaidi/CIRF-DP-code

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licenses at the sources listed above.
