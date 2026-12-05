# Experiment reproduction

The published results are from the supplied `report.zip`. The notebooks retain their original numbering so that outputs, configurations and research claims can be traced back to the actual runs. Missing numbers are intentional: superseded, unexecuted and local-demo-only notebooks are omitted.

## Kaggle run order

Use a supported GPU (the historical experiments used Kaggle T4); ensure FFmpeg is available for codec training/evaluation. Import each notebook and add its required Inputs. Set paths from the mounted Kaggle input panel, not from the author's machine. The notebooks embed their source code; the separate `research/` directory is for inspection and CLI use.

| Notebook | Inputs | Full reproduction configuration | Output |
|---|---|---|---|
| 01 Baseline | ASVspoof 2019 LA | `PROFILE='full'`, seed 1234, total epochs 15 | `experiments/baseline/` |
| 02 Robust V1 | ASVspoof 2019 LA | Same as 01; augmentation enabled | `experiments/robust/` |
| 03 ASVspoof | ASVspoof + outputs 01, 02 | Full Dev + Eval; `RUN_CONTROLLED=False` skips superseded 2,000-sample pilot | Dev thresholds, full ASV results, copies of best weights |
| 04 RADAR | RADAR + output 03 | `RADAR_SCOPE='ALL'`, `CROPS=3`; VI reported separately | RADAR metrics, language breakdown |
| 06 Advanced robustness | ASVspoof + output 03 | `RUN_PROFILE='full'`; `CONDITION_GROUP='all'` or run three groups separately, seed 1234, 2000 samples per class | 25-condition benchmark for Baseline/V1 |
| 07 V2-C | ASVspoof | `PROFILE='full'`, λ=0.20, seed 1234, 15 epochs | `experiments/robust_v2/` |
| 08 V2-C evaluation | ASVspoof + outputs 03, 07; RADAR if enabled | `RUN_PROFILE='full'`, `CONDITION_GROUP='all'`, `RUN_ASV_FULL_EVAL=True`; `RUN_RADAR=True`, scope ALL for cross-domain | 3-model results, scores, checkpoint hashes |
| 09 V2-N | ASVspoof | λ=0, seed 1234, 15 epochs; all other V2 settings unchanged | `experiments/robust_v2_nocons/` |
| 10 V2-N ablation | ASVspoof + output 09 + output 08 full/all; RADAR if enabled | `CONDITION_GROUP='all'`, `BOOTSTRAP_REPS=300`, `RUN_ASV_FULL_EVAL=True`, `RUN_RADAR=True` for cross-domain | 4-model scores, comparisons and CIs |
| 15 repeat seed | ASVspoof | V2-N, seed 2026, 15 epochs | `experiments/robust_v2_nocons_seed2026/` |
| 16 repeat evaluation | ASVspoof + outputs 10, 15 | `CONDITION_GROUP='all'`, evaluation seed 1234 | Same 25 conditions, paired repeat results |
| 17 samples | ASVspoof only | CPU; 6 real and 6 fake samples by default | `demo_samples.zip` (optional for local UI) |

Full training uses multiple notebook versions. First run: `RUN_MODE='new'`. To continue, add the **completed previous output of the same experiment**, set `RUN_MODE='resume'` and keep target epochs, seed and hyperparameters fixed. `RUN_EPOCHS` controls the number of additional epochs. Save each run and verify the final `last.pt` epoch is 15; `best.pt` may be selected earlier. Do not resume V2-N from V2-C. Historical best checkpoints are sufficient for inference but not a substitute for `last.pt` when resuming training.

For 03/04, set the explicit source folder if more than one output is mounted; for 06/08/10, use the corresponding source variables in the configuration cells. For 16, `HIST_ROOT` can point at the Notebook 10 output folder containing the historical evaluation or its ancestor; `REPEAT_CHECKPOINT` can be the exact Notebook 15 `best.pt`. The packaging revision fixes the historical directory discovery in 16 and the legacy Kaggle nested-input search in 01/03/04. It does not change the loss, model topology, evaluation seed or training settings.

The RADAR 2026 source is the labeled Eval dataset; this package does not redistribute audio. Consult the dataset and challenge terms for access. The published RADAR metrics use three crops, while ASVspoof uses one crop. The repeat checkpoint was not evaluated on full ASVspoof or RADAR in Notebook 16; do not invent those metrics.

## Saved results and statistical protocol

- `results/training/`: the actual saved config and history from each completed training run.
- `results/evaluation/`: full Dev/Eval and RADAR metrics by model, plus language breakdown.
- `results/robustness/`: Note 10 final condition-level aggregates and provenance (mount paths normalized if present).
- `results/repeat_seed/`: Note 16 comparison; use evaluation seed 1234 for both trained checkpoints to keep corruptions fixed.
- `results/statistics/`: report's corrected Holm analysis from 10,000 resamples.
- `results/checkpoint_manifest.json`: SHA-256 fingerprints for supplied best checkpoints.

The original per-utterance score archive is separate because redistribution terms need review. After extracting it into `evidence/`, `scripts/reproduce_statistics.py` performs deterministic class-stratified paired resampling conditional on the observed scores. `scripts/summarize_results.py` does not need this archive. Group means exclude clean. The original score polarity is larger = spoof. Bootstrap confidence intervals are exploratory, not proof of training-seed stability.

The new notebooks retain the original source snapshots. No new empirical performance claim is made for modifications to packaging and path resolution. Record the environment and actual GPU versions if rerunning these experiments.
