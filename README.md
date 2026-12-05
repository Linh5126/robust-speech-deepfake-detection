# Robust Speech Deepfake Detection under Real-World Media Transformations

**CS431 — Deep Learning and Applications · University of Information Technology, VNU-HCM**

A controlled empirical study of AASIST-based audio deepfake detection under noise, reverberation, lossy compression and channel transformations. The project compares four training configurations, includes a limited repeat-seed study and provides a local Gradio application for inspecting model decisions before and after audio transformations.

> Research prototype, not a production authenticity detector. The evaluated transformations approximate real-world media processing; audio transmitted through messaging platforms was not independently evaluated.

## Results at a glance

![Mean EER by transformation group](assets/group_eer.png)

Equal Error Rate (EER, %) — lower is better.

| Test set / transformation group | Baseline | Robust V1 | V2-C (λ = 0.20) | V2-N (λ = 0) |
|---|---:|---:|---:|---:|
| ASVspoof 2019 LA Eval (71,237) | **2.379** | 2.639 | 2.509 | 2.542 |
| RADAR 2026 ALL (102,725) | 47.649 | 45.252 | 44.978 | **41.848** |
| Noise / reverberation (9) | 21.02 | 10.26 | 9.26 | **9.06** |
| Codec / channel (10) | **2.93** | 3.05 | 3.17 | 2.97 |
| Combined (5) | 24.03 | 11.62 | 10.07 | **9.43** |

Transformation-group values are unweighted means of condition-level EERs, not pooled EER. The robustness benchmark uses a fixed balanced subset of 4,000 ASVspoof Eval utterances for each of 25 conditions (24 transformations and clean). Full ASVspoof Eval results are distinct from the 4,000-sample clean condition.

### Findings

- Robust augmentation substantially improves resistance to noise and reverberation; codec/channel improvements are not uniform.
- V2-N reduces mean EER on combined conditions from 24.03% to 9.43% compared with the baseline, for the main seed (1234).
- The consistency term is not consistently beneficial. After 10,000 paired stratified bootstrap replicates and Holm correction across 25 conditions, only one contrast meets the 5% significance criterion: white noise at 5 dB + reverberation at RT60 0.3 s (V2-C 15.10%, V2-N 12.85%, adjusted p ≈ 0.0025). The centered bootstrap test is approximate and conditional on the trained checkpoints.
- The repeat run of V2-N (seed 2026) still improves over the baseline on noise/reverberation and combined groups, but is worse than the main seed on most conditions. Two runs of one configuration do not establish training-level statistical significance for the method comparison.
- Cross-domain results remain weak: even V2-N has RADAR ALL EER of 41.85%. Do not interpret demo predictions as proof of authenticity or calibrated probabilities.

## Method

All configurations use the same AASIST architecture (297,866 parameters). A single model forward pass uses a raw, mono 16 kHz waveform of 64,600 samples (approximately 4.04 seconds). Models are trained from scratch in FP32.

| Configuration | Training views | Augmentation | Consistency |
|---|---|---|---|
| Baseline | Single clean view | None | None |
| Robust V1 | Single view | Random transforms, p = 0.80 | None |
| V2-C | Clean + augmented view | Group sampling, p = 0.85; conditional composition p = 0.12 | λ = 0.20 |
| V2-N | Clean + augmented view | Same as V2-C | λ = 0 |

V2 uses noise/reverb/codec/channel/gain group weights 0.25/0.25/0.20/0.20/0.10. Two views share the same cropped input and label. The paired objective averages the two cross-entropy terms and optionally adds temperature-scaled KL divergence from the detached clean prediction to the augmented prediction (temperature 2, three-epoch warm-up).

All primary configurations use 15 epochs, seed 1234, initial LR 1e-4 and a 4,000-utterance Dev selection subset. V2 uses physical batch size 6 and two gradient-accumulation steps; Baseline/V1 use batch size 12. Exact saved configurations are in [`results/training/`](results/training/). Equal epoch counts do not imply equal training compute.

## Repository layout

```text
.
├── research/        # Training, evaluation, model and augmentation source
├── notebooks/       # Self-contained Kaggle notebooks for completed experiments
├── demo/            # Local Gradio app (separate source namespace)
│   ├── checkpoints/ # Place model weights here; excluded from Git
│   ├── configs/     # Checkpoint hashes and Dev thresholds
│   ├── samples/     # Optional labeled demo audio; excluded from Git
│   └── app.py
├── results/         # Measured metrics, history, config, statistics and fingerprints
├── scripts/         # Result summarization and statistical reproduction
├── assets/          # Research figure(s) for the README
└── docs/            # Reproduction guide and publication checklist
```

## 1. Run the demo locally

Python 3.11 is recommended. FFmpeg with MP3/Opus encoders is required for codec transformations. Obtain the checkpoint archive `CS431_AASIST_Checkpoints.zip` from the project owner (or the repository's Release assets if published). Extract it into `demo/` so that `demo/checkpoints/baseline.pt`, `robust_v1.pt`, `robust_v2.pt`, `robust_v2_nocons.pt` and optionally `robust_v2_nocons_seed2026.pt` are present. Only load trusted checkpoint files. The app verifies the hashes in `demo/configs/models.json`.

**Windows PowerShell, from the repository root:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r demo\requirements.txt
winget install --id Gyan.FFmpeg -e
```

Open a new PowerShell after installing FFmpeg, return to the repository root, then run:

```powershell
ffmpeg -version
.\.venv\Scripts\python.exe demo\app.py --check
.\.venv\Scripts\python.exe demo\app.py --device cpu
```

**Linux / macOS:** use a Python 3.11 virtual environment, install PyTorch for your platform from [pytorch.org](https://pytorch.org/), install FFmpeg with your package manager, then `python -m pip install -r demo/requirements.txt` and `python demo/app.py --device cpu`.

Open <http://127.0.0.1:7860>. The UI supports audio input, simulated transformations, waveform and log-Mel plots, per-model scores and CSV export. Four primary models have model-specific full-Dev thresholds. The repeat-seed checkpoint is score-only: it has no calibrated full-Dev decision threshold. Use `--allow-partial` only when deliberately testing a subset of checkpoints. CUDA is optional.

No full dataset is required for the demo. Notebook 17 exports a small random labeled sample pack from ASVspoof Eval, or use permitted local audio. See [the Vietnamese setup guide](docs/HUONG_DAN_VI.md).

## 2. Reproduce experiments

The [Kaggle reproduction guide](docs/REPRODUCE.md) specifies the exact notebook dependencies and full-run settings. The original notebooks embed research code and can be run without GitHub access on Kaggle. The `research/` source is also directly executable using `run.py` and `run_v2.py` from that directory. The advanced 25-condition benchmark is implemented in notebooks 06, 08, 10 and 16; the older CLI `controlled` command is only a preliminary evaluation, not the full benchmark.

Data must be obtained separately:

- [ASVspoof 2019 LA](https://www.asvspoof.org/index2019.html): train 25,380 / Dev 24,844 / Eval 71,237 utterances. Used for training, Dev calibration and within-domain testing. The recorded Kaggle mirror is `llnhins/asvspoof-2019-la`.
- [RADAR 2026](https://zenodo.org/records/22110815): multilingual labeled evaluation, 102,725 trials across six languages; used for cross-domain testing, not gradient updates.

Do not use evaluation data to choose a checkpoint or new hyperparameters. The historical research is exploratory: previous evaluation results informed subsequent experimental design, so its existing test sets are not untouched confirmatory holdouts.

## 3. Reproduce tables and statistical analysis

No GPU is needed for aggregate result summaries:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/summarize_results.py
```

Generated files are written to `outputs/` (ignored by Git). Measured original aggregates remain unchanged under `results/`.

For paired-bootstrap/Holm reproduction, extract the separately supplied `CS431_AASIST_Score_Evidence.zip` into the repository root and run:

```bash
python scripts/reproduce_statistics.py
```

This reuses the fixed 25-condition score files, checks matching IDs/labels and computes 10,000 class-stratified paired resamples per condition with seed 49123. It reports percentile CIs, centered-bootstrap two-sided p-values and Holm-adjusted p-values in `outputs/holm_bootstrap_10000.csv`. Compare with `results/statistics/holm_bootstrap_10000.csv`. The original 300-replicate condition-level CIs remain in the original comparison CSV. Bootstrap does not capture stochastic training uncertainty.

## 4. Tests

Run the research and demo tests **in separate processes** because both packages use a local `src/` namespace:

```bash
cd research
python -m pip install -r requirements.txt
python -m pytest tests -q
cd ../demo
python -m pip install -r requirements.txt pytest
python -m pytest tests -q
```

Tests involving supplied weights require the corresponding checkpoint archive. Transform tests involving codecs skip when FFmpeg is unavailable. This package was verified with 11 research tests and 21 demo tests (with all five weights available); GPU retraining and full dataset inference were not rerun during repository packaging.

## Limitations and ethical use

- V1 → V2-N changes multiple factors simultaneously, so the improvement cannot be attributed to balanced augmentation alone. Only the V2-C vs. V2-N consistency contrast is controlled at the main seed.
- Training is limited to 15 epochs and unequal compute; the baseline does not reproduce the original paper's best reported 0.83% EER. A 2-seed V2-N comparison is exploratory, and the Dev selection subset changes with seed.
- Prior evaluation results informed method development. Independent, untouched final testing and repeated runs for all principal configurations remain future work.
- The synthetic channel benchmark is not evidence of performance after actual Zalo/Messenger transmission. High out-of-domain EER prevents reliability claims in real-world deployment.
- Use only audio and models you have permission to process or redistribute. Do not make consequential decisions based solely on the detector.

## References and attribution

- Jung et al., *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks*, ICASSP 2022. [Paper](https://doi.org/10.1109/ICASSP43922.2022.9747766) · [Official code](https://github.com/clovaai/aasist).
- Todisco et al., *ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection*, Interspeech 2019. [Paper](https://arxiv.org/abs/1904.05441).
- Luong et al., *RADAR Challenge 2026: Robust Audio Deepfake Recognition under Media Transformations*. [Paper](https://arxiv.org/abs/2605.09568) · [Dataset](https://zenodo.org/records/22110815).
- Holm, *A Simple Sequentially Rejective Multiple Test Procedure*, 1979. [Paper](https://doi.org/10.2307/4615733).

AASIST's upstream MIT notice is preserved in [`LICENSE_AASIST.txt`](LICENSE_AASIST.txt). See [`NOTICE.md`](NOTICE.md) for licensing and data redistribution considerations. The detailed Vietnamese submission report is a separate private artifact; see [report information](docs/REPORT.md).
