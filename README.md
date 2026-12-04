# Self-Supervised Anomaly Detection for Industrial Rotating Machinery

Course project. Research question: does contrastive self-supervised learning (SimCLR) on raw
vibration signals detect anomalies under changed operating conditions (out-of-distribution)
better than autoencoders, without fault labels?

All models are trained on healthy data only. A window is anomalous if its score is above the
99th percentile of the scores of healthy validation windows.

## Methods

| Method | Input | Anomaly score |
|---|---|---|
| SimCLR + ResNet1D-18 (NT-Xent, tau 0.2) | raw window, 2048 samples | mean cosine distance to the 5 nearest training embeddings |
| Conv1D autoencoder | raw window | reconstruction error |
| Dense autoencoder | log FFT magnitude | reconstruction error |
| LSTM autoencoder | log-mel spectrogram | reconstruction error |
| Feature baselines | RMS, kurtosis; Isolation Forest on RMS, peak, crest factor, kurtosis, skewness | feature value / IF score |

Normalisation: `global` (mean/std of the training set) or `window` (each window to zero mean, unit std).

## Data

| Dataset | Used for | Preparation |
|---|---|---|
| CWRU bearing (12 kHz drive end + normal) | 7 scenarios: S1-S3 (same load), LOLO0-3 (leave one load out) | normal files resampled 48 -> 12 kHz, 5 kHz low-pass, time split 60/20/20 |
| DCASE 2022 Task 2, bearing and gearbox, section 00 | domain shift (source vs. target), clip-level AUC/pAUC | resampled 16 -> 12 kHz |
| IMS bearing run-to-failure, test 2, bearing 1 | early fault onset over 163 h | native rate, first 200 files train, next 50 val |

## Setup

Python 3.11.

```
conda create -n ssl-iiot python=3.11
conda activate ssl-iiot
pip install -r requirements.txt
```

On Colab use the preinstalled GPU PyTorch and install only what is missing
(`pip install librosa paho-mqtt onnx onnxruntime onnxscript`).
The real-time demo needs an MQTT broker (Mosquitto) on `localhost:1883`.

## Reproduce

Run every command from the repository root. Processed data goes to `data/processed/`.

**1. Data**
```
python src/data/download_cwru.py
python src/data/cwru.py

# DCASE: download dev_bearing.zip from https://zenodo.org/record/6355122 and unzip into data/raw/dcase
python src/data/dcase.py --root data/raw/dcase
# gearbox: download dev_gearbox.zip from the same page and unzip into data/raw/dcase
python src/data/dcase.py --machine gearbox --root data/raw/dcase

# IMS (about 1 GB download; needs 7-Zip/unrar, or the tar built into Windows 10/11)
python src/data/download_ims.py
python notebooks/explore_ims.py
python src/data/ims.py
```

**2. CWRU (3 seeds)**
```
python src/train_simclr.py --seed 0 --out results_fixed/simclr_global
python src/train_ae.py --model conv --norm window --seed 0 --out results_fixed/conv_ae_window
# repeat with --seed 1 and --seed 2, then
python src/collect_results.py --root results_fixed
python src/export_scores.py --dir results_fixed/simclr_global --model simclr --norm global
python src/export_scores.py --dir results_fixed/conv_ae_window --model conv --norm window
python src/plot_roc.py --runs "SimCLR=results_fixed/simclr_global" "Conv1D AE (window)=results_fixed/conv_ae_window"
python src/baseline_features.py
```
Other autoencoders: `--model dense|lstm --norm global|window`.

**3. DCASE**
```
python src/train_simclr.py --dataset dcase --scenarios B0S B0T --out results_fixed/dcase_simclr_global
python src/clip_eval.py --dir results_fixed/dcase_simclr_global --model simclr --norm global
# gearbox
python src/train_simclr.py --dataset dcase --scenarios G0S --out results_fixed/gear_simclr_global
python src/clip_eval.py --dir results_fixed/gear_simclr_global --model simclr --norm global
```

**4. IMS**
```
python src/train_ae.py --dataset ims --scenarios T2 --model conv --norm global --seed 0 --out results_ims/conv_ae_global
python src/train_simclr.py --dataset ims --scenarios T2 --seed 0 --out results_ims/simclr_global
python src/train_simclr.py --dataset ims --scenarios T2 --augs shift noise mask stretch --seed 0 --out results_ims/simclr_noscale
# seeds 0, 1, 2 for each, then
python src/ims_timeline.py --run "Conv AE" conv results_ims/conv_ae_global --run "SimCLR" simclr results_ims/simclr_global --run "SimCLR no scale" simclr results_ims/simclr_noscale --out results_ims
```
The AUC/FAR printed by the training scripts for IMS use placeholder labels (last 10% of files)
and are not results; `ims_timeline.py` gives the real evaluation.

**5. Real-time demo (MQTT + ONNX)**
```
python src/export_onnx.py --pt results_fixed/simclr_global/S3_seed1.pt --scenario S3
python src/edge_detector.py          # terminal 1
python src/replay_publisher.py       # terminal 2
python src/plot_realtime.py
```

GPU training is not bit-for-bit reproducible: runs with the same seed can differ, so results
are reported as mean +/- std over 3 seeds.

## Results

Saved in `results/`:

| Folder | Content |
|---|---|
| `cwru/` | SimCLR vs. Conv1D AE (window), 3 seeds: `summary_all_seeds.csv`, scores, training logs |
| `cwru_single_seed/` | all 8 model/normalisation variants, seed 0 (used to choose the autoencoder) |
| `dcase/` | window- and clip-level results per model: bearing (`dcase_*`) and gearbox (`gear_*`) |
| `ims/` | alarm times and early-life false alarms (`ims_timeline_summary.csv`), 3 alarm rules |
| `figures/` | ROC curves, score histograms, IMS overview |
| `baseline_features.csv` | RMS, kurtosis, Isolation Forest on CWRU |

Main findings:
- **CWRU, leave one load out (FAR, mean of 4 scenarios, 3 seeds):** SimCLR 0.22 +/- 0.11,
  Conv1D AE (window) 0.25. The autoencoder fails completely on LOLO3 (FAR 1.0) with every seed.
  SimCLR never fails completely, but its results vary strongly between seeds.
- **DCASE (target domain):** all models are close to chance (clip AUC 0.49-0.62 bearing, 0.40-0.57 gearbox).
- **IMS test 2:** wear starts at about 89 h. Stable alarm before the end of the test:
  RMS and Conv AE 74.5 h, SimCLR 70.9 +/- 2.6 h, SimCLR without scale augmentation 27 h.
  No method raised a false alarm in early life. The ranking was the same under stricter and
  more lenient alarm rules.

## Repository layout

```
src/data/      download and preprocessing (CWRU, DCASE, IMS)
src/models/    ResNet1D, SimCLR, Conv/Dense/LSTM autoencoders
src/           training, evaluation, figures, ONNX export, MQTT demo
notebooks/     data checks and exploration scripts
results/       final tables and figures
```
