# Photon-Science-Project-2

Inverse spectrometer: a network maps a detector image to the source position X, Y, Z.
It is trained on simulation (RAYX, ~103k images) and evaluated on the experiment (~1.6k images).

Tasks: (1) train Image → XYZ and evaluate on simulation, (2) evaluate on the experiment,
(3) improve with data augmentation, (4) improve with domain adaptation.

All commands are run **from the repo root** (paths like `data/` and `runs/` are relative to it).

## Setup

```
pip install -r requirements.txt          # preprocessing + training (server and local)
pip install -r requirements-local.txt    # + marimo tuning app (local)
```

Caches can be built on the server (`preprocess.py` needs only `requirements.txt`), so the
3.4 GB cache files do not have to be copied; only the tuning app is local.

## Data

Copy the raw files from the server into `data/original_103k_norm16bin/`:

```
mkdir -p data/original_103k_norm16bin
cp /vol/tmp/feueforp/project2_simulation_103k_norm16bin.h5 data/original_103k_norm16bin/sim.h5
cp /vol/tmp/feueforp/project2_experiment_norm16bin.h5     data/original_103k_norm16bin/exp.h5
```

Each file holds `X` (images, 128×128) and `Y` (labels X, Y, Z). `data/` is not in git,
except `data/splits.json` (see below).

## 1. Preprocessing

`src/preprocess.py` applies the same deterministic steps to simulation and experiment
(background template, offset, sqrt, blur, scaling, dark cut, …; see its docstring) and
writes a cache folder named after all settings:

```
python src/preprocess.py --bg-quantile 1 --offset-pct 15 --sqrt --sim-blur 0.75 --blur 0 \
    --downsample 1 --scale 98 --min-range 0.05 --dark-cut 0.2
```

→ `data/cache/bg1_crop-off_off15_sqrt1_sb0.75_blur0_ds1_sc98_mr0.05_dc0.2_fx-off/`
with `sim.h5`, `exp.h5`, `stats.md` / `stats.json` and `figures/`. 
An existing cache with the same settings is reused (`--force` recomputes);
`--no-write --preview` only shows examples and the domain-gap check.

To tune the settings interactively (live images, domain-gap and XYZ metrics, write cache;
needs `requirements-local.txt`):

```
marimo edit src/data_tuning.py
```

## 2. Training

```
python src/train.py --cache data/cache/<settings>                          # conv_mixer, 30 epochs
python src/train.py --cache data/cache/<settings> --epochs 50 --name long
python src/train.py --cache data/cache/<settings> --limit 2000 --epochs 1  # quick test
python src/train.py --cache data/cache/<settings> --final                  # + exp_test, only at the end
```

- `--model <name>` loads `src/models/<name>.py` and calls its `build()`; sizes are in its `CONFIG`.
  New models go into `src/models/` and need `build()`, `CONFIG` and `features(x)` (activations
  before the last layer, for t-SNE / domain adaptation). The fc models have a fixed input size
  (`in_size` in their `CONFIG`, default 128): change it when training on a downsampled cache.

  | model | input | params (128×128) |
  |---|---|---|
  | `conv_mixer` (default) | image, ConvMixer (patch embedding + depthwise/pointwise conv blocks) | 0.7M |
  | `fc` | all pixels, fully connected 2048-1024-256 (best model of Project 1) | 36M |
  | `fc_profiles` | mean per row and per column (H + W values), same fully connected layers | 2.9M |
  | `cnn_coord` | image + x/y coordinate maps (CoordConv), 4 conv blocks, flattened 8×8 grid + MLP; keeps position information | 1.1M |
  | `cnn_groupnorm` | small CNN with GroupNorm, pooled to 2×2 + MLP (the former DANN network) | 0.2M |

- `--dann [--lambda-max 0.3]` (Task 4): domain-adversarial training around any of these models
  (`src/adversarial.py`): feature extractor = `features()`, regressor = `head`, plus a domain
  discriminator behind a gradient reversal layer, trained on `exp_adapt` images (labels unused).
  Runs are named `<model>_dann`; `log.csv` gets `domain_loss`, `disc_acc` and `lambda` per epoch
  (domain_loss ≈ 0.69 / disc_acc ≈ 0.5 = domains not separable). `--lambda-max 0` = control run.
  The discriminator (LayerNorm → Linear → LeakyReLU → Linear) has its own Adam optimizer; its
  learning rate is `--disc-lr-ratio` (default 0.5) × the base model's current learning rate, so it
  follows the OneCycle schedule (logged as `disc_lr`) and cannot win again at the end when the
  feature extractor is frozen; gradients are clipped. `disc_acc` should stay clearly above 0.5 while
  lambda is small and only drop slowly as lambda rises; a sudden drop to 0.5 means it collapsed.
- `--align swd` (with `--dann`): sliced Wasserstein alignment instead of the discriminator. No
  discriminator, no gradient reversal: loss = MSE + lambda × SWD between the sim and exp features of each
  mixed batch (128 random 1D projections, sorted and compared; features standardized with the joint batch
  mean/std, so shrinking them does not help). Same lambda ramp and `--headstart`; run name `<model>_swd`;
  `domain_loss` in `log.csv` = SWD (should go down), `disc_acc` empty. The SWD scale differs from the
  DANN domain loss, so `--lambda-max` needs its own tuning (start with 1).
- `--headstart N` (default 0, needs `--dann`): head start for the feature extractor. The first N epochs are
  plain regression on the simulation (no exp batches, no discriminator, no gradient reversal), then the
  `--epochs` DANN epochs follow (ADDA-style: the discriminator starts on trained features). One OneCycle
  runs over all N + `--epochs` epochs; the lambda ramp starts with the DANN epochs; the best checkpoint is
  chosen from the DANN epochs only. The head-start rows in `log.csv` have empty domain columns and
  lambda 0; `loss.png` marks the switch with a grey dashed line.
- `--targets Z` (or `XY`, ...): loss and all metrics only on these labels (the model keeps 3 outputs,
  the others get no gradient and are not reported). Run name gets `_Z`. The `MSE` of such a run is
  the mean over its targets only, so compare runs by `R2_Z` / `MSE_Z`.
- `--xy-input true|zero` (late fusion): the labels X, Y (standardized) are appended to `features()`,
  followed by a new head (Linear 64 → ReLU → Linear). `true` = oracle (true X, Y also at evaluation),
  `zero` = zeros instead (control with the same network). Run name gets `_xytrue` / `_xyzero`.
  Not combinable with `--dann`. `temp/train_z.sh` runs both for Z on flip.
- Loss: MSE on standardized targets (sim_train mean/std); all metrics are in label units.
- The best checkpoint is chosen on `sim_val` only. The experiment is evaluated after every epoch
  (`exp_adapt`) for monitoring, and once more with AdaBN (BatchNorm statistics re-estimated on
  the unlabeled `exp_adapt` images).

Each run writes `runs/<date-time>_<model>[_<name>]/` (not in git):

| file | content |
|---|---|
| `config.json` | all arguments and settings, cache, split hash, model CONFIG, target normalization |
| `model.txt` | the model layer by layer |
| `log.csv` | one row per epoch: train / val / exp metrics (incl. MSE per axis), learning rate |
| `loss.png` | MSE over epochs (mean, X, Y, Z) for train / sim_val / exp_adapt, updated every epoch |
| `best.pt` | best checkpoint (lowest sim_val MSE) |
| `metrics.json` | final R² / MAE / MSE per split (incl. AdaBN), each with a mean-prediction baseline |
| `predictions_<split>.csv`, `pred_<split>.png` | true vs. predicted X/Y/Z |

## Splits

`data/splits.json` is created on first use by `src/dataset.py` and **committed**, so everyone
trains and evaluates on exactly the same images (check: `python src/dataset.py data/cache/<settings>`).

| split | data | how | use |
|---|---|---|---|
| `sim_train` / `sim_val` | simulation | random, 90 / 10 % | training / model selection |
| `exp_adapt` | experiment | whole 0.1 × 0.1 tiles of the X-Y plane, ~30 % | monitoring, AdaBN, domain adaptation (labels not used for training) |
| `exp_test` | experiment | the other tiles | final evaluation only (`--final`) |

Tiles keep neighbouring scan positions (near-identical images) on one side. Results with a different
`splits.json` are not comparable; each run records the file's hash in `config.json`.

## Layout

```
src/
  preprocess.py      preprocessing steps + cache writer (CLI)
  preprocess_log.py  statistics, figures and index.csv for each cache
  data_tuning.py     marimo app for tuning the preprocessing
  dataset.py         loads a cache + the fixed splits
  train.py           arguments, training loop and evaluation
  train_log.py       everything train.py writes: run folder, log.csv, loss.png, metrics, plots
  models/            one file per model, each with build(), CONFIG and features()
  visualizer.py      export sample images
data/                raw data, caches, splits.json
runs/                training runs
samples/             exported sample images
```
