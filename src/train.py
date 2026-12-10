"""Train a model on the simulation (Task 1) and evaluate it on the experiment (Task 2).

    python src/train.py --cache data/cache/<settings>                    # conv_mixer
    python src/train.py --cache data/cache/<settings> --model conv_mixer --epochs 50 --name long
    python src/train.py --cache data/cache/<settings> --limit 2000 --epochs 1    # quick test
    python src/train.py --cache data/cache/<settings> --final                    # + exp_test, once at the end

--model <name> imports src/models/<name>.py and calls its build().
--dann wraps the model for domain-adversarial training (Task 4, see adversarial.py):
    python src/train.py --cache data/cache/<settings> --model cnn_coord --dann --lambda-max 0.3
    python src/train.py ... --dann --headstart 10    # 10 epochs plain regression first, then DANN
    python src/train.py ... --dann --align swd --lambda-max 1   # sliced Wasserstein instead of a discriminator
--targets Z trains (loss) and evaluates only the given labels, e.g. Z alone; the model still has 3
outputs, the others get no gradient and are not reported.
--xy-input true|zero gives the model the labels X, Y as extra input (late fusion, see XYInput):
    python src/train.py --cache data/cache/<settings> --model cnn_coord --targets Z --xy-input true
  true = the true X, Y (oracle, also at evaluation: "how good is Z if X, Y were known"),
  zero = zeros in the same place (control with the identical network).
The best checkpoint is chosen on sim_val only. exp_test is evaluated only with --final.
Targets are standardized with the sim_train mean/std (each of X, Y, Z gets the same weight in the
loss); predictions are converted back, so all metrics and CSVs are in the original label units.

This file: arguments, data, model, training loop, evaluation.
Everything that is written / plotted / printed (run folder contents) is in train_log.py.
"""
import argparse
import contextlib
from functools import partial
import copy
import importlib
import inspect
import time
from pathlib import Path

import torch
import torch.nn as nn

import adversarial
import train_log as log
from dataset import load, split_info

BATCH_SIZE = 256
EVAL_BATCH_SIZE = 1024
WEIGHT_DECAY = 1e-4
RUNS_DIR = Path("runs")
TRAIN_EVAL_SIZE = 10_000   # fixed sample of sim_train evaluated after every epoch (like sim_val)
GPU_DATA_SHARE = 0.5  # move all data to the GPU if it needs less than this share of the free GPU memory
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# bfloat16 mixed precision only on GPUs with native bf16 (Ampere and newer: A100, H100, RTX 30xx+),
# otherwise float32. including_emulation=False: older GPUs (e.g. Turing, Quadro T2000) would only
# emulate bf16, which is slower than float32.
AUTOCAST = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) \
    if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False) \
    else contextlib.nullcontext


# --------------------------------------------------------------------------- arguments
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="data/cache/<settings> with sim.h5 + exp.h5")
    ap.add_argument("--model", default="conv_mixer", help="file name in src/models/ (without .py)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    ap.add_argument("--name", default="", help="optional label for the run folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final", action="store_true", help="also evaluate exp_test (do this once, at the end)")
    ap.add_argument("--limit", type=int, default=0, help="use only N sim images for training and validation")
    ap.add_argument("--dann", action="store_true", help="domain-adversarial training around the model")
    ap.add_argument("--lambda-max", type=float, default=0.1, help="with --dann: peak GRL coefficient (0 = control)")
    ap.add_argument("--disc-lr-ratio", type=float, default=adversarial.DISC_LR_RATIO,
                    help="with --dann: discriminator learning rate = ratio * base learning rate (every step)")
    ap.add_argument("--align", choices=["disc", "swd"], default="disc",
                    help="with --dann: disc = discriminator + gradient reversal (DANN), "
                         "swd = sliced Wasserstein distance between sim and exp features")
    ap.add_argument("--headstart", type=int, default=0,
                    help="with --dann: epochs of plain regression (no discriminator) before the DANN "
                         "epochs; on top of --epochs")
    ap.add_argument("--targets", default="XYZ", help="labels used in the loss and the metrics, e.g. Z or XY")
    ap.add_argument("--xy-input", choices=["none", "zero", "true"], default="none",
                    help="X, Y as extra input before the head: true labels (oracle) or zeros (control)")
    a = ap.parse_args()
    a.targets = a.targets.upper()
    if not a.targets or any(c not in log.LABELS for c in a.targets) or len(set(a.targets)) != len(a.targets):
        ap.error(f"--targets must be distinct letters of {log.LABELS}, not {a.targets!r}")
    a.targets = "".join(c for c in log.LABELS if c in a.targets)   # always in X, Y, Z order
    if a.headstart < 0 or (a.headstart and not a.dann):
        ap.error("--headstart needs --dann and must be >= 0")
    if a.align != "disc" and not a.dann:
        ap.error("--align needs --dann")
    if a.dann and a.xy_input != "none":
        ap.error("--xy-input cannot be combined with --dann")
    return a


# --------------------------------------------------------------------------- data
def place_data(tensors):
    """All data to the GPU if it fits comfortably (< GPU_DATA_SHARE of free GPU memory),
    otherwise it stays in RAM and each batch is copied over. Returns (tensors, info)."""
    need = sum(t.numel() * t.element_size() for t in tensors)
    info = {"data_on": "cpu", "data_gb": round(need / 1e9, 2)}
    if DEVICE.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        info.update(gpu_free_gb=round(free / 1e9, 1), gpu_total_gb=round(total / 1e9, 1))
        if need < GPU_DATA_SHARE * free:
            tensors, info["data_on"] = [t.to(DEVICE) for t in tensors], "gpu"
    return tensors, info


XY_INPUT = False   # set in main(): with --xy-input, batches() appends the labels X, Y as 2 channels
COLS = [0, 1, 2]   # set in main(): label columns of --targets (metrics, CSVs, plots)


def batches(X, Y, idx, batch_size, shuffle=False):
    """Batches of (x, y) on DEVICE; images go from float16 to float32 (B, 1, H, W) here.
    With XY_INPUT: x is (B, 3, H, W), channels 1 and 2 are constant = label X and Y (read by XYInput)."""
    if shuffle:
        idx = idx[torch.randperm(len(idx))]
    for i in range(0, len(idx), batch_size):
        j = idx[i:i + batch_size].to(X.device)
        x, y = X[j].to(DEVICE).float().unsqueeze(1), Y[j].to(DEVICE)
        if XY_INPUT:
            x = torch.cat([x, y[:, :2, None, None].expand(-1, -1, *x.shape[2:])], dim=1)
        yield x, y


def labels(Y, idx):
    """Labels (--targets columns) of the images idx as a numpy array."""
    return Y[idx.to(Y.device)].cpu().numpy()[:, COLS]


class XYInput(nn.Module):
    """Late fusion: base.features(image) + the 2 values X, Y (standardized) -> new head -> 3 outputs.
    mode "true": the label X, Y from input channels 1-2; mode "zero": zeros instead (same network,
    no information). The base model's own head is not used."""

    def __init__(self, base, feat_dim, mean, std, mode, hidden=64):
        super().__init__()
        self.base, self.mode = base, mode
        self.register_buffer("mean", mean[:2].clone())
        self.register_buffer("std", std[:2].clone())
        self.head = nn.Sequential(nn.Linear(feat_dim + 2, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def features(self, x):
        xy = (x[:, 1:3, 0, 0].float() - self.mean) / self.std
        if self.mode == "zero":
            xy = torch.zeros_like(xy)
        f = self.base.features(x[:, :1])
        return torch.cat([f, xy.to(f.dtype)], dim=1)

    def forward(self, x):
        return self.head(self.features(x))


# --------------------------------------------------------------------------- training / evaluation
def train_epoch(model, opt, sched, loss_fn, X, Y, idx, norm):
    """One pass over idx; returns the mean loss (standardized units)."""
    model.train()
    total = 0.0
    for x, y in batches(X, Y, idx, BATCH_SIZE, shuffle=True):
        with AUTOCAST():
            loss = loss_fn(model(x).float(), (y - norm[0]) / norm[1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item() * len(x)
    return total / len(idx)


@torch.no_grad()
def predict(model, X, Y, idx, norm):
    """Predictions in original label units. norm = (mean, std) of the sim_train labels on DEVICE."""
    model.eval()
    mu, sd = norm
    preds = []
    for x, _ in batches(X, Y, idx, EVAL_BATCH_SIZE):
        with AUTOCAST():
            preds.append((model(x).float() * sd + mu).cpu())
    return torch.cat(preds).numpy()[:, COLS]


@torch.no_grad()
def adabn(model, X, Y, idx):
    """Copy of the model with BatchNorm statistics re-estimated on the given images (no labels used).
    None if the model has no BatchNorm."""
    m = copy.deepcopy(model)
    bns = [b for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]   # 1d and 2d
    if not bns:
        return None
    m.eval()
    for b in bns:
        b.reset_running_stats()
        b.momentum = None      # plain average over all batches
        b.train()
    for x, _ in batches(X, Y, idx, BATCH_SIZE):
        m(x)
    return m.eval()


# --------------------------------------------------------------------------- main
def main():
    global XY_INPUT, COLS
    a = parse_args()
    torch.manual_seed(a.seed)
    XY_INPUT = a.xy_input != "none"
    COLS = [log.LABELS.index(c) for c in a.targets]
    log.TARGETS = a.targets

    # ---- data
    t0 = time.time()
    Xs, Ys, Xe, Ye, s = load(a.cache)
    (Xs, Ys, Xe, Ye), placement = place_data([Xs, Ys, Xe, Ye])
    train, val, adapt = s["sim_train"], s["sim_val"], s["exp_adapt"]
    if a.limit:
        train, val = train[:a.limit], val[:a.limit]
    print(f"data: sim {tuple(Xs.shape)}, exp {tuple(Xe.shape)} | train {len(train)}, val {len(val)}, "
          f"exp_adapt {len(adapt)}, exp_test {len(s['exp_test'])} | {time.time() - t0:.0f}s")
    print(f"data on {placement['data_on']} ({placement['data_gb']} GB"
          + (f", GPU {placement['gpu_free_gb']} of {placement['gpu_total_gb']} GB free)" if "gpu_free_gb" in placement else ")"))

    # ---- model, optimiser, target standardization
    module = importlib.import_module(f"models.{a.model}")
    # models whose build() takes in_shape get the image size of the cache (e.g. 118 x 128 after a crop)
    if "in_shape" in inspect.signature(module.build).parameters:
        model = module.build(in_shape=tuple(Xs.shape[1:])).to(DEVICE)
    else:
        model = module.build().to(DEVICE)
    y_train = Ys[train.to(Ys.device)].to(DEVICE)
    norm = (y_train.mean(0), y_train.std(0))          # sim_train only
    if XY_INPUT:   # wrap: features of the image + X, Y -> new head
        feat_dim = adversarial.feature_dim(model, (1, *Xs.shape[1:]), DEVICE)
        model = XYInput(model, feat_dim, norm[0], norm[1], a.xy_input).to(DEVICE)
    dann = None
    if a.dann:   # wrap: feature extractor = model.features, regressor = model.head, + discriminator
        feat_dim = adversarial.feature_dim(model, (1, *Xs.shape[1:]), DEVICE)
        model = adversarial.DANN(model, feat_dim, discriminator=a.align == "disc").to(DEVICE)
        dann = {"align": a.align, "lambda_max": a.lambda_max, "feature_dim": feat_dim,
                "clip_norm": adversarial.CLIP_NORM, "headstart_epochs": a.headstart}
        if a.align == "disc":
            dann.update({"disc_lr_ratio": a.disc_lr_ratio, "discriminator_hidden": adversarial.DISC_HIDDEN,
                "discriminator_params": sum(p.numel() for p in model.discriminator.parameters()),
                "discriminator": "LayerNorm -> Linear -> LeakyReLU(0.2) -> Linear",
                "discriminator_optimizer": f"Adam, lr = {a.disc_lr_ratio} x base lr (follows OneCycle), "
                                           "no weight decay"})
        else:
            dann.update({"swd_projections": adversarial.SWD_PROJ,
                         "swd": "squared sliced W2 on features standardized with the joint batch mean/std"})
    # base model: AdamW + OneCycle (as without DANN); the discriminator gets its own optimizer below
    opt = torch.optim.AdamW((model.base if a.dann else model).parameters(), lr=a.lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    n_epochs = a.headstart + a.epochs     # one OneCycle over head start + DANN epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=n_epochs * steps_per_epoch)
    mse = nn.MSELoss()

    def loss_fn(pred, target):   # only the --targets columns (all three by default)
        return mse(pred[:, COLS], target[:, COLS])
    n_params = sum(p.numel() for p in model.parameters())

    if a.dann and a.align == "swd":
        epoch_fn = partial(
            adversarial.train_epoch_swd,
            batches=batches, batch_size=BATCH_SIZE, autocast=AUTOCAST, lambda_max=a.lambda_max,
            start_step=a.headstart * steps_per_epoch,
            exp_batches=lambda: batches(Xe, Ye, adapt, BATCH_SIZE, shuffle=True),
        )
    elif a.dann:
        opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=a.disc_lr_ratio * a.lr)
        epoch_fn = partial(
            adversarial.train_epoch,
            opt_d=opt_d,
            batches=batches, batch_size=BATCH_SIZE, autocast=AUTOCAST, lambda_max=a.lambda_max,
            disc_lr_ratio=a.disc_lr_ratio, start_step=a.headstart * steps_per_epoch,
            exp_batches=lambda: batches(Xe, Ye, adapt, BATCH_SIZE, shuffle=True),
        )
    else:
        epoch_fn = train_epoch

    run_name = (a.model + ((f"_{'dann' if a.align == 'disc' else a.align}") if a.dann else "") + (f"_xy{a.xy_input}" if XY_INPUT else "")
                + (f"_{a.targets}" if a.targets != log.LABELS else ""))
    run = log.new_run(RUNS_DIR, run_name, a.name)
    log.write_config(run, {
        "args": vars(a), "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW + OneCycleLR", "loss": f"MSE on {a.targets}", "device": str(DEVICE),
        "bf16": AUTOCAST is not contextlib.nullcontext,
        "params": n_params,
        "target_norm": {"mean": norm[0].tolist(), "std": norm[1].tolist(), "labels": log.LABELS},
        "data_placement": placement,
        "dann": dann,                                    # None without --dann
        "model_config": getattr(module, "CONFIG", {}),   # sizes from the model file, {} if it has none
        "split": split_info(),
        "split_sizes": {"sim_train": len(train), "sim_val": len(val),
                        "exp_adapt": len(adapt), "exp_test": len(s["exp_test"])},
    }, model)
    print(f"model {a.model}{(' + ' + ('DANN' if a.align == 'disc' else 'SWD') + ' (lambda_max ' + str(a.lambda_max) + ')') if a.dann else ''}"
          f"{' + XY input (' + a.xy_input + ')' if XY_INPUT else ''}, targets {a.targets}: "
          f"{n_params / 1e6:.2f}M params on {DEVICE} -> {run}")

    # ---- training: best checkpoint on sim_val
    train_eval = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:TRAIN_EVAL_SIZE]]
    y_train_eval, y_val, y_adapt = labels(Ys, train_eval), labels(Ys, val), labels(Ye, adapt)
    best, best_ep, rows = float("inf"), 0, []
    nan = float("nan")
    for ep in range(1, n_epochs + 1):
        t0 = time.time()
        if ep <= a.headstart:   # head start: plain regression of the base model, no discriminator
            out = {"train_loss_std": train_epoch(model.base, opt, sched, loss_fn, Xs, Ys, train, norm),
                   "domain_loss": nan, "disc_acc": nan, "disc_grad_norm": nan, "lambda": 0.0, "disc_lr": 0.0}
        else:
            out = epoch_fn(model, opt, sched, loss_fn, Xs, Ys, train, norm)
        extra = out if isinstance(out, dict) else {"train_loss_std": out}   # DANN: + domain_loss, disc_acc, lambda
        train_loss = extra.pop("train_loss_std")
        mt = log.metrics(predict(model, Xs, Ys, train_eval, norm), y_train_eval)
        mv = log.metrics(predict(model, Xs, Ys, val, norm), y_val)
        me = log.metrics(predict(model, Xe, Ye, adapt, norm), y_adapt)

        is_best = ep > a.headstart and mv["MSE"] < best   # checkpoint only from the DANN epochs
        if is_best:
            best, best_ep = mv["MSE"], ep
            torch.save(model.state_dict(), run / "best.pt")
        rows.append(log.epoch_row(ep, train_loss, mt, mv, me, sched.get_last_lr()[0], time.time() - t0, extra))
        log.log_epoch(run, rows, best_ep, is_best, dann_start=a.headstart)

    # ---- final evaluation with the best checkpoint
    model.load_state_dict(torch.load(run / "best.pt", map_location=DEVICE))
    exp_splits = ["exp_adapt"] + (["exp_test"] if a.final else [])
    evals = [("sim_val", model, Xs, Ys, val)] + [(k, model, Xe, Ye, s[k]) for k in exp_splits]
    ada = adabn(model, Xe, Ye, adapt)    # statistics from exp_adapt images, labels unused
    if ada is not None:
        evals += [(f"{k}_adabn", ada, Xe, Ye, s[k]) for k in exp_splits]

    y_mean = norm[0].cpu().numpy()[COLS]   # baseline: always predict the training mean
    results = {"best_epoch": best_ep, "last_epoch": n_epochs, "headstart_epochs": a.headstart, "splits": {}}
    for name, m, X, Y, idx in evals:
        pred, true = predict(m, X, Y, idx, norm), labels(Y, idx)
        results["splits"][name] = {**log.metrics(pred, true), "baseline": log.baseline(y_mean, true)}
        log.save_split(run, name, idx.numpy(), true, pred)
    log.write_results(run, results)


if __name__ == "__main__":
    main()
