"""Everything train.py writes, plots or prints for a run (no training code here).

Run folder runs/<date-time>_<model>[_<name>]/:
    config.json   all settings: arguments, constants, cache, split (incl. hash), model CONFIG
    model.txt     the model as built, layer by layer
    log.csv       one row per epoch: train_loss_std (running, standardized units), train_* (fixed
                  sample of sim_train, evaluated like sim_val -> directly comparable), val_*, exp_*,
                  with --dann also domain_loss, disc_acc (balanced), disc_grad_norm, lambda
                  and disc_lr, then lr, seconds; --headstart epochs are the first rows (domain_loss,
                  disc_acc, disc_grad_norm empty, lambda 0)
    loss.png      MSE over epochs (mean, X, Y, Z; with --targets only those) for train / sim_val / exp_adapt, updated every epoch
    best.pt       best checkpoint (lowest sim_val MSE), saved by train.py
    metrics.json  best/last epoch; final R² / MAE / MSE per split incl. AdaBN, each with a
                  baseline (always predicting the sim_train mean)
    predictions_<split>.csv   true and predicted X/Y/Z (--targets only) per image of the best checkpoint
    pred_<split>.png          predicted vs. true X/Y/Z
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

LABELS = "XYZ"
TARGETS = "XYZ"   # set by train.py (--targets): the labels in pred/true arrays, metrics, CSVs and plots


# --------------------------------------------------------------------------- metrics
def metrics(pred, true):
    """R², MAE and MSE per label + overall MSE (mean over TARGETS).
    pred, true: (N, len(TARGETS)) arrays in label units."""
    out = {}
    for j, c in enumerate(TARGETS):
        err = pred[:, j] - true[:, j]
        out[f"R2_{c}"] = float(1 - (err ** 2).sum() / ((true[:, j] - true[:, j].mean()) ** 2).sum())
        out[f"MAE_{c}"] = float(np.abs(err).mean())
        out[f"MSE_{c}"] = float((err ** 2).mean())
    out["MSE"] = float(((pred - true) ** 2).mean())
    return out


def baseline(y_mean, true):
    """Metrics of always predicting y_mean (the sim_train mean)."""
    return metrics(np.broadcast_to(y_mean, true.shape), true)


# --------------------------------------------------------------------------- run folder
def new_run(root, model_name, name=""):
    """Create and return runs/<date-time>_<model>[_<name>]/."""
    run = Path(root) / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{model_name}" + (f"_{name}" if name else ""))
    run.mkdir(parents=True)
    return run


def write_config(run, config, model):
    (run / "config.json").write_text(json.dumps(config, indent=2))
    (run / "model.txt").write_text(str(model))


def epoch_row(ep, train_loss, mt, mv, me, lr, seconds, extra=None):
    """One log.csv row from the metrics of train sample / sim_val / exp_adapt.
    extra: further training values (DANN: domain_loss, disc_acc, lambda)."""
    return {"epoch": ep, "train_loss_std": train_loss,
            **{f"train_{k}": v for k, v in mt.items()},
            **{f"val_{k}": v for k, v in mv.items()},
            **{f"exp_{k}": v for k, v in me.items()},
            **(extra or {}),
            "lr": lr, "seconds": seconds}


def log_epoch(run, rows, best_ep, is_best, dann_start=0):
    """Rewrite log.csv and loss.png with all rows so far, print one line for the last epoch."""
    with open(run / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    plot_losses(rows, best_ep, run / "loss.png", dann_start)
    r = rows[-1]
    r2 = lambda split: "/".join(f"{r[f'{split}_R2_{c}']:.3f}" for c in TARGETS)
    print(f"ep {r['epoch']:3d} | train MSE {r['train_MSE']:.5f} | val MSE {r['val_MSE']:.5f} "
          f"R² {TARGETS} {r2('val')} | exp R² {r2('exp')} | "
          + (f"dom {r['domain_loss']:.3f} acc {r['disc_acc']:.2f} λ {r['lambda']:.2f} | " if "domain_loss" in r else "")
          + f"{r['seconds']:.0f}s{' *' if is_best else ''}")


def save_split(run, name, idx, true, pred):
    """predictions_<name>.csv + pred_<name>.png for one evaluated split."""
    scatter(pred, true, name, run / f"pred_{name}.png")
    header = ",".join(["index"] + [f"true_{c}" for c in TARGETS] + [f"pred_{c}" for c in TARGETS])
    np.savetxt(run / f"predictions_{name}.csv", np.c_[idx, true, pred], delimiter=",",
               header=header, comments="", fmt=["%d"] + ["%.6f"] * (2 * len(TARGETS)))


def write_results(run, results):
    """metrics.json + printed summary."""
    (run / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nbest checkpoint: epoch {results['best_epoch']} of {results['last_epoch']}")
    for name, r in results["splits"].items():
        b, t = r["baseline"], "/".join(TARGETS)
        print(f"  {name:16s} R² {t} " + " ".join(f"{r[f'R2_{c}']:7.3f}" for c in TARGETS)
              + f" | MAE {t} " + " ".join(f"{r[f'MAE_{c}']:.4f}" for c in TARGETS)
              + " (baseline " + " ".join(f"{b[f'MAE_{c}']:.4f}" for c in TARGETS) + ")")


# --------------------------------------------------------------------------- plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return matplotlib, plt


def scatter(pred, true, title, path):
    """Predicted vs. true, one panel per label."""
    _, plt = _plt()
    fig, ax = plt.subplots(1, len(TARGETS), figsize=(4.4 * len(TARGETS), 4), squeeze=False)
    for j, a in enumerate(ax[0]):
        a.scatter(true[:, j], pred[:, j], s=3, alpha=.4)
        lo, hi = true[:, j].min(), true[:, j].max()
        a.plot([lo, hi], [lo, hi], "k--", lw=1)
        a.set_xlabel("true"); a.set_ylabel("predicted"); a.set_title(f"{title}: {TARGETS[j]}")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_losses(rows, best_ep, path, dann_start=0):
    """1 x 4: MSE over epochs (mean, X, Y, Z) for train / sim_val / exp_adapt; dotted line = best epoch,
    grey dashed line = end of the --headstart (dann_start > 0).
    With fewer TARGETS only those (+ mean if more than one)."""
    matplotlib, plt = _plt()
    ep = [r["epoch"] for r in rows]
    keys = (["MSE"] if len(TARGETS) > 1 else []) + [f"MSE_{c}" for c in TARGETS]
    titles = (["mean"] if len(TARGETS) > 1 else []) + list(TARGETS)
    fig, ax = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.8), squeeze=False)
    ax = ax[0]
    for a, key, title in zip(ax, keys, titles):
        for split, label in (("train", "train"), ("val", "sim_val"), ("exp", "exp_adapt")):
            a.plot(ep, [r[f"{split}_{key}"] for r in rows], marker=".", label=label)
        if best_ep:
            a.axvline(best_ep, color="k", ls=":", lw=1)
        if dann_start:
            a.axvline(dann_start + 0.5, color="grey", ls="--", lw=1)
        a.set_yscale("log"); a.set_xlabel("epoch"); a.set_title(f"MSE {title}")
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax[0].set_ylabel("MSE (label units)"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
