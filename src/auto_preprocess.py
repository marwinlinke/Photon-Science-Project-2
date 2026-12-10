"""Automatic search for preprocessing settings that close the sim -> exp gap.

For every candidate setting, a small simulation subset and the exp_adapt images are
preprocessed and scored WITHOUT training a network:

  main score   kNN transfer: features (row/column profiles + PCA20 + total intensity) of each
               exp_adapt image are matched to the k most similar simulation images; their mean
               label is the prediction. R2 of X and Y = how well a sim-trained model should transfer.
               Blurring everything does not help this score: position information must survive.
  guards       R2_sim (kNN, held-out sim blocks) must stay >= --min-r2-sim (information kept),
               share of all-black exp images <= --max-black.
  penalty      domain AUC (linear sim-vs-exp classifier, 0.5 = no gap), small weight.
  score        mean(R2_exp_X, R2_exp_Y) - 0.2 * max(0, AUC - 0.6)  (-1 if a guard fails)

Only exp_adapt labels are used (from data/splits.json); exp_test stays untouched.
flip_x = sim is always on, flip_y is always off.

After the search the best --top settings are re-scored with another sim subset, k = 5 and 20,
and a gradient-boosting second opinion. Output in samples/auto_preprocess/<time>/:
  trials.csv   every trial: settings + all metrics
  top.csv      re-scored best settings (final ranking)
  best.json    best setting; best_pairs.png: exp vs nearest-label sim images for it
and the preprocess.py command for the best setting that preprocess.py can already build.

Extra options not (yet) in preprocess.py: experiment-only denoising (median / Gaussian),
gamma curve, global (per-domain) instead of per-image scaling. Trials using them are marked
uses_new=1; port the winning option into preprocess.py before building a cache with it.

Usage (from repo root):
  python src/auto_preprocess.py                         # 200 trials, 4096 sim images
  python src/auto_preprocess.py --trials 50 --n-sim 2048   # quick run
  python src/auto_preprocess.py --only-existing          # search only preprocess.py options
Needs: requirements.txt + optuna (pip install optuna); without optuna a random search is used.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import DEFAULTS, domain_gap, estimate_background, preprocess, read_subset  # noqa: E402

Y_BINS = [0.0, 0.35, 0.68, 1.01]          # low Y (weak signal) / middle / high Y (band jumps back)


# --------------------------------------------------------------------------- pipeline
def apply(X_raw, s, bg, sim):
    """Existing preprocess() + the extra options. Order: [exp denoise] -> preprocess()
    without scaling/dark cut -> scaling (per image or global) -> gamma -> dark cut.
    For settings with uses_new = 0 the result equals preprocess.py exactly."""
    X = X_raw
    if not sim and s["denoise"] != "off":
        if s["denoise"] == "gauss":
            X = gaussian_filter(X, sigma=(0, s["denoise_sigma"], s["denoise_sigma"]), mode="nearest")
        else:                                                  # median3 / median5
            k = int(s["denoise"][-1])
            X = median_filter(X, size=(1, k, k), mode="nearest")
    p = dict(DEFAULTS)
    p.update(bg_quantile=s["bg_quantile"], crop=s["crop"], offset_pct=s["offset_pct"],
             sqrt=s["curve"] == "sqrt", sim_blur_sigma=s["sim_blur"], blur_sigma=s["blur"],
             downsample=s["downsample"], scale_pct=None, dark_cut=None, flip_x="sim")
    X = preprocess(X, p, background=None if sim else bg, sim=sim)

    flat = X.reshape(len(X), -1)
    hi = np.percentile(flat, s["scale_pct"], axis=1)
    if s["scale_mode"] == "per_image":
        X = np.clip(X / np.maximum(hi, s["min_range"])[:, None, None], 0, 1)
    else:                                                      # one divisor per domain
        X = np.clip(X / max(float(np.median(hi)), 1e-6), 0, 1)
    if s["curve"] == "gamma":
        X = X ** s["gamma"]
    t = s["dark_cut"]
    if t:
        X = np.clip((X - t) / (1 - t), 0, 1)
    return X.astype(np.float32)


def uses_new(s):
    return int(s["denoise"] != "off" or s["curve"] == "gamma" or s["scale_mode"] != "per_image")


# --------------------------------------------------------------------------- search space
def sample(trial, only_existing):
    """Draw one setting (optuna trial or the RandomTrial below)."""
    s = {}
    bg = trial.suggest_categorical("bg_quantile", ["off", 0.5, 1, 2, 5, 10])
    s["bg_quantile"] = None if bg == "off" else float(bg)
    r0 = trial.suggest_int("crop_top", 0, 15)
    c0 = trial.suggest_int("crop_left", 0, 15)
    s["crop"] = (r0, 128, c0, 128) if (r0 or c0) else None
    off = trial.suggest_categorical("offset_pct", ["off", 0.5, 1, 3, 6, 10])
    s["offset_pct"] = None if off == "off" else float(off)
    s["sim_blur"] = round(trial.suggest_float("sim_blur", 0.0, 2.5), 2)
    s["blur"] = round(trial.suggest_float("blur", 0.0, 1.5), 2)
    s["downsample"] = trial.suggest_categorical("downsample", [1, 2])
    s["scale_pct"] = round(trial.suggest_float("scale_pct", 95.0, 99.9), 1)
    s["min_range"] = round(trial.suggest_float("min_range", 0.001, 0.5, log=True), 4)
    dc = round(trial.suggest_float("dark_cut", 0.0, 0.4), 2)
    s["dark_cut"] = dc if dc >= 0.02 else None
    if only_existing:
        s.update(curve=trial.suggest_categorical("curve", ["none", "sqrt"]), gamma=None,
                 scale_mode="per_image", denoise="off", denoise_sigma=None)
    else:
        s["curve"] = trial.suggest_categorical("curve", ["none", "sqrt", "gamma"])
        s["gamma"] = round(trial.suggest_float("gamma", 0.3, 1.5), 2) if s["curve"] == "gamma" else None
        s["scale_mode"] = trial.suggest_categorical("scale_mode", ["per_image", "global"])
        s["denoise"] = trial.suggest_categorical("denoise", ["off", "median3", "median5", "gauss"])
        s["denoise_sigma"] = (round(trial.suggest_float("denoise_sigma", 0.5, 1.5), 2)
                              if s["denoise"] == "gauss" else None)
    return s


class RandomTrial:
    """Stand-in for optuna.Trial when optuna is not installed (plain random search)."""
    def __init__(self, rng):
        self.rng = rng

    def suggest_categorical(self, _, choices):
        return choices[self.rng.integers(len(choices))]

    def suggest_int(self, _, lo, hi):
        return int(self.rng.integers(lo, hi + 1))

    def suggest_float(self, _, lo, hi, log=False):
        if log:
            return float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        return float(self.rng.uniform(lo, hi))


def preprocess_cmd(s):
    """preprocess.py command for a setting with uses_new = 0."""
    f = lambda v: f"{v:g}"
    crop = s["crop"] or (0, 0, 0, 0)
    parts = ["python src/preprocess.py",
             f"--bg-quantile {f(s['bg_quantile']) if s['bg_quantile'] is not None else -1}",
             "--crop " + " ".join(map(str, crop)),
             f"--offset-pct {f(s['offset_pct']) if s['offset_pct'] is not None else -1}",
             "--sqrt" if s["curve"] == "sqrt" else "",
             f"--sim-blur {f(s['sim_blur'])}", f"--blur {f(s['blur'])}",
             f"--downsample {s['downsample']}", f"--scale {f(s['scale_pct'])}",
             f"--min-range {f(s['min_range'])}",
             f"--dark-cut {f(s['dark_cut']) if s['dark_cut'] else -1}", "--flip-x sim"]
    return " ".join(p for p in parts if p)


# --------------------------------------------------------------------------- scoring
def features(X):
    """Row and column mean profiles + total intensity: band/edge positions appear directly."""
    return np.c_[X.mean(2), X.mean(1), X.mean((1, 2))]


def knn_eval(Xs, Ys, Xe, Ye, te_sim, k, seed):
    """kNN from sim features. Returns sim R2 (held-out blocks), exp predictions."""
    tr = ~te_sim
    pca = PCA(20, random_state=seed).fit(Xs[tr].reshape(tr.sum(), -1))
    Fs = np.c_[features(Xs), pca.transform(Xs.reshape(len(Xs), -1))]
    Fe = np.c_[features(Xe), pca.transform(Xe.reshape(len(Xe), -1))]
    mu, sd = Fs[tr].mean(0), Fs[tr].std(0) + 1e-6
    Fs, Fe = (Fs - mu) / sd, (Fe - mu) / sd
    m = KNeighborsRegressor(k, weights="distance").fit(Fs[tr], Ys[tr])
    ps, pe = m.predict(Fs[te_sim]), m.predict(Fe)
    m_all = KNeighborsRegressor(k, weights="distance").fit(Fs, Ys)   # all sim for exp prediction
    return ps, m_all.predict(Fe), Fs, Fe


def gbr_r2_exp(Fs, Ys, Fe, Ye, seed):
    """Gradient-boosting second opinion on the same features (X, Y only)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = []
    for j in (0, 1):
        m = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(Fs, Ys[:, j])
        out.append(r2_score(Ye[:, j], m.predict(Fe)))
    return out


def evaluate(s, data, a, k, seed, second_opinion=False):
    Xs_raw, Ys, Xe_raw, Ye, te_sim, bgs = data
    bg = bgs.get(s["bg_quantile"])
    if s["bg_quantile"] is not None and bg is None:
        bg = bgs[s["bg_quantile"]] = estimate_background(Xe_all_raw_ref[0], s["bg_quantile"])
    t0 = time.time()
    Xs = apply(Xs_raw, s, None, sim=True)
    Xe = apply(Xe_raw, s, bg, sim=False)
    ps, pe, Fs, Fe = knn_eval(Xs, Ys, Xe, Ye, te_sim, k, seed)

    r = {"uses_new": uses_new(s)}
    for j, c in enumerate("XYZ"):
        r[f"R2_sim_{c}"] = r2_score(Ys[te_sim, j], ps[:, j])
        r[f"R2_exp_{c}"] = r2_score(Ye[:, j], pe[:, j])
        off = float(np.mean(Ye[:, j] - pe[:, j]))             # label offset c (slide 7), info only
        r[f"offset_{c}"] = off
        r[f"R2_exp_{c}_offset"] = r2_score(Ye[:, j], pe[:, j] + off)
    for lo, hi in zip(Y_BINS[:-1], Y_BINS[1:]):                # where does it work?
        m = (Ye[:, 1] >= lo) & (Ye[:, 1] < hi)
        tag = f"{lo:g}-{min(hi, 1):g}"
        r[f"MAE_X_Y{tag}"] = float(np.abs(pe[m, 0] - Ye[m, 0]).mean()) if m.any() else np.nan
        r[f"MAE_Y_Y{tag}"] = float(np.abs(pe[m, 1] - Ye[m, 1]).mean()) if m.any() else np.nan
    r["black_exp"] = float((Xe.reshape(len(Xe), -1).max(1) < 0.05).mean())
    r["AUC"] = (domain_gap(Xs[rng_pick(len(Xs), len(Xe), seed)], Xe, seed=seed)
                if not a.no_auc else np.nan)
    if second_opinion:
        r["GBR_R2_exp_X"], r["GBR_R2_exp_Y"] = gbr_r2_exp(Fs, Ys, Fe, Ye, seed)

    r2_exp = (r["R2_exp_X"] + r["R2_exp_Y"]) / 2
    r2_sim = min(r["R2_sim_X"], r["R2_sim_Y"])
    auc = 0.6 if np.isnan(r["AUC"]) else r["AUC"]
    r["guard_ok"] = int(r2_sim >= a.min_r2_sim and r["black_exp"] <= a.max_black)
    r["score"] = r2_exp - 0.2 * max(0.0, auc - 0.6) - (0 if r["guard_ok"] else 1)
    r["seconds"] = time.time() - t0
    return r, Xs, Xe


def rng_pick(n, m, seed):
    return np.random.default_rng(seed).permutation(n)[:min(n, m)]


# --------------------------------------------------------------------------- data
Xe_all_raw_ref = [None]      # all exp images (unlabeled) for background templates, as preprocess.py


def load(a, seed):
    Xs_raw, Ys = read_subset(a.sim, a.n_sim, seed=seed)
    with h5py.File(a.exp, "r") as f:
        Xe_all = f["X"][:].astype(np.float32)
        Ye_all = f["Y"][:].astype(np.float32)
    Xe_all_raw_ref[0] = Xe_all
    split = json.loads(Path(a.splits).read_text())
    if split["_meta"]["n_exp"] != len(Ye_all):
        raise ValueError(f"{a.splits} does not match {a.exp}")
    idx = np.asarray(split["exp_adapt"])
    # sim test part: whole 128-blocks (read_subset returns consecutive blocks of 128)
    blocks = np.arange(len(Xs_raw)) // 128
    ub = np.unique(blocks)
    te = np.isin(blocks, np.random.default_rng(seed).choice(ub, max(1, len(ub) // 5), replace=False))
    return Xs_raw, Ys, Xe_all[idx], Ye_all[idx], te, {None: None}


# --------------------------------------------------------------------------- figure
def pairs_figure(Xs, Ys, Xe, Ye, path, n=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tree = cKDTree(Ys)
    order = np.argsort(Ye[:, 1])
    pick = order[np.linspace(0, len(order) - 1, n).astype(int)]
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    for i, e in enumerate(pick):
        d, j = tree.query(Ye[e])
        ax[0, i].imshow(Xe[e], cmap="inferno", vmin=0, vmax=1)
        ax[0, i].set_title("exp X%.2f Y%.2f Z%.2f" % tuple(Ye[e]), fontsize=7)
        ax[1, i].imshow(Xs[j], cmap="inferno", vmin=0, vmax=1)
        ax[1, i].set_title("sim X%.2f Y%.2f Z%.2f  d=%.3f" % (*Ys[j], d), fontsize=7)
        for r in (0, 1):
            ax[r, i].axis("off")
    fig.suptitle("best setting: exp_adapt (top) vs. nearest-label simulation image (bottom), sorted by Y")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", default="data/original_103k_norm16bin/sim.h5")
    ap.add_argument("--exp", default="data/original_103k_norm16bin/exp.h5")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", default="samples/auto_preprocess")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--n-sim", type=int, default=4096, help="sim images per evaluation (whole blocks of 128)")
    ap.add_argument("--k", type=int, default=10, help="neighbours for the kNN score")
    ap.add_argument("--top", type=int, default=10, help="best settings re-scored at the end")
    ap.add_argument("--min-r2-sim", type=float, default=0.85, help="guard: min kNN R2 on sim for X and Y")
    ap.add_argument("--max-black", type=float, default=0.15, help="guard: max share of all-black exp images")
    ap.add_argument("--only-existing", action="store_true", help="search only options preprocess.py has")
    ap.add_argument("--no-auc", action="store_true", help="skip the domain AUC (faster)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    print(f"loading {a.n_sim} sim images + exp_adapt ...")
    data = load(a, a.seed)
    print(f"  sim {data[0].shape}, exp_adapt {data[2].shape}, output {out}")

    rows = []

    def record(s, r, trial_no, stage):
        row = {"trial": trial_no, "stage": stage, **{f"s_{k}": v for k, v in s.items()}, **r}
        rows.append(row)
        import pandas as pd
        pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
        print(f"[{trial_no:4d}] score {r['score']:+.3f}  R2exp X/Y {r['R2_exp_X']:+.3f}/{r['R2_exp_Y']:+.3f}"
              f"  R2sim X/Y {r['R2_sim_X']:.3f}/{r['R2_sim_Y']:.3f}  AUC {r['AUC']:.3f}"
              f"  black {r['black_exp']:.2f}  new {r['uses_new']}  {r['seconds']:.1f}s")

    def objective(trial, n):
        s = sample(trial, a.only_existing)
        r, _, _ = evaluate(s, data, a, a.k, a.seed)
        record(s, r, n, "search")
        return r["score"]

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=a.seed))
        study.optimize(lambda t: objective(t, t.number), n_trials=a.trials)
    except ImportError:
        print("optuna not installed -> random search")
        rng = np.random.default_rng(a.seed)
        for n in range(a.trials):
            objective(RandomTrial(rng), n)

    # ---- re-score the best settings: other sim subset, k = 5 / 20, gradient boosting
    import pandas as pd
    df = pd.DataFrame(rows)
    best_rows = df.sort_values("score", ascending=False).head(a.top)
    settings = [{k[2:]: (None if (isinstance(v, float) and np.isnan(v)) else v)
                 for k, v in row.items() if k.startswith("s_")} for _, row in best_rows.iterrows()]
    for s in settings:
        if s["crop"] is not None and not isinstance(s["crop"], tuple):
            s["crop"] = tuple(s["crop"])
        s["downsample"] = int(s["downsample"])

    print(f"\nre-scoring the best {len(settings)} settings with another sim subset ...")
    data2 = load(a, a.seed + 1)
    top = []
    for i, s in enumerate(settings):
        scores = []
        for k in (5, 20):
            r, _, _ = evaluate(s, data2, a, k, a.seed + 1, second_opinion=(k == 5))
            scores.append(r)
            record(s, r, int(best_rows.iloc[i]["trial"]), f"recheck_k{k}")
        top.append({"rank_search": i + 1, "trial": int(best_rows.iloc[i]["trial"]),
                    "score_search": float(best_rows.iloc[i]["score"]),
                    "score_recheck": float(np.mean([r["score"] for r in scores])),
                    "R2_exp_X": float(np.mean([r["R2_exp_X"] for r in scores])),
                    "R2_exp_Y": float(np.mean([r["R2_exp_Y"] for r in scores])),
                    "GBR_R2_exp_X": scores[0]["GBR_R2_exp_X"], "GBR_R2_exp_Y": scores[0]["GBR_R2_exp_Y"],
                    "AUC": float(np.mean([r["AUC"] for r in scores])),
                    "uses_new": uses_new(s), "setting": json.dumps(s), "command": preprocess_cmd(s)
                    if not uses_new(s) else "(needs the new options in preprocess.py)"})
    top = pd.DataFrame(top).sort_values("score_recheck", ascending=False)
    top.to_csv(out / "top.csv", index=False)

    best = json.loads(top.iloc[0]["setting"])
    best["crop"] = tuple(best["crop"]) if best["crop"] else None
    (out / "best.json").write_text(json.dumps({"setting": best, **top.iloc[0].drop("setting").to_dict()},
                                              indent=2, default=str))
    r, Xs, Xe = evaluate(best, data, a, a.k, a.seed)
    pairs_figure(Xs, data[1], Xe, data[3], out / "best_pairs.png")

    print("\n=== final ranking (top.csv) ===")
    print(top[["trial", "score_recheck", "R2_exp_X", "R2_exp_Y", "GBR_R2_exp_X", "GBR_R2_exp_Y",
               "AUC", "uses_new"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nbest setting:", json.dumps(best))
    existing = top[top.uses_new == 0]
    if len(existing):
        print("\nbest setting preprocess.py can build now:\n  " + existing.iloc[0]["command"])
    print(f"\nall results in {out}")


if __name__ == "__main__":
    main()
