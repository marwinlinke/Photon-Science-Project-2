# Preprocessing tuning app (marimo notebook).
# Start from the repo root:
#     marimo edit src/data_tuning.py     # editable notebook in the browser
#     marimo run src/data_tuning.py      # app view only
# Needs: pip install -r requirements-local.txt (local only; the server does not need marimo)

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="Proj 2 – preprocessing tuning")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path

    import h5py
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    REPO = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(REPO / "src"))
    from preprocess import (DEFAULTS, cache_dir, cache_ok, domain_gap, estimate_background,
                            export, output_paths, preprocess, read_subset, run_name)
    from preprocess_log import fig_comparison, fig_examples, summary

    return (
        DEFAULTS,
        REPO,
        cache_dir,
        cache_ok,
        domain_gap,
        estimate_background,
        export,
        fig_comparison,
        fig_examples,
        h5py,
        json,
        mo,
        np,
        output_paths,
        plt,
        preprocess,
        read_subset,
        run_name,
        summary,
    )


@app.cell
def _(REPO, mo):
    mo.md("# Preprocessing tuning\n"
          "1. move the sliders: images update live · "
          "2. **Compute metrics**: domain gap + XYZ information, logged as a table · "
          "3. **Write to cache**: full preprocessed files for training")
    sim_path = mo.ui.text(str(REPO / "data/original_103k_norm16bin/sim.h5"), label="simulation h5", full_width=True)
    exp_path = mo.ui.text(str(REPO / "data/original_103k_norm16bin/exp.h5"), label="experiment h5", full_width=True)
    out_dir = mo.ui.text(str(REPO / "data" / "cache"), label="cache root (one folder per setting)", full_width=True)
    n_blocks = mo.ui.slider(8, 64, value=40, step=8, label="sim subset for metrics (blocks of 128 images)",
                            show_value=True, debounce=True)
    n_live = mo.ui.slider(256, 2048, value=768, step=256, label="images per domain in the live preview",
                          show_value=True, debounce=True)
    mo.vstack([sim_path, exp_path, out_dir, n_blocks, n_live])
    return exp_path, n_blocks, n_live, out_dir, sim_path


@app.cell
def _(exp_path, h5py, mo, n_blocks, np, read_subset, sim_path):
    with mo.status.spinner("loading data ..."):
        # whole random blocks of 128 images (fast to read from the chunked sim file)
        Xs_raw, Ys = read_subset(sim_path.value, n_blocks.value * 128)
        with h5py.File(exp_path.value, "r") as _f:
            Xe_raw, Ye = _f["X"][:].astype(np.float32), _f["Y"][:].astype(np.float32)
    mo.md(f"loaded **sim** {Xs_raw.shape}, **exp** {Xe_raw.shape}")
    return Xe_raw, Xs_raw, Ye, Ys


@app.cell
def _(h5py, mo, np, sim_path):
    # label matching (as in match_video.py): ALL sim labels in a KD-tree, so every exp image gets the sim
    # image with the closest (X, Y, Z) from the whole file; only the few matched images are read later
    from scipy.spatial import cKDTree
    with mo.status.spinner("sim labels for label matching ..."):
        with h5py.File(sim_path.value, "r") as _f:
            sim_tree = cKDTree(_f["Y"][:].astype(np.float32))

    def read_sim(idx):
        """Raw sim images + labels for the given indices (h5py needs sorted, unique indices)."""
        u, inv = np.unique(idx, return_inverse=True)
        with h5py.File(sim_path.value, "r") as f:
            return f["X"][u].astype(np.float32)[inv], f["Y"][u].astype(np.float32)[inv]

    return read_sim, sim_tree


@app.cell
def _(mo):
    mo.md("""
    ## Data overview (raw data)
    Short version of the exploration notebook, on the loaded subset. Key findings so far:
    sim = sparse ray hits (9 discrete levels, ~70% zeros); exp = smooth, with a strong background
    gradient and no zeros; exp labels lie inside the sim range; X/Y are a scan grid, Z has 3 main levels.
    Z changes mainly contrast, fine structure and sharpness, hardly the position (comparison below).
    The image comparison (mean images, profiles, total intensity, PCA) is further down, original vs. preprocessed.

    **Label range**: keep only images whose X, Y and Z lie inside the ranges (sim and exp alike). The
    table, the label plots, the live preview, the examples and the metrics below then use only these images.
    Not affected: the background template (always all exp images), the Z comparison (needs the full
    exp scan) and *Write to cache* (always the complete files).
    """)
    return


@app.cell
def _(Ye, Ys, mo, np):
    def _rs(j, c):
        lo = float(np.floor(min(Ys[:, j].min(), Ye[:, j].min()) * 100) / 100)
        hi = float(np.ceil(max(Ys[:, j].max(), Ye[:, j].max()) * 100) / 100)
        return mo.ui.range_slider(lo, hi, step=0.005, value=[lo, hi], label=f"{c} range",
                                  show_value=True, debounce=True, full_width=True)
    x_rng, y_rng, z_rng = _rs(0, "X"), _rs(1, "Y"), _rs(2, "Z")
    mo.vstack([x_rng, y_rng, z_rng])
    return x_rng, y_rng, z_rng


@app.cell
def _(Xe_raw, Xs_raw, Ye, Ys, mo, np, x_rng, y_rng, z_rng):
    # label crop: boolean masks over the loaded sim subset and all exp images
    label_box = np.array([x_rng.value, y_rng.value, z_rng.value], dtype=np.float32)   # (3, 2): lo, hi per label

    def _inside(Y):
        return np.all((Y >= label_box[:, 0] - 1e-6) & (Y <= label_box[:, 1] + 1e-6), axis=1)

    s_idx, e_idx = np.flatnonzero(_inside(Ys)), np.flatnonzero(_inside(Ye))   # indices into Xs_raw / Xe_raw
    mo.stop(len(s_idx) < 10 or len(e_idx) < 10,
            mo.md(f"**Label range too narrow:** {len(s_idx)} sim / {len(e_idx)} exp images left (need ≥ 10 each)."))
    Xs_c, Ys_c, Xe_c, Ye_c = Xs_raw[s_idx], Ys[s_idx], Xe_raw[e_idx], Ye[e_idx]
    mo.md(f"label range keeps **{len(s_idx)} / {len(Ys)} sim** ({len(s_idx) / len(Ys):.0%}) and "
          f"**{len(e_idx)} / {len(Ye)} exp** ({len(e_idx) / len(Ye):.0%}) images")
    return Xe_c, Xs_c, Ye_c, Ys_c, e_idx, label_box, s_idx


@app.cell
def _(Xe_c, Xe_raw, Xs_c, Xs_raw, Ye, Ye_c, Ys, Ys_c, mo, np):
    def _summ(name, X, Y):
        flat = X.reshape(len(X), -1)
        return {
            "data": name, "images": len(X), "shape": f"{X.shape[1]}×{X.shape[2]}",
            "pixel min / max": f"{X.min():.3f} / {X.max():.3f}",
            "pixel mean": round(float(X.mean()), 3),
            "zeros": f"{np.mean(X == 0):.1%}",
            "distinct values (1st img)": int(len(np.unique(X[0]))),
            "total intensity (median)": int(np.median(flat.sum(1))),
            **{f"{c} range": f"{Y[:, j].min():.3f} – {Y[:, j].max():.3f}" for j, c in enumerate("XYZ")},
            **{f"{c} unique": int(len(np.unique(Y[:, j]))) for j, c in enumerate("XYZ")},
        }
    _rows = [_summ("sim (subset)", Xs_raw, Ys), _summ("exp", Xe_raw, Ye)]
    if len(Ys_c) < len(Ys) or len(Ye_c) < len(Ye):
        _rows += [_summ("sim, label range", Xs_c, Ys_c), _summ("exp, label range", Xe_c, Ye_c)]
    mo.ui.table(_rows, selection=None)
    return


@app.cell
def _(Xe_c, Xs_c, Ye, Ye_c, Ys, Ys_c, label_box, np, plt):
    # top: labels inside the range in colour, removed ones in grey, range as dashed lines / box
    # bottom: mean raw images of the kept sim and exp images (what the network would see on average)
    _cut = len(Ys_c) < len(Ys) or len(Ye_c) < len(Ye)
    _fig, _ax = plt.subplots(2, 5, figsize=(22, 7.6), gridspec_kw={"height_ratios": [1, 1.15]})
    for _j, _c in enumerate("XYZ"):
        _a = _ax[0, _j]
        _b = np.histogram_bin_edges(np.r_[Ys[:, _j], Ye[:, _j]], 50)
        if _cut:   # full data as outline, for comparison
            _a.hist(Ys[:, _j], _b, histtype="step", color="0.6", weights=np.full(len(Ys), 1 / len(Ys)))
            _a.hist(Ye[:, _j], _b, histtype="step", color="0.3", weights=np.full(len(Ye), 1 / len(Ye)))
        _a.hist(Ys_c[:, _j], _b, alpha=.6, label="sim", weights=np.full(len(Ys_c), 1 / len(Ys)))
        _a.hist(Ye_c[:, _j], _b, alpha=.6, label="exp", weights=np.full(len(Ye_c), 1 / len(Ye)))
        for _v in label_box[_j]:
            _a.axvline(_v, color="k", ls="--", lw=.8)
        _a.set_title(f"label {_c}" + (" (outline: before cropping)" if _cut else "")); _a.legend(fontsize=7)
        _a.set_ylabel("share of loaded images", fontsize=8)
    for _a, (_k, _l, _t) in zip(_ax[0, 3:], [(0, 1, "X–Y: exp is a scan grid"), (0, 2, "X–Z: exp has ~3 Z levels")]):
        if _cut:
            _a.scatter(Ys[:, _k], Ys[:, _l], s=1, c="0.85", label="removed")
            _a.scatter(Ye[:, _k], Ye[:, _l], s=4, c="0.6")
        _a.scatter(Ys_c[:, _k], Ys_c[:, _l], s=1, alpha=.3, label="sim")
        _a.scatter(Ye_c[:, _k], Ye_c[:, _l], s=4, c="C1", label="exp")
        (_x0, _x1), (_y0, _y1) = label_box[_k], label_box[_l]
        _a.plot([_x0, _x1, _x1, _x0, _x0], [_y0, _y0, _y1, _y1, _y0], "k--", lw=.8)
        _a.set_xlabel("XYZ"[_k]); _a.set_ylabel("XYZ"[_l]); _a.set_title(_t); _a.legend(fontsize=7, markerscale=3)
    _ms, _me = Xs_c.mean(0), Xe_c.mean(0)
    for _a, _im, _t in [(_ax[1, 0], _ms, f"sim mean ({len(Xs_c)} images)"), (_ax[1, 1], _me, f"exp mean ({len(Xe_c)} images)")]:
        _a.imshow(_im, cmap="inferno"); _a.set_title(_t, fontsize=9); _a.axis("off")
    _sn, _en = _ms / (_ms.max() + 1e-9), _me / (_me.max() + 1e-9)
    _m = np.abs(_en - _sn).max() + 1e-9
    _ax[1, 2].imshow(_en - _sn, cmap="RdBu_r", vmin=-_m, vmax=_m)
    _ax[1, 2].set_title("exp − sim (each mean scaled to max 1)", fontsize=9); _ax[1, 2].axis("off")
    _ax[1, 3].plot(_sn.mean(1), label="sim"); _ax[1, 3].plot(_en.mean(1), label="exp")
    _ax[1, 3].set_title("row profile of the means (top → bottom)", fontsize=9); _ax[1, 3].legend(fontsize=7)
    _ax[1, 4].plot(_sn.mean(0), label="sim"); _ax[1, 4].plot(_en.mean(0), label="exp")
    _ax[1, 4].set_title("column profile of the means (left → right)", fontsize=9); _ax[1, 4].legend(fontsize=7)
    _fig.suptitle("labels and mean raw images" + (" after label cropping" if _cut else " (no label cropping)"), y=1.0)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(Ye, np):
    # --- what does Z change? The experiment measured the same X-Y positions at all three Z levels,
    # so images at identical position that differ only in Z can be compared directly (exp only:
    # the simulation has no exact repeats of a position at other Z values).
    from collections import defaultdict as _dd
    from scipy.ndimage import gaussian_filter as _gauss

    Z_LEVELS = (0.44, 0.70, 0.96)

    def _find_triplets(Y, grid=0.005, tol=0.03):
        groups = _dd(dict)
        for i, (x, y, z) in enumerate(Y):
            groups[(int(round(x / grid)), int(round(y / grid)))][round(float(z), 2)] = i
        rows = []
        for g in groups.values():
            row = []
            for t in Z_LEVELS:
                z = min(g, key=lambda z: abs(z - t))
                row.append(g[z] if abs(z - t) < tol else -1)
            if min(row) >= 0:
                rows.append(row)
        return np.array(rows, dtype=int)

    z_trip = _find_triplets(Ye)   # (positions, 3): exp indices at Z 0.44 / 0.70 / 0.96

    def z_features(im):
        """Image properties that could carry Z: intensity, contrast, fine structure, sharpness, position."""
        bg = np.percentile(im, 10)
        sig = np.clip(im - bg, 0, None)
        gy, gx = np.gradient(_gauss(im, 1))
        tot = sig.sum() + 1e-9
        rr, cc = np.mgrid[:im.shape[0], :im.shape[1]]
        cr, cc_ = (sig * rr).sum() / tot, (sig * cc).sum() / tot
        return {"signal (mean above bg)": sig.mean(),
                "contrast (p99 - p10)": np.percentile(im, 99) - bg,
                "fine structure (std high-pass)": (im - _gauss(im, 2)).std(),
                "edge sharpness (mean gradient)": np.hypot(gx, gy).mean(),
                "position: centroid row": cr, "position: centroid col": cc_,
                "extent: spread row": np.sqrt((sig * (rr - cr) ** 2).sum() / tot),
                "extent: spread col": np.sqrt((sig * (cc - cc_) ** 2).sum() / tot)}

    def z_share(X3):
        """X3: (positions, 3, H, W). Per feature: share of its variation that comes from Z at fixed
        position (vs. from the position itself) and the median change from Z 0.44 to Z 0.96."""
        F = [[z_features(im) for im in trip] for trip in X3]
        out = {}
        for name in F[0][0]:
            v = np.array([[f[name] for f in trip] for trip in F])          # (positions, 3)
            within, between = v.var(1).mean(), v.mean(1).var()
            out[name] = {"Z share": within / (within + between + 1e-12),
                         "change Z .44->.96": np.median((v[:, 2] - v[:, 0]) / (np.abs(v[:, 0]) + 1e-9))}
        return out

    return Z_LEVELS, z_share, z_trip


@app.cell
def _(mo, z_trip):
    z_pos = mo.ui.slider(0, len(z_trip) - 1, value=0, show_value=True, debounce=True,
                         label="exp position (measured at all 3 Z levels)")
    return (z_pos,)


@app.cell
def _(Xe_raw, mo, z_share, z_trip):
    # computed once (raw data); the position slider below only redraws the images
    with mo.status.spinner("Z comparison (raw) ..."):
        z_raw = z_share(Xe_raw[z_trip])
    return (z_raw,)


@app.cell
def _(Xe_raw, Ye, Z_LEVELS, mo, np, plt, z_pos, z_raw, z_trip):
    _t = z_trip[z_pos.value]
    _ims = [Xe_raw[i] for i in _t]
    _fig, _ax = plt.subplots(1, 4, figsize=(16, 4))
    _lo, _hi = min(i.min() for i in _ims), max(i.max() for i in _ims)
    for _a, _im, _i in zip(_ax, _ims, _t):
        _a.imshow(_im, cmap="inferno", vmin=_lo, vmax=_hi); _a.axis("off")
        _a.set_title(f"X {Ye[_i, 0]:.3f}  Y {Ye[_i, 1]:.3f}  Z {Ye[_i, 2]:.2f}", fontsize=9)
    _d = _ims[2] - _ims[0]; _m = np.abs(_d).max()
    _ax[3].imshow(_d, cmap="RdBu_r", vmin=-_m, vmax=_m); _ax[3].axis("off")
    _ax[3].set_title(f"Z {Z_LEVELS[2]} minus Z {Z_LEVELS[0]}", fontsize=9)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"### What does Z change? (raw experiment)\n"
              f"{len(z_trip)} X-Y positions were measured at all three Z levels, so images at the **same position** "
              "can be compared. *Z share* = part of a property's variation that comes from Z rather than from the "
              "position (0 = only position matters, 1 = only Z). On the raw data, Z mainly changes contrast, fine "
              "structure and sharpness; position and extent are set almost entirely by X and Y. "
              "The same comparison after preprocessing is further down."),
        z_pos, _fig,
        mo.ui.table([{"property": k, "Z share": round(float(v["Z share"]), 2),
                      "change Z .44 -> .96": f"{v['change Z .44->.96']:+.0%}"} for k, v in z_raw.items()],
                    selection=None),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Settings
    """)
    return


@app.cell
def _(DEFAULTS, mo):
    d = DEFAULTS
    bg_on = mo.ui.checkbox(value=d["bg_quantile"] is not None, label="background template (exp)")
    bg_q = mo.ui.slider(1, 30, value=d["bg_quantile"] or 5, step=1, label="percentile", show_value=True, debounce=True)
    _crop = d["crop"] or (0, 128, 0, 128)
    crop_on = mo.ui.checkbox(value=d["crop"] is not None, label="crop")
    r0 = mo.ui.number(0, 64, value=_crop[0], label="row0", debounce=True)
    r1 = mo.ui.number(64, 128, value=_crop[1], label="row1", debounce=True)
    c0 = mo.ui.number(0, 64, value=_crop[2], label="col0", debounce=True)
    c1 = mo.ui.number(64, 128, value=_crop[3], label="col1", debounce=True)
    off_on = mo.ui.checkbox(value=d["offset_pct"] is not None, label="per-image offset")
    off_pct = mo.ui.slider(0, 20, value=d["offset_pct"] or 1, step=0.5, label="percentile", show_value=True, debounce=True)
    sqrt = mo.ui.checkbox(value=d["sqrt"], label="sqrt")
    sim_blur = mo.ui.slider(0, 4, value=d["sim_blur_sigma"], step=0.25, label="sim-only blur σ", show_value=True, debounce=True)
    blur = mo.ui.slider(0, 4, value=d["blur_sigma"], step=0.25, label="blur σ (both)", show_value=True, debounce=True)
    ds = mo.ui.dropdown(["1", "2", "4"], value=str(d["downsample"]), label="downsample")
    sc_on = mo.ui.checkbox(value=d["scale_pct"] is not None, label="scaling")
    sc_hi = mo.ui.slider(90, 100, value=d["scale_pct"] or 99.5, step=0.1, label="divide by pct", show_value=True, debounce=True)
    min_range = mo.ui.number(0.0, 0.5, value=d["min_range"], step=0.001, label="min_range", debounce=True)
    dc_on = mo.ui.checkbox(value=bool(d["dark_cut"]), label="dark cutoff")
    dc_t = mo.ui.slider(0.01, 0.5, value=d["dark_cut"] or 0.15, step=0.01, label="threshold t", show_value=True, debounce=True)
    flip_x = mo.ui.dropdown(["off", "sim", "exp"], value=d["flip_x"] or "off", label="mirror left-right")

    mo.hstack([
        mo.vstack([mo.md("**1. background**"), bg_on, bg_q]),
        mo.vstack([mo.md("**2. crop**"), crop_on, mo.hstack([r0, r1]), mo.hstack([c0, c1])]),
        mo.vstack([mo.md("**3./4. offset (dark level), sqrt**"), off_on, off_pct, sqrt]),
        mo.vstack([mo.md("**2b./5./6. blur, downsample**"), sim_blur, blur, ds]),
        mo.vstack([mo.md("**7. scaling (brightness)**"), sc_on, sc_hi, min_range]),
        mo.vstack([mo.md("**8. dark cutoff (after scaling)**"), dc_on, dc_t]),
        mo.vstack([mo.md("**9. flip x (one domain)**"), flip_x]),
    ], justify="start", gap=2)
    return (
        bg_on,
        bg_q,
        blur,
        c0,
        c1,
        crop_on,
        dc_on,
        dc_t,
        ds,
        flip_x,
        min_range,
        off_on,
        off_pct,
        r0,
        r1,
        sc_hi,
        sc_on,
        sim_blur,
        sqrt,
    )


@app.cell
def _(
    bg_on,
    bg_q,
    blur,
    c0,
    c1,
    crop_on,
    dc_on,
    dc_t,
    ds,
    flip_x,
    min_range,
    mo,
    off_on,
    off_pct,
    r0,
    r1,
    run_name,
    sc_hi,
    sc_on,
    sim_blur,
    sqrt,
):
    p = dict(
        bg_quantile=float(bg_q.value) if bg_on.value else None,
        crop=(int(r0.value), int(r1.value), int(c0.value), int(c1.value)) if crop_on.value else None,
        offset_pct=float(off_pct.value) if off_on.value else None,
        sqrt=bool(sqrt.value),
        sim_blur_sigma=float(sim_blur.value),
        blur_sigma=float(blur.value),
        downsample=int(ds.value),
        scale_pct=float(sc_hi.value) if sc_on.value else None,
        min_range=float(min_range.value),
        dark_cut=float(dc_t.value) if dc_on.value else None,
        flip_x=None if flip_x.value == "off" else flip_x.value,
    )
    name = run_name(p)
    cmd = ("python src/preprocess.py"
           f" --bg-quantile {p['bg_quantile'] if p['bg_quantile'] is not None else -1:g}"
           f" --crop {' '.join(map(str, p['crop'])) if p['crop'] else '0 0 0 0'}"
           f" --offset-pct {p['offset_pct'] if p['offset_pct'] is not None else -1:g}"
           f"{' --sqrt' if p['sqrt'] else ''}"
           f" --sim-blur {p['sim_blur_sigma']:g} --blur {p['blur_sigma']:g} --downsample {p['downsample']}"
           f" --scale {p['scale_pct'] if p['scale_pct'] is not None else -1:g}"
           f" --min-range {p['min_range']:g}"
           f" --dark-cut {p['dark_cut'] if p['dark_cut'] else -1:g}"
           f" --flip-x {p['flip_x'] or 'off'}")
    mo.md(f"**name:** `{name}`\n\n**same conversion from the command line:**\n```bash\n{cmd}\n```")
    return name, p


@app.cell
def _(Xe_c, Xs_c, Ye_c, Ys_c, n_live, np):
    # small random sample for the live preview, so slider changes stay fast;
    # the metrics below use the whole loaded sample (both inside the label range)
    _r = np.random.default_rng(0)
    _si = np.sort(_r.choice(len(Xs_c), min(n_live.value, len(Xs_c)), replace=False))
    _ei = np.sort(_r.choice(len(Xe_c), min(n_live.value, len(Xe_c)), replace=False))
    Xs_live_raw, Ys_live, Xe_live_raw, Ye_live = Xs_c[_si], Ys_c[_si], Xe_c[_ei], Ye_c[_ei]
    return Xe_live_raw, Xs_live_raw, Ye_live, Ys_live


@app.cell
def _(Xe_raw, bg_on, bg_q, estimate_background):
    # depends only on the background controls, not on every setting; uses ALL exp images,
    # exactly like the command line and the cache writer below
    bg = estimate_background(Xe_raw, float(bg_q.value)) if bg_on.value else None
    return (bg,)


@app.cell
def _(Xe_live_raw, Xs_live_raw, bg, mo, np, p, preprocess):
    with mo.status.spinner("preprocessing ..."):
        Xs = preprocess(Xs_live_raw, p, sim=True)
        Xe = preprocess(Xe_live_raw, p, bg)
    mo.md(f"output **{Xs.shape[1]}×{Xs.shape[2]}** | sim mean {Xs.mean():.3f}, zeros {np.mean(Xs == 0):.1%} "
          f"| exp mean {Xe.mean():.3f}, zeros {np.mean(Xe == 0):.1%}")
    return Xe, Xs


@app.cell
def _(mo):
    seed = mo.ui.number(0, 9999, value=0, label="example seed", debounce=True)
    n_ex = mo.ui.slider(2, 6, value=4, label="examples", show_value=True, debounce=True)
    pairing = mo.ui.dropdown(["matched labels", "random"], value="matched labels", label="sim examples")
    mo.hstack([seed, n_ex, pairing], justify="start")
    return n_ex, pairing, seed


@app.cell
def _(
    Xe,
    Xe_live_raw,
    Xe_raw,
    Xs,
    Xs_live_raw,
    Ye,
    Ye_live,
    Ys_live,
    bg,
    e_idx,
    fig_examples,
    mo,
    n_ex,
    np,
    p,
    pairing,
    preprocess,
    read_sim,
    seed,
    sim_tree,
):
    if pairing.value == "random":
        _out = fig_examples(Xs_live_raw, Xe_live_raw, Xs, Xe, Ys_live, Ye_live, n=n_ex.value, seed=int(seed.value))
    else:
        # n random exp images (all of exp.h5 inside the label range), each with the sim image whose label is closest
        _ei = np.random.default_rng(int(seed.value)).choice(e_idx, min(n_ex.value, len(e_idx)), replace=False)
        _dist, _si = sim_tree.query(Ye[_ei])
        _Xs_m_raw, _Ys_m = read_sim(_si)
        _Xs_m, _Xe_m = preprocess(_Xs_m_raw, p, sim=True), preprocess(Xe_raw[_ei], p, bg)
        _fig = fig_examples(_Xs_m_raw, Xe_raw[_ei], _Xs_m, _Xe_m, _Ys_m, Ye[_ei], n=n_ex.value,
                            paired=True, ids=(_si, _ei), hist=(Xs_live_raw, Xs, Xe_live_raw, Xe))
        _out = mo.vstack([
            mo.md(f"Each column: an exp image and the sim image with the **closest label** (whole sim file; "
                  f"label distance {', '.join(f'{d:.3f}' for d in _dist)}). Histograms: live preview sample."),
            _fig])
    _out
    return


@app.cell
def _(Xe_live_raw, Xs_live_raw, summary):
    # raw side of the comparison: computed once, not on every slider change
    raw_summary = summary(Xs_live_raw, Xe_live_raw)
    return (raw_summary,)


@app.cell
def _(Xe, Xs, fig_comparison, mo, raw_summary, summary):
    mo.vstack([
        mo.md("### Original vs. preprocessed: simulation, experiment and their difference\n"
              "Top row original, bottom row with the current settings. "
              "Goal: the exp − sim difference fades, the histograms overlap, the PCA clouds merge."),
        fig_comparison(raw_summary, summary(Xs, Xe)),
    ])
    return


@app.cell
def _(bg, plt):
    _fig, _ax = plt.subplots(figsize=(4.5, 3.6))
    if bg is not None:
        _im = _ax.imshow(bg, cmap="viridis"); plt.colorbar(_im, ax=_ax)
        _ax.set_title("exp background template\n(should be smooth, no beam structures)", fontsize=9)
    else:
        _ax.set_title("background template off")
    _ax.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(Xe_raw, bg, mo, p, preprocess, z_share, z_trip):
    # depends on the settings only; the position slider only redraws the images below
    with mo.status.spinner("Z comparison (preprocessed) ..."):
        _flat = preprocess(Xe_raw[z_trip.ravel()], p, bg)
        z_Xp = _flat.reshape(len(z_trip), 3, *_flat.shape[1:])
        z_pp = z_share(z_Xp)
    return z_Xp, z_pp


@app.cell
def _(Xe_raw, Ye, Z_LEVELS, mo, np, plt, z_Xp, z_pos, z_pp, z_raw, z_trip):
    _zp = z_pp
    _Xp = z_Xp
    _t = z_trip[z_pos.value]
    _fig, _ax = plt.subplots(2, 4, figsize=(16, 8))
    for _r, (_imgs, _lab) in enumerate([([Xe_raw[i] for i in _t], "raw"), (list(_Xp[z_pos.value]), "preprocessed")]):
        _lo, _hi = min(i.min() for i in _imgs), max(i.max() for i in _imgs)
        for _c, (_im, _i) in enumerate(zip(_imgs, _t)):
            _ax[_r, _c].imshow(_im, cmap="inferno", vmin=_lo, vmax=_hi); _ax[_r, _c].axis("off")
            _ax[_r, _c].set_title(f"{_lab}: Z {Ye[_i, 2]:.2f}", fontsize=9)
        _d = _imgs[2] - _imgs[0]; _m = np.abs(_d).max() + 1e-9
        _ax[_r, 3].imshow(_d, cmap="RdBu_r", vmin=-_m, vmax=_m); _ax[_r, 3].axis("off")
        _ax[_r, 3].set_title(f"{_lab}: Z {Z_LEVELS[2]} minus Z {Z_LEVELS[0]}", fontsize=9)
    _fig.tight_layout()
    _key = ["contrast (p99 - p10)", "fine structure (std high-pass)", "edge sharpness (mean gradient)"]
    _before = np.mean([z_raw[k]["Z share"] for k in _key])
    _after = np.mean([_zp[k]["Z share"] for k in _key])
    mo.vstack([
        mo.md(f"### How much Z information survives the preprocessing? (experiment)\n"
              f"Same position as above (slider in *Data overview*), raw vs. current settings. "
              f"Mean Z share of contrast, fine structure and sharpness: **{_before:.2f} raw -> {_after:.2f} preprocessed**. "
              "Counterpart to the domain gap check: that one shows how similar sim and exp become, this one what "
              "the preprocessing removes from the property that carries Z. Settings that smooth fine structure "
              "(sim blur, blur, dark cut, downsampling) tend to lower it."),
        _fig,
        mo.ui.table([{"property": k, "Z share raw": round(float(z_raw[k]["Z share"]), 2),
                      "Z share preprocessed": round(float(_zp[k]["Z share"]), 2),
                      "change Z .44 -> .96 raw": f"{z_raw[k]['change Z .44->.96']:+.0%}",
                      "change Z .44 -> .96 preprocessed": f"{_zp[k]['change Z .44->.96']:+.0%}"} for k in z_raw],
                    selection=None),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Metrics
    **domain AUC**: linear sim-vs-exp classifier on PCA features (0.5 = no gap, 1.0 = trivially separable) → should go **down**.
    **R² sim**: gradient boosting trained on sim, tested on held-out sim blocks → should stay **high** (information about XYZ survives).
    **R² exp**: same model applied to exp. Only a hint, do **not** tune on it (that is tuning on the test set).
    Each value is **mean ± std over several repeats** (different sim/exp subsamples and train/test block splits).
    """)
    return


@app.cell
def _(mo):
    feat_kind = mo.ui.dropdown(["profiles + PCA20", "profiles", "PCA50"], value="profiles + PCA20",
                               label="regression features")
    repeats = mo.ui.slider(1, 5, value=3, label="repeats", show_value=True, debounce=True)
    run = mo.ui.run_button(label="Compute metrics")
    get_log, set_log = mo.state([])
    mo.hstack([feat_kind, repeats, run], justify="start", gap=2)
    return feat_kind, get_log, repeats, run, set_log


@app.cell
def _(domain_gap, np):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score

    def profile_features(X):
        # mean intensity per row and per column: band/edge positions appear directly as
        # steps in these curves, which tree models read much better than raw-pixel PCA
        return np.c_[X.mean(2), X.mean(1)]

    def evaluate(Xs, Ys, Xe, Ye, kind, repeats, blocks):
        """blocks: 128-block id of every sim image (from its index in the loaded subset)."""
        ub = np.unique(blocks)
        res = {"domain_AUC": []}
        for c in "XYZ":
            res[f"R2_sim_{c}"], res[f"R2_exp_{c}"] = [], []

        for r in range(repeats):
            rng = np.random.default_rng(r)
            # domain gap on a fresh random subsample each repeat
            n = min(len(Xs), len(Xe))
            res["domain_AUC"].append(domain_gap(Xs[rng.permutation(len(Xs))[:n]],
                                                Xe[rng.permutation(len(Xe))[:n]], seed=r))
            # block-wise split: images of one 128-block never end up in train and test
            te = np.isin(blocks, rng.choice(ub, max(1, len(ub) // 5), replace=False))
            fs, fe = [], []
            if kind in ("profiles", "profiles + PCA20"):
                fs.append(profile_features(Xs)); fe.append(profile_features(Xe))
            if kind in ("PCA50", "profiles + PCA20"):
                k = 50 if kind == "PCA50" else 20
                pca = PCA(k, random_state=r).fit(Xs[~te].reshape((~te).sum(), -1))
                fs.append(pca.transform(Xs.reshape(len(Xs), -1)))
                fe.append(pca.transform(Xe.reshape(len(Xe), -1)))
            Fs, Fe = np.hstack(fs), np.hstack(fe)
            for j, c in enumerate("XYZ"):
                m = HistGradientBoostingRegressor(max_iter=300, random_state=r).fit(Fs[~te], Ys[~te, j])
                res[f"R2_sim_{c}"].append(r2_score(Ys[te, j], m.predict(Fs[te])))
                res[f"R2_exp_{c}"].append(r2_score(Ye[:, j], m.predict(Fe)))
        return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}

    return (evaluate,)


@app.cell
def _(
    Xe_c,
    Xs_c,
    Ye,
    Ye_c,
    Ys,
    Ys_c,
    bg,
    evaluate,
    feat_kind,
    get_log,
    json,
    label_box,
    mo,
    name,
    p,
    preprocess,
    repeats,
    run,
    s_idx,
    set_log,
):
    mo.stop(not run.value, mo.md("_Click **Compute metrics** to evaluate the current settings._"))

    # metrics use the whole loaded sample (not the small live preview); processed only on click
    with mo.status.spinner("preprocessing the loaded sample ..."):
        _Xs, _Xe = preprocess(Xs_c, p, sim=True), preprocess(Xe_c, p, bg)
    with mo.status.spinner(f"{repeats.value} repeats: domain gap + regression ..."):
        # block ids from the position in the loaded subset (read in blocks of 128), also after label cropping
        _m = evaluate(_Xs, Ys_c, _Xe, Ye_c, feat_kind.value, repeats.value, blocks=s_idx // 128)

    # which settings differ from the previous logged run?
    _prev = get_log()[-1]["_params"] if get_log() else None
    if _prev is None:
        _changed = "(first run)"
    else:
        _pp = json.loads(_prev)
        _changed = ", ".join(f"{k}: {_pp.get(k)} → {v}" for k, v in p.items()
                             if json.dumps(_pp.get(k)) != json.dumps(list(v) if isinstance(v, tuple) else v)) or "(nothing)"

    _box = "full" if len(Ys_c) == len(Ys) and len(Ye_c) == len(Ye) else \
        " ".join(f"{c} {lo:g}–{hi:g}" for c, (lo, hi) in zip("XYZ", label_box))
    _row = {"changed vs previous": _changed, "label range": _box, "images sim / exp": f"{len(Ys_c)} / {len(Ye_c)}",
            "features": feat_kind.value, "repeats": repeats.value}
    for _k, (_mu, _sd) in _m.items():
        _row[_k] = f"{_mu:.3f} ± {_sd:.3f}"
    _row["name"] = name
    _row["_params"] = json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()})
    set_log(lambda log: log + [_row])

    mo.md(f"**domain AUC {_row['domain_AUC']}** · "
          f"R² sim X/Y/Z: {_row['R2_sim_X']} / {_row['R2_sim_Y']} / {_row['R2_sim_Z']} · "
          f"R² exp X/Y/Z: {_row['R2_exp_X']} / {_row['R2_exp_Y']} / {_row['R2_exp_Z']}")
    return


@app.cell
def _(get_log, mo):
    _log = [{k: v for k, v in r.items() if not k.startswith("_")} for r in get_log()]
    mo.vstack([
        mo.md("### Results log\nChange **one** setting per run; the first column shows what changed. "
              "A difference only counts if it is clearly larger than the ± values. "
              "The table can be downloaded as CSV."),
        mo.ui.table(_log, selection=None, page_size=20) if _log else mo.md("_no runs yet_"),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Write to cache
    Converts the **complete** simulation (~103k) and experiment files with the current settings into
    `<cache root>/<settings>/` together with a report: `stats.json`, `stats.md` (statistics of all
    preprocessed images), `figures/` (comparison + histograms over all images, original and
    preprocessed; 4 example images) and a row in `index.csv`.
    If the data for these settings already exists it is reused (tick "force" to recompute).
    The simulation takes a few minutes and needs ~2 GB RAM.
    """)
    return


@app.cell
def _(cache_dir, cache_ok, mo, out_dir, output_paths, p):
    cdir = cache_dir(out_dir.value, p)
    dst_exp, dst_sim = output_paths(out_dir.value, p)
    force = mo.ui.checkbox(label="force recompute (overwrite existing cache)")
    write = mo.ui.run_button(label="Write full preprocessed files + report to cache")
    _st = lambda ok: "✅" if ok else "— missing"
    mo.vstack([
        mo.md(f"folder `{cdir}`\n\n"
              f"- `exp.h5` {_st(cache_ok(dst_exp, p))} · `sim.h5` {_st(cache_ok(dst_sim, p))}"),
        mo.hstack([write, force], justify="start", gap=2),
    ])
    return cdir, dst_exp, dst_sim, force, write


@app.cell
def _(
    Xe,
    Xe_raw,
    Xs,
    Xs_raw,
    Ye,
    Ys,
    bg,
    cache_ok,
    cdir,
    dst_exp,
    dst_sim,
    exp_path,
    export,
    force,
    mo,
    out_dir,
    p,
    sim_path,
    write,
):
    mo.stop(not write.value)
    if cache_ok(dst_exp, p) and cache_ok(dst_sim, p) and not force.value:
        _msg = "**Already cached** with these settings (tick force to recompute)."
    else:
        export(out_dir.value, p, sim_path.value, exp_path.value, bg, (Xs_raw, Xe_raw, Xs, Xe, Ys, Ye),
               bars=lambda key, n: mo.status.progress_bar(total=n, title=f"writing {key}.h5 + statistics"))
        _msg = "**Written:** `exp.h5`, `sim.h5`, `stats.json`, `stats.md`, `figures/`, row in `index.csv`."
    _parts = [mo.md(_msg + f"\n\nTrain with `python src/train.py --cache {cdir}`")]
    if (cdir / "stats.md").exists():
        _parts.append(mo.accordion({"stats.md": mo.md(
            (cdir / "stats.md").read_text(encoding="utf-8").split("## Figures")[0])}))
    mo.vstack(_parts)
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
