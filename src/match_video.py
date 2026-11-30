"""Video: every experiment image next to the simulation image with the closest label (X, Y, Z).

    python src/match_video.py                                   # raw data -> samples/exp_vs_sim.mp4
    python src/match_video.py --fps 25 --scale 4
    python src/match_video.py --exp data/cache/<settings>/exp.h5 --sim data/cache/<settings>/sim.h5 \
        --output samples/exp_vs_sim_pp.mp4
    python src/match_video.py --sort xyz                        # order frames by label instead of index
    python src/match_video.py --limit 200                       # quick test

Nearest neighbour = Euclidean distance in label space (all three axes in the same units).
Only the labels of sim.h5 are loaded fully; the matched sim images are read one by one.
Needs: pip install imageio imageio-ffmpeg scipy  (without imageio-ffmpeg a .gif is written)
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--exp", default="data/original_103k_norm16bin/exp.h5")
ap.add_argument("--sim", default="data/original_103k_norm16bin/sim.h5")
ap.add_argument("--output", default="samples/exp_vs_sim.mp4")
ap.add_argument("--fps", type=int, default=15)
ap.add_argument("--scale", type=int, default=3, help="pixel upscaling of the 128x128 imag es")
ap.add_argument("--crf", type=int, default=28,
                help="H.264 quality: higher = smaller file (28 ≈ 24 MB for all 1621 frames)")
ap.add_argument("--cmap", default="inferno")
ap.add_argument("--sort", choices=["index", "xyz", "zyx"], default="index",
                help="frame order: exp index (scan order) or sorted by label")
ap.add_argument("--limit", type=int, default=None, help="only the first N frames")
a = ap.parse_args()

cmap = colormaps[a.cmap]
try:
    font = ImageFont.truetype("arial.ttf", 16)
except OSError:
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()


def to_rgb(img):
    """Per-image min-max -> colormap -> upscaled uint8 RGB."""
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    img = (img - lo) / (hi - lo + 1e-12)
    rgb = (cmap(img)[..., :3] * 255).astype(np.uint8)
    return np.kron(rgb, np.ones((a.scale, a.scale, 1), np.uint8))


def fmt(y):
    return f"X={y[0]:.3f}  Y={y[1]:.3f}  Z={y[2]:.3f}"


with h5py.File(a.exp, "r") as fe, h5py.File(a.sim, "r") as fs:
    Xe, Ye = fe["X"], fe["Y"][:]
    Xs, Ys = fs["X"], fs["Y"][:]
    print(f"exp {Xe.shape}, sim {Xs.shape}")

    dist, nn = cKDTree(Ys).query(Ye)
    print(f"label distance to nearest sim: median {np.median(dist):.4f}, max {dist.max():.4f}")

    order = np.arange(len(Ye))
    if a.sort == "xyz":
        order = np.lexsort((Ye[:, 2], Ye[:, 1], Ye[:, 0]))
    elif a.sort == "zyx":
        order = np.lexsort((Ye[:, 0], Ye[:, 1], Ye[:, 2]))
    if a.limit:
        order = order[:a.limit]

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401  (bundled ffmpeg binary)
        writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=None, macro_block_size=16,
                                    pixelformat="yuv420p",
                                    ffmpeg_params=["-crf", str(a.crf), "-preset", "veryfast",
                                                   "-movflags", "+faststart"])
    except ImportError:
        out = out.with_suffix(".gif")
        writer = None
        gif_frames = []
        print("imageio-ffmpeg not installed -> writing GIF instead")

    s = 128 * a.scale
    gap, head = 16, 70
    W = 2 * s + gap
    W += (-W) % 16                       # width/height divisible by 16 for H.264
    H = s + head
    H += (-H) % 16

    for k, i in enumerate(order):
        j = nn[i]
        frame = Image.new("RGB", (W, H), (20, 20, 20))
        frame.paste(Image.fromarray(to_rgb(Xe[i])), (0, head))
        frame.paste(Image.fromarray(to_rgb(Xs[j])), (s + gap, head))
        d = ImageDraw.Draw(frame)
        d.text((6, 4), f"Experiment  #{i}", fill="white", font=font)
        d.text((6, 26), fmt(Ye[i]), fill=(200, 200, 200), font=font)
        d.text((s + gap + 6, 4), f"Simulation  #{j}   (dist {dist[i]:.4f})", fill="white", font=font)
        d.text((s + gap + 6, 26), fmt(Ys[j]), fill=(200, 200, 200), font=font)
        d.text((6, 48), f"frame {k + 1}/{len(order)}", fill=(130, 130, 130), font=font)
        if writer is not None:
            writer.append_data(np.asarray(frame))
        else:
            gif_frames.append(frame)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(order)}")

    if writer is not None:
        writer.close()
    else:
        gif_frames[0].save(out, save_all=True, append_images=gif_frames[1:],
                           duration=int(1000 / a.fps), loop=0)

print(f"saved {out}")
