"""Generate docs/*.gif animations (`mise run gifs`) directly in P-mode (16-colour palette)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SAND, MUD, BG, INK, GRAY = (255, 255, 255), (0, 0, 0), (250, 250, 247), (30, 30, 30), (120, 120, 128)
T, PAD, ROW, HIST_H = 200, 10, 18, 56
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 12)
REFERENCE = ROOT / "src/snesim/data/strebelle.png"
_RAMP = [tuple(int(a + (b - a) * k / 12) for a, b in zip(INK, BG)) for k in range(13)]
PALETTE = [v for c in (SAND, MUD, BG, INK, GRAY, *_RAMP[1:-1]) for v in c]
_K = np.rint((1.0 - np.arange(256) / 255.0) * 12).astype(np.uint8)
TEXT_LUT = np.where(_K == 0, 3, np.where(_K == 12, 2, 4 + _K)).astype(np.uint8)

def save(frames: list[Image.Image], path: Path, durations: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{path.name}: {len(frames)} frames, {frames[0].size[0]}x{frames[0].size[1]}, {path.stat().st_size / 1e3:.0f} kB")

def timing(n: int, step: int, hold: int) -> list[int]:
    return [] if n <= 0 else [step] * (n - 1) + [hold]

def _sample_idx(total: int, limit: int) -> np.ndarray:
    return np.unique(np.linspace(0, total - 1, min(total, limit)).round().astype(int))

def tile(a: np.ndarray, size: int) -> np.ndarray:
    res = Image.Resampling.BOX if size < a.shape[0] else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((size, size), res)) > 127

def paint(arr: np.ndarray, xy: tuple[int, int], a: np.ndarray) -> None:
    x, y, (sh, sw) = xy[0], xy[1], a.shape
    if a.dtype == np.bool_:
        arr[y - 1 : y + sh + 1, x - 1 : x + sw + 1] = 4
        arr[y : y + sh, x : x + sw] = (~a).astype(np.uint8)
    else:
        arr[y - 1 : y - 1 + sh, x - 1 : x - 1 + sw] = a

def hist_strip(p: np.ndarray, lo: float, hi: float, bins: int, ymax: int) -> np.ndarray:
    arr = np.full((HIST_H + 1, T), 2, dtype=np.uint8)
    if ymax > 0:
        for j, c in enumerate(np.histogram(p, bins=bins, range=(lo, hi))[0]):
            x0, x1 = round(j * T / bins), max(round(j * T / bins), round((j + 1) * T / bins) - 2)
            arr[HIST_H - round(c / ymax * HIST_H) : HIST_H + 1, x0 : x1 + 1] = 4
    arr[HIST_H, :] = 3
    return arr

def pair_frame(panels, heads, foots, label, hists=None, stats=None, bounds=None) -> Image.Image:
    sz = panels[1].shape[0]
    w, h = 2 * sz + 3 * PAD, PAD + ROW + sz + ROW + PAD + (HIST_H + 2 * ROW if hists else 0) + ROW
    arr, mask = np.full((h, w), 2, dtype=np.uint8), Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    put = lambda xy, s, a="mt": d.text(xy, s, font=FONT, fill=255, anchor=a)
    for k, (a, head, foot) in enumerate(zip(panels, heads, foots)):
        x = PAD + k * (sz + PAD)
        put((x + sz // 2, PAD), head)
        paint(arr, (x, PAD + ROW), a)
        put((x + sz // 2, PAD + ROW + sz + 2), foot)
        if hists is not None and stats is not None:
            hy = PAD + ROW + sz + ROW + PAD
            arr[hy : hy + HIST_H + 1, x : x + sz] = hists[k]
            put((x + sz // 2, hy + HIST_H + ROW), stats[k])
            if bounds is not None:
                put((x, hy + HIST_H + 2), f"{bounds[0]:.2f}", "lt")
                put((x + sz, hy + HIST_H + 2), f"{bounds[1]:.2f}", "rt")
                put((x + sz // 2, hy + HIST_H + 2), "sand proportion")
    y = h - ROW - 2
    for k, (idx, name) in enumerate(((0, "sand"), (1, "mud"))):
        x = PAD + k * 60
        arr[y + 3 : y + 13, x : x + 10] = 4
        arr[y + 4 : y + 12, x + 1 : x + 9] = idx
        put((x + 14, y + 1), name, "lt")
    put((w - PAD, y + 1), label, "rt")
    m = np.asarray(mask)
    arr[m > 0] = TEXT_LUT[m[m > 0]]
    im = Image.fromarray(arr, mode="P")
    im.putpalette(PALETTE)
    return im

def reference(size: int = T) -> tuple[np.ndarray, float]:
    with Image.open(REFERENCE) as im:
        raw = np.asarray(im.convert("L")) > 127
    return tile(raw, size), float(raw.mean())

def slerp(a, b, t: float):
    na, nb = a.norm(), b.norm()
    om = (a / na * (b / nb)).sum().clamp(-1, 1).acos() if na > 0 and nb > 0 else None
    if om is None or om.sin().abs() < 1e-6:
        return (1 - t) * a + t * b
    return (((1 - t) * om).sin() * a + (t * om).sin() * b) / om.sin()

def latent_walk(a: argparse.Namespace, out: Path) -> None:
    import torch
    sys.path.insert(0, str(ROOT / "src" / "generative_model"))
    from sampling import generate, latents, load_generator

    torch.manual_seed(a.seed)
    gen = load_generator(a.model_path)
    keys = latents(a.keys, gen.z_ch)
    legs = [(i, j / a.steps) for i in range(a.keys) for j in range(a.steps)]
    tis = generate(gen, torch.stack([slerp(keys[i], keys[(i + 1) % a.keys], t) for i, t in legs]))
    ref, p_ref = reference(T)
    frames = [pair_frame([tile(ti, T), ref], ["generated TI", "reference TI"], [f"sand {ti.mean():.3f}", f"sand {p_ref:.3f}"],
                         f"z{i + 1} to z{(i + 1) % a.keys + 1}, t {t:.2f}   step {n + 1}/{len(legs)}")
              for n, ((i, t), ti) in enumerate(zip(legs, tis))]
    save(frames, out / "ti-latent-walk.gif", timing(len(frames), 90, 90))

def catalog(a: argparse.Namespace, out: Path) -> None:
    cat, (ref, p_ref) = np.load(ROOT / "outputs/catalog.npy").astype(bool), reference(T)
    frames = [pair_frame([tile(cat[i], T), ref], ["catalog TI", "reference TI"], [f"sand {cat[i].mean():.3f}", f"sand {p_ref:.3f}"], f"TI {i + 1}/{len(cat)}")
              for i in _sample_idx(len(cat), a.frames)]
    save(frames, out / "ti-catalog.gif", timing(len(frames), 150, 1500))

def training(a: argparse.Namespace, out: Path) -> None:
    progress = ROOT / "outputs/progress"
    files = sorted(progress.glob("Step *.jpg"), key=lambda p: int(p.stem.split()[1]))
    if not files:
        raise FileNotFoundError(f"No 'Step *.jpg' files found in {progress}")
    picks, size, gap, block = np.sort(np.random.default_rng(a.seed).choice(100, 4, replace=False)), 128, 4, 260
    ref, p_ref = reference(block)
    frames = []
    for f in (files[i] for i in _sample_idx(len(files), a.frames)):
        with Image.open(f) as im:
            grid = np.asarray(im.convert("L")) > 127
        pitch, mosaic, sand = (grid.shape[0] - 2) // 10, np.full((block + 2, block + 2), 2, dtype=np.uint8), []
        for k, p in enumerate(picks):
            r, c = divmod(int(p), 10)
            t = grid[2 + r * pitch : pitch * (r + 1), 2 + c * pitch : pitch * (c + 1)]
            sand.append(t.mean())
            paint(mosaic, (1 + (k % 2) * (size + gap), 1 + (k // 2) * (size + gap)), tile(t, size))
        frames.append(pair_frame([mosaic, ref], ["generator, fixed latents", "reference TI"], [f"sand {np.mean(sand):.3f} (mean of 4)", f"sand {p_ref:.3f}"], f"step {f.stem.split()[1]}"))
    save(frames, out / "training-progression.gif", timing(len(frames), 600 if len(frames) <= 10 else 120, 1500))

def realizations(a: argparse.Namespace, out: Path) -> None:
    base, prop = np.load(ROOT / "outputs/snesim/snesim.npy") > 0.5, np.load(ROOT / "outputs/gan/gan.npy") > 0.5
    n = min(len(base), len(prop))
    pb, pp = base[:n].mean((1, 2)), prop[:n].mean((1, 2))
    lo, hi = float(np.floor(min(pb.min(), pp.min()) * 50) / 50), float(np.ceil(max(pb.max(), pp.max()) * 50) / 50)
    hi = lo + 0.02 if lo == hi else hi
    ymax = max(int(np.histogram(p, bins=16, range=(lo, hi))[0].max()) for p in (pb, pp))
    frames = [pair_frame([tile(base[i], T), tile(prop[i], T)], ["single TI (traditional)", "GAN catalog (proposed)"],
                         [f"sand {pb[i]:.3f}", f"sand {pp[i]:.3f}"], f"realization {i + 1}/{n}",
                         [hist_strip(p[: i + 1], lo, hi, 16, ymax) for p in (pb, pp)],
                         [f"n={i + 1}  std {p[: i + 1].std():.3f}" if i else "n=1" for p in (pb, pp)], (lo, hi))
              for i in _sample_idx(n, a.frames)]
    save(frames, out / "realizations.gif", timing(len(frames), 120, 2000))
    print(f"over {n} realizations: sand mean {pb.mean():.3f} / {pp.mean():.3f}, std {pb.std():.4f} (single TI) / {pp.std():.4f} (GAN catalog)")

GIFS = {"ti-latent-walk": latent_walk, "ti-catalog": catalog, "training-progression": training, "realizations": realizations}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate docs/*.gif")
    p.add_argument("names", nargs="*", choices=[*GIFS, []], metavar="name", help="GIFs to build (default: all)")
    for flag, kw in [("--seed", dict(type=int, default=69096)), ("--out", dict(type=Path, default=ROOT / "docs")),
                     ("--model_path", dict(default=str(ROOT / "checkpoints/generator.ckpt"))), ("--keys", dict(type=int, default=5)),
                     ("--steps", dict(type=int, default=8)), ("--frames", dict(type=int, default=30))]:
        p.add_argument(flag, **kw)
    args = p.parse_args()
    targets = args.names or list(GIFS)
    bg = [n for n in targets if n != "ti-latent-walk"]
    with ThreadPoolExecutor(max_workers=max(1, len(bg))) as pool:
        futs = [pool.submit(GIFS[n], args, args.out) for n in bg]
        if "ti-latent-walk" in targets:
            latent_walk(args, args.out)
        for fut in futs:
            fut.result()
