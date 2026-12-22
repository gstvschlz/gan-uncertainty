from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
import seaborn
from mpl_toolkits.axes_grid1 import ImageGrid
from PIL import Image
from sklearn.manifold import MDS
from sklearn.metrics.pairwise import euclidean_distances

plt.style.use(["science", "ieee", "bright", "no-latex"])
plt.rcParams.update({
    "legend.fontsize": "small", "axes.labelsize": "medium", "axes.titlesize": "medium",
    "xtick.labelsize": "medium", "ytick.labelsize": "medium", "savefig.dpi": 600, "figure.dpi": 100,
})
FIGSIZE, DATA_DIR, OUT_DIR = (3.5, 3.5), Path("src/snesim/data"), Path("outputs/figures")

def calculate_uncertainty(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    p = a.sum(axis=0, dtype=np.int64) / len(a) if a.dtype.kind in "biu" else a.mean(axis=0, dtype=np.float64)
    return np.minimum(p, 1.0 - p)

def proportions_pct(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(arr).reshape(len(arr), -1)
    sand = a.sum(axis=1, dtype=np.int64) * (100.0 / a.shape[1]) if a.dtype.kind in "biu" else a.mean(axis=1, dtype=np.float64) * 100.0
    return sand, 100.0 - sand

def load_samples(data_dir: Path | str = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    base = Path(data_dir)
    return np.loadtxt(base / "reference_ti", skiprows=3).reshape(150, 150), np.loadtxt(base / "samples50", skiprows=6, ndmin=2)

def joint_mds(snesim: np.ndarray, gan: np.ndarray, random_state: int = 0) -> tuple[np.ndarray, np.ndarray]:
    combined = np.vstack([snesim.reshape(len(snesim), -1), gan.reshape(len(gan), -1)]).astype(np.float32, copy=False)
    dist = euclidean_distances(combined)
    emb = np.zeros((len(combined), 3)) if dist.max() == 0 else MDS(n_components=3, metric_mds=True, metric="precomputed", init="classical_mds", random_state=random_state).fit_transform(dist)
    return emb[: len(snesim)], emb[len(snesim) :]

def _save(fig: mpl.figure.Figure, path: Path) -> None:
    fig.savefig(path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

def _categorical_cb(ax: mpl.axes.Axes, cax: mpl.axes.Axes | None = None) -> None:
    cmap = mpl.colors.ListedColormap(["black", "white"])
    norm = mpl.colors.BoundaryNorm([-0.5, 0.5, 1.5], 2, clip=True)
    fmt = mpl.ticker.FuncFormatter(lambda x, _pos: ("Shale", "Sandstone")[norm(x)])
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    plt.colorbar(sm, ticks=[0, 1], format=fmt, spacing="proportional", label="Facies", **({"cax": cax} if cax is not None else {"ax": ax}))

def _pair_grid(left: np.ndarray, right: np.ndarray, cmap: str, label: str, path: Path) -> None:
    vmin, vmax = float(min(left.min(), right.min())), float(max(left.max(), right.max()))
    fig = plt.figure(figsize=FIGSIZE)
    grid = ImageGrid(fig, 111, nrows_ncols=(1, 2), axes_pad=0.15, share_all=True, cbar_location="right", cbar_mode="single", cbar_pad=0.15)
    grid[0].set(title="Traditional workflow", ylabel="Y coordinate (m)")
    grid[1].set_title("Proposed workflow")
    for ax, data in zip(grid, (left, right)):
        im = ax.imshow(data, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_xlabel("X coordinate (m)")
        ax.grid(False)
    cb = grid.cbar_axes[0].colorbar(im)
    cb.ax.yaxis.labelpad = 15
    cb.set_label(label)
    _save(fig, path)

def _realizations_grid(arr: np.ndarray, path: Path, rng: np.random.Generator) -> None:
    idx = rng.choice(len(arr), size=4, replace=len(arr) < 4)
    fig = plt.figure(figsize=(8, 3.5))
    grid = ImageGrid(fig, 111, nrows_ncols=(2, 2), axes_pad=0.05, cbar_location="right", cbar_mode="single", cbar_pad=0.15)
    _categorical_cb(grid[-1], cax=grid.cbar_axes[0])
    for ax, img in zip(grid, arr[idx]):
        ax.imshow(img, cmap="gray", origin="lower")
        ax.set(xticks=range(0, img.shape[1], 50), yticks=range(0, img.shape[0], 50))
        ax.grid(False)
    _save(fig, path)

def main(snesim_path="outputs/snesim/snesim.npy", gan_path="outputs/gan/gan.npy", data_dir=DATA_DIR, out_dir=OUT_DIR, seed: int = 69096) -> None:
    out, data, rng = Path(out_dir), Path(data_dir), np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    reference_ti, samples = load_samples(data)
    snesim, gan = np.load(snesim_path).reshape(-1, 150, 150), np.load(gan_path).reshape(-1, 150, 150)

    with Image.open(data / "strebelle.png") as im:
        ti = np.asarray(im.convert("L"))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.imshow(ti, cmap="gray", origin="lower")
    ax.set(xlabel="X coordinate (m)", ylabel="Y coordinate (m)")
    ax.grid(False)
    _categorical_cb(ax)
    _save(fig, out / "strebelle_ti.pdf")

    fig, ax = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    ax[0].imshow(reference_ti, cmap="gray", origin="lower")
    ax[0].set(title="Ground truth", xlabel="X coordinate (m)", ylabel="Y coordinate (m)")
    shale = samples[:, 3] == 0
    ax[1].scatter(samples[shale, 0], samples[shale, 1], marker="o", color="black", s=10)
    ax[1].scatter(samples[~shale, 0], samples[~shale, 1], marker="o", c="white", edgecolors="black", s=10)
    ax[1].set(title="Location map", xlabel="X coordinate (m)", xlim=(0, reference_ti.shape[1]), aspect="equal")
    ax[1].grid(True, linestyle="--", color="black", linewidth=0.4)
    _save(fig, out / "sample_map.pdf")

    _realizations_grid(snesim, out / "snesim_grid.pdf", rng)
    _realizations_grid(gan, out / "gan_grid.pdf", rng)
    s_mean = snesim.sum(axis=0, dtype=np.int64) / len(snesim) if snesim.dtype.kind in "biu" else snesim.mean(axis=0)
    g_mean = gan.sum(axis=0, dtype=np.int64) / len(gan) if gan.dtype.kind in "biu" else gan.mean(axis=0)
    s_unc, g_unc = np.minimum(s_mean, 1.0 - s_mean), np.minimum(g_mean, 1.0 - g_mean)
    s_std = np.sqrt(np.clip(s_mean * (1.0 - s_mean), 0.0, None)) if snesim.dtype.kind in "biu" and snesim.max() <= 1 and snesim.min() >= 0 else snesim.std(axis=0)
    g_std = np.sqrt(np.clip(g_mean * (1.0 - g_mean), 0.0, None)) if gan.dtype.kind in "biu" and gan.max() <= 1 and gan.min() >= 0 else gan.std(axis=0)
    _pair_grid(s_mean, g_mean, "gray", "Mean value", out / "etype.pdf")
    _pair_grid(s_std, g_std, "jet", "Standard deviation value", out / "std_plot.pdf")
    _pair_grid(s_unc, g_unc, "jet", "Uncertainty", out / "uncertainty.pdf")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    im = ax.imshow(np.abs(s_mean - g_mean), cmap="jet", origin="lower")
    ax.set(title="Absolute difference between workflows", xlabel="X coordinate (m)", ylabel="Y coordinate (m)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Delta")
    _save(fig, out / "absolute_diff.pdf")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    seaborn.histplot(data={"Traditional": s_unc.ravel(), "Proposed": g_unc.ravel()}, multiple="dodge", element="step", ax=ax)
    _save(fig, out / "uncertainty_histogram.pdf")

    (s_sand, s_shale), (g_sand, g_shale), colors = proportions_pct(snesim), proportions_pct(gan), ["cornflowerblue", "lightcoral"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    seaborn.boxplot(
        x=["Traditional"] * (2 * len(s_sand)) + ["Proposed"] * (2 * len(g_sand)),
        y=np.concatenate([s_shale, s_sand, g_shale, g_sand]),
        hue=["Shale"] * len(s_sand) + ["Sand"] * len(s_sand) + ["Shale"] * len(g_sand) + ["Sand"] * len(g_sand),
        palette=colors, showfliers=False, ax=ax,
    )
    p_ref = float(reference_ti.mean()) * 100.0
    for c, v in zip(colors, (100.0 - p_ref, p_ref)):
        ax.axhline(v, color=c, linestyle="dashed")
    ax.set_ylabel("Facies proportion in %")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], labels=["Shale proportion", "Sand proportion"], bbox_to_anchor=(0, 1.02, 1, 0.2), frameon=True, loc="lower left", mode="expand", ncol=2)
    _save(fig, out / "proportions.pdf")

    s_emb, g_emb = joint_mds(snesim, gan)
    dists = [np.linalg.norm(e - e.mean(axis=0), axis=1) for e in (s_emb, g_emb)]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    seaborn.boxplot(data=dists, width=0.1, showfliers=False, ax=ax)
    for i, d in enumerate(dists):
        ax.text(i + 0.1, float(d.mean()), f"{d.mean():.2f}")
    ax.set(xlabel="Workflow", ylabel="Distance to centroid")
    ax.set_xticks([0, 1], ["Sliding Windows Only", "GANs"])
    _save(fig, out / "mds_distance.pdf")

    fig = plt.figure(figsize=FIGSIZE)
    ax3d = fig.add_subplot(111, projection="3d")
    ax3d.scatter3D(*s_emb.T)
    ax3d.scatter3D(*g_emb.T)
    ax3d.set(xlabel="X dimension", ylabel="Y dimension", zlabel="Z dimension")
    ax3d.legend(["Traditional workflow", "Proposed workflow"])
    _save(fig, out / "mds3d.pdf")


class Plots:
    def __init__(self, **kwargs) -> None:
        main(**kwargs)


if __name__ == "__main__":
    main()
