"""SNESIM baseline (single Strebelle TI) and proposed workflow (one realization per catalog TI) via boitata.SNESIM."""

import argparse, concurrent.futures as cf, os
import boitata as bt, numpy as np
from PIL import Image

NX = 150
OPTS = dict(template_size=30, n_levels=5, min_replicates=10, servo=0.0)

def wells(path: str = "src/snesim/data/samples50") -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, skiprows=6, ndmin=2)
    return data[:, :2] - 0.5, data[:, 3].astype(int)

def simulate(ti: np.ndarray, n: int, seed: int, well_data=None, grid=None) -> np.ndarray:
    well_data = wells() if well_data is None else well_data
    grid = bt.BlockModel((0, 0), (1, 1), (NX, NX)) if grid is None else grid
    model = bt.BlockModel((0, 0), (1, 1), (ti.shape[1], ti.shape[0]), attributes={"facies": ti.ravel().astype(np.int64)})
    return bt.SNESIM(model, "facies", **OPTS).fit(*well_data).simulate(grid, n=n, seed=seed, keep=True).realizations.reshape(n, NX, NX)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--realizations", type=int, default=100, help="Baseline realizations")
    p.add_argument("--n", type=int, help="Use only the first n catalog TIs")
    p.add_argument("--seed", type=int, default=69096)
    args = p.parse_args()

    if args.n is not None and args.n <= 0: raise SystemExit(f"--n must be positive, got {args.n}")
    if not os.path.exists("outputs/catalog.npy"): raise SystemExit("No catalog in outputs/catalog.npy: run `mise run sample` first.")
    catalog = np.load("outputs/catalog.npy")[: args.n]
    if len(catalog) == 0: raise SystemExit("Catalog is empty: nothing to simulate.")

    for d in ("outputs/snesim", "outputs/gan"): os.makedirs(d, exist_ok=True)
    well_data, grid = wells(), bt.BlockModel((0, 0), (1, 1), (NX, NX))
    with Image.open("src/snesim/data/strebelle.png") as img:
        reference = (np.asarray(img.convert("L")) > 127).astype(np.uint8)
    np.save("outputs/snesim/snesim.npy", simulate(reference, args.realizations, args.seed, well_data, grid))
    with cf.ThreadPoolExecutor(max_workers=min(len(catalog), os.cpu_count() or 4)) as ex:
        gan = list(ex.map(lambda item: simulate(item[1], 1, args.seed + item[0], well_data, grid)[0], enumerate(catalog)))
    np.save("outputs/gan/gan.npy", np.stack(gan))
    print(f"Baseline: {args.realizations} realizations; catalog: {len(gan)} realizations")
