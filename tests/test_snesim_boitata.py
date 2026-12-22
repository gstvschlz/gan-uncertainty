"""Property-based & contract tests for boitata.SNESIM conditioning, layout, determinism, and parallelism."""

from __future__ import annotations

import concurrent.futures as cf
import sys
from pathlib import Path

import boitata as bt
import numpy as np
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays as np_arrays
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_snesim  # noqa: E402

STREBELLE_PATH = ROOT / "src" / "snesim" / "data" / "strebelle.png"
SAMPLES50_PATH = ROOT / "src" / "snesim" / "data" / "samples50"


def _load_strebelle() -> np.ndarray:
    with Image.open(STREBELLE_PATH) as img:
        return (np.asarray(img.convert("L")) > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. boitata.BlockModel row-major bijection: ti[y, x] == BlockModel cell (x, y)
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(
    ti=st.tuples(st.integers(2, 16), st.integers(2, 16)).flatmap(
        lambda shape: np_arrays(np.int64, shape, elements=st.integers(0, 1000))
    )
)
def test_blockmodel_row_major_bijection(ti: np.ndarray) -> None:
    ny, nx = ti.shape
    bm = bt.BlockModel((0, 0), (1, 1), (nx, ny), attributes={"facies": ti.ravel().astype(np.int64)})

    ys, xs = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    pts = np.column_stack([xs.ravel() + 0.5, ys.ravel() + 0.5])

    rows = bm.row_at(pts)
    expected_rows = np.arange(ny * nx)
    assert np.array_equal(rows, expected_rows)

    sampled = bm.sample(pts, "facies").astype(np.int64).reshape(ny, nx)
    assert np.array_equal(sampled, ti)

    assert np.allclose(bm.x.reshape(ny, nx), xs + 0.5)
    assert np.allclose(bm.y.reshape(ny, nx), ys + 0.5)


# ---------------------------------------------------------------------------
# 2. Well conditioning (100% honored at [y - 1, x - 1]), binary output, shape
# ---------------------------------------------------------------------------
def test_snesim_honors_all_50_wells_binary_and_exact_shape() -> None:
    ti = _load_strebelle()
    raw = np.loadtxt(SAMPLES50_PATH, skiprows=6, ndmin=2)
    x_idx = raw[:, 0].astype(int) - 1
    y_idx = raw[:, 1].astype(int) - 1
    well_facies = raw[:, 3].astype(int)

    well_data = run_snesim.wells(str(SAMPLES50_PATH))
    grid = bt.BlockModel((0, 0), (1, 1), (run_snesim.NX, run_snesim.NX))

    n = 4
    reals = run_snesim.simulate(ti, n=n, seed=69096, well_data=well_data, grid=grid)

    assert reals.shape == (n, 150, 150)
    assert set(np.unique(reals)).issubset({0, 1})
    for k in range(n):
        assert np.array_equal(reals[k, y_idx, x_idx], well_facies)


# ---------------------------------------------------------------------------
# 3. Seed determinism: same seed bit-exact, different seeds distinct
# ---------------------------------------------------------------------------
def test_snesim_seed_determinism() -> None:
    ti = _load_strebelle()
    well_data = run_snesim.wells(str(SAMPLES50_PATH))
    grid = bt.BlockModel((0, 0), (1, 1), (run_snesim.NX, run_snesim.NX))

    a = run_snesim.simulate(ti, n=2, seed=4242, well_data=well_data, grid=grid)
    b = run_snesim.simulate(ti, n=2, seed=4242, well_data=well_data, grid=grid)
    c = run_snesim.simulate(ti, n=2, seed=4243, well_data=well_data, grid=grid)

    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# ---------------------------------------------------------------------------
# 4. ThreadPoolExecutor parallel catalog simulation == sequential bit-exact
# ---------------------------------------------------------------------------
def test_snesim_threadpool_matches_sequential_bit_exact() -> None:
    ti = _load_strebelle()
    # 4 distinct TIs (identity, horizontal flip, vertical flip, 180-deg rotation)
    catalog = np.stack([ti, ti[:, ::-1].copy(), ti[::-1, :].copy(), ti[::-1, ::-1].copy()])
    well_data = run_snesim.wells(str(SAMPLES50_PATH))
    grid = bt.BlockModel((0, 0), (1, 1), (run_snesim.NX, run_snesim.NX))
    base_seed = 777

    seq = np.stack(
        [run_snesim.simulate(t, 1, base_seed + i, well_data, grid)[0] for i, t in enumerate(catalog)]
    )
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        par = np.stack(
            list(
                ex.map(
                    lambda item: run_snesim.simulate(item[1], 1, base_seed + item[0], well_data, grid)[0],
                    enumerate(catalog),
                )
            )
        )

    assert par.shape == (4, 150, 150)
    assert set(np.unique(par)).issubset({0, 1})
    assert np.array_equal(seq, par)
