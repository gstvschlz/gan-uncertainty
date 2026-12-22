"""Sanity check (`mise run check`): compile sources, then validate the TI catalog."""

import compileall, math, sys
from pathlib import Path
import numpy as np
from PIL import Image

REFERENCE, CATALOG = "src/snesim/data/strebelle.png", Path("outputs/catalog.npy")
if not all(compileall.compile_dir(d, quiet=1) for d in ("src", "scripts")):
    sys.exit(1)

with Image.open(REFERENCE) as img:
    ref = (np.asarray(img.convert("L")) > 127).astype(np.uint8)
ref_p = float(ref.mean())
s = np.pad(ref.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
windows = (s[128:, 128:] - s[:-128, 128:] - s[128:, :-128] + s[:-128, :-128]) / (128 * 128)
tol = math.ceil((max_dev := float(np.abs(windows - ref_p).max())) * 100) / 100
print(f"reference sand proportion {ref_p:.4f}; 128x128 windows {windows.min():.3f}-{windows.max():.3f} (max deviation {max_dev:.3f} -> tolerance {tol})")

if not CATALOG.exists():
    print(f"SKIP catalog checks: {CATALOG} not found (run `mise run sample`).")
    sys.exit(0)

catalog = np.load(CATALOG)
assert len(catalog) > 0 and catalog.ndim == 3 and catalog.shape[1:] == ref.shape, f"bad shape {catalog.shape}"
assert bool((catalog <= 1).all() if catalog.dtype.kind == "u" else ((catalog == 0) | (catalog == 1)).all()), "catalog is not binary"
props = catalog.mean(axis=(1, 2))
print(f"catalog {catalog.shape}: mean sand proportion {props.mean():.4f} (min {props.min():.4f}, max {props.max():.4f})")
assert abs(props.mean() - ref_p) <= tol, f"catalog mean off reference by more than {tol}"
print("OK")
