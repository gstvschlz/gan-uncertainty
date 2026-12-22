"""Regression & property-based tests for every fixed historical bug (H-01..H-29) and latent bug (L-01..L-17)."""

from __future__ import annotations

import ast
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays as np_arrays
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "src" / "generative_model", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import figures  # noqa: E402
import gan  # noqa: E402
import gifs  # noqa: E402
import run_snesim  # noqa: E402
import sampling  # noqa: E402
from arch.models import SCALE, CriticModel, GeneratorModel  # noqa: E402

STREBELLE_PATH = ROOT / "src" / "snesim" / "data" / "strebelle.png"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _project_py_files() -> list[Path]:
    return sorted(
        p
        for folder in (ROOT / "src", ROOT / "scripts")
        for p in folder.rglob("*.py")
        if "__pycache__" not in p.parts
    )


# ---------------------------------------------------------------------------
# H-01: Inference leaves requires_grad=False and all p.grad is None
# ---------------------------------------------------------------------------
@settings(max_examples=12, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=3),
    size=st.integers(min_value=8, max_value=32),
)
def test_h01_generate_inference_has_no_grad(batch: int, size: int) -> None:
    gen = GeneratorModel(z_ch=8, dims=(8, 8, 8, 8, 8)).eval()
    for p in gen.parameters():
        p.requires_grad_(True)
        p.grad = None
    z = torch.randn(batch, 8, 1, 1, requires_grad=True)

    out_t = sampling.generate(gen, z, size=size, as_tensor=True)
    assert out_t.requires_grad is False
    assert out_t.grad_fn is None
    assert all(p.grad is None for p in gen.parameters())

    out_np = sampling.generate(gen, z, size=size, as_tensor=False)
    assert isinstance(out_np, np.ndarray)
    assert all(p.grad is None for p in gen.parameters())


# ---------------------------------------------------------------------------
# H-02: No `except A or B:` (ast.BoolOp) anywhere in src/ or scripts/
# ---------------------------------------------------------------------------
def test_h02_no_boolop_in_except_handlers() -> None:
    py_files = _project_py_files()
    assert len(py_files) > 0
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                assert not any(isinstance(sub, ast.BoolOp) for sub in ast.walk(node.type)), (
                    f"BoolOp found in ExceptHandler in {path}:{node.lineno}"
                )


# ---------------------------------------------------------------------------
# H-03 & L-09: crops, diff_augment, gradient_penalty preserve input device
# ---------------------------------------------------------------------------
@settings(max_examples=15, deadline=None)
@given(
    dev_name=st.sampled_from(DEVICES),
    batch=st.integers(min_value=1, max_value=4),
    size=st.sampled_from([16, 32]),
)
def test_h03_l09_device_preservation(dev_name: str, batch: int, size: int) -> None:
    dev = torch.device(dev_name)
    ti = torch.randint(0, 2, (48, 48), device=dev, dtype=torch.float32) * 2 - 1
    c = gan.crops(ti, batch, size)
    assert c.device.type == dev.type
    assert c.shape == (batch, 1, size, size)

    aug = gan.diff_augment(c)
    assert aug.device.type == dev.type
    assert aug.shape == c.shape

    critic = CriticModel(dims=(4, 4)).to(dev)
    fake = torch.randn_like(c)
    gp = gan.gradient_penalty(critic, c, fake)
    assert gp.device.type == dev.type
    assert torch.isfinite(gp)


# ---------------------------------------------------------------------------
# H-04: gan.CONFIG_FILE resolves parameters.yaml relative to __file__
# ---------------------------------------------------------------------------
def test_h04_config_file_independent_of_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert gan.CONFIG_FILE.is_file()
    assert gan.CONFIG_FILE.name == "parameters.yaml"
    cfg = yaml.safe_load(gan.CONFIG_FILE.read_text(encoding="utf-8"))
    assert "latent_channels" in cfg and "crop" in cfg


# ---------------------------------------------------------------------------
# H-05: calculate_uncertainty works for arbitrary N in [1, 50]
# ---------------------------------------------------------------------------
@settings(max_examples=50, deadline=None)
@given(
    arr=st.tuples(
        st.integers(1, 50), st.integers(1, 16), st.integers(1, 16)
    ).flatmap(lambda shape: np_arrays(np.uint8, shape, elements=st.integers(0, 1)))
)
def test_h05_calculate_uncertainty_properties(arr: np.ndarray) -> None:
    u = figures.calculate_uncertainty(arr)
    p = arr.astype(np.float64).mean(axis=0)
    expected = np.minimum(p, 1.0 - p)

    assert u.shape == arr.shape[1:]
    assert np.all(u >= 0.0) and np.all(u <= 0.5)
    assert np.allclose(u, expected, atol=1e-12)

    dup = np.concatenate([arr, arr], axis=0)
    assert np.allclose(figures.calculate_uncertainty(dup), u, atol=1e-12)


# ---------------------------------------------------------------------------
# H-06 & H-27: Fully convolutional GeneratorModel & exact 250x250 sampling
# ---------------------------------------------------------------------------
@settings(max_examples=15, deadline=None)
@given(
    z_ch=st.sampled_from([8, 16, 32, 64]),
    batch=st.integers(1, 3),
    h=st.integers(1, 3),
    w=st.integers(1, 3),
)
def test_h06_h27_fully_conv_generator_shapes(z_ch: int, batch: int, h: int, w: int) -> None:
    gen = GeneratorModel(z_ch=z_ch, dims=(8, 8, 8, 8, 8)).eval()
    for mod in gen.modules():
        assert not isinstance(mod, (nn.Linear, nn.ConvTranspose2d))

    with torch.inference_mode():
        out = gen(torch.randn(batch, z_ch, h, w))
    assert out.shape == (batch, 1, SCALE * h, SCALE * w)


@pytest.mark.parametrize("z_ch", [8, 16, 32, 64])
def test_h06_h27_generate_250x250_binary_uint8(z_ch: int) -> None:
    gen = GeneratorModel(z_ch=z_ch, dims=(8, 8, 8, 8, 8)).to(sampling.DEVICE).eval()
    z = sampling.latents(2, z_ch, 250)
    out = sampling.generate(gen, z, 250)
    assert out.shape == (2, 250, 250)
    assert out.dtype == np.uint8
    assert set(np.unique(out)).issubset({0, 1})


# ---------------------------------------------------------------------------
# H-07: Every .py file in src/ and scripts/ parses via ast.parse and compiles
# ---------------------------------------------------------------------------
def test_h07_all_python_sources_parse_and_compile() -> None:
    files = _project_py_files()
    assert len(files) >= 8
    for path in files:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))
        compile(src, str(path), "exec")


# ---------------------------------------------------------------------------
# H-08: sampling.DEVICE has valid ordinal
# ---------------------------------------------------------------------------
def test_h08_device_ordinal_valid() -> None:
    if sampling.DEVICE.type == "cuda":
        assert torch.cuda.is_available()
        idx = 0 if sampling.DEVICE.index is None else sampling.DEVICE.index
        assert 0 <= idx < torch.cuda.device_count()
    else:
        assert sampling.DEVICE.type == "cpu"


# ---------------------------------------------------------------------------
# H-09 & L-07 & L-08: Legacy src/helper/plot.py deleted; load_samples clean
# ---------------------------------------------------------------------------
def test_h09_l07_l08_legacy_deleted_and_load_samples() -> None:
    assert not (ROOT / "src" / "helper" / "plot.py").exists()
    ref_ti, samples = figures.load_samples(ROOT / "src" / "snesim" / "data")
    assert ref_ti.shape == (150, 150)
    assert samples.shape == (50, 4)
    assert set(np.unique(ref_ti)).issubset({0.0, 1.0})
    assert set(np.unique(samples[:, 3])).issubset({0.0, 1.0})


# ---------------------------------------------------------------------------
# H-10, H-21 & H-12: gan.train updates G, saves ckpt & Step 1.jpg, reuses
# z_fixed across steps, and saves clean state_dict keys (no `module.`)
# ---------------------------------------------------------------------------
def test_h10_h12_h21_train_step_updates_saves_reuses_z_fixed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    captured: dict = {"init_params": None, "trained_G": None, "z_fixed_calls": []}

    class SpyGenerator(GeneratorModel):
        def __init__(self, z_ch: int = 64):
            super().__init__(z_ch=z_ch, dims=(8, 8, 8, 8, 8))
            if captured["init_params"] is None:
                captured["init_params"] = [p.detach().cpu().clone() for p in self.parameters()]
                captured["trained_G"] = self

        def forward(self, z):
            if z.shape[0] == 100:
                captured["z_fixed_calls"].append(z.detach().cpu().clone())
            return super().forward(z)

    class SmallCritic(CriticModel):
        def __init__(self):
            super().__init__(dims=(8, 8, 8, 8, 8))

    monkeypatch.setattr(gan, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(sampling, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(gan, "GeneratorModel", SpyGenerator)
    monkeypatch.setattr(gan, "CriticModel", SmallCritic)

    orig_score = gan.score
    monkeypatch.setattr(gan, "score", lambda g, r, rv, n=32: orig_score(g, r, rv, n=4))

    ckpt_dir = tmp_path / "checkpoints"
    prog_dir = tmp_path / "progress"
    torch.manual_seed(123)
    gan.train(
        {
            "training_image": str(STREBELLE_PATH),
            "checkpoint": str(ckpt_dir),
            "sample_images": str(prog_dir),
            "latent_channels": 8,
            "crop": 32,
            "batch_size": 2,
            "learning_rate": 1e-3,
            "betas": [0.0, 0.9],
            "n_critic": 1,
            "gp_weight": 10.0,
            "ema_decay": 0.5,
            "steps": 2,
            "eval_every": 1,
        }
    )

    # H-10: G parameters actually updated
    after_params = [p.detach().cpu() for p in captured["trained_G"].parameters()]
    assert not all(torch.equal(a, b) for a, b in zip(captured["init_params"], after_params))

    # H-10: checkpoint and progress images written
    ckpt_file = ckpt_dir / "generator.ckpt"
    assert ckpt_file.is_file()
    assert (prog_dir / "Step 1.jpg").is_file()
    assert (prog_dir / "Step 2.jpg").is_file()

    # H-21: exact same z_fixed reused across step 1 and step 2
    assert len(captured["z_fixed_calls"]) == 2
    assert torch.equal(captured["z_fixed_calls"][0], captured["z_fixed_calls"][1])

    # H-12: checkpoint state_dict keys match GeneratorModel directly (no `module.` prefix)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    sd_keys = set(ckpt["Generator"].keys())
    expected_keys = set(GeneratorModel(z_ch=ckpt["z_ch"], dims=(8, 8, 8, 8, 8)).state_dict().keys())
    assert sd_keys == expected_keys
    assert not any(k.startswith("module.") for k in sd_keys)


# ---------------------------------------------------------------------------
# H-11 & L-13: load_ti honors path, raises FileNotFoundError; train validates crop
# ---------------------------------------------------------------------------
@settings(max_examples=15, deadline=None)
@given(
    img1=np_arrays(np.uint8, (16, 16), elements=st.integers(0, 1)),
    img2=np_arrays(np.uint8, (16, 16), elements=st.integers(0, 1)),
)
def test_h11_load_ti_distinct_paths(tmp_path_factory: pytest.TempPathFactory, img1: np.ndarray, img2: np.ndarray) -> None:
    if np.array_equal(img1, img2):
        img2 = 1 - img2
    d = tmp_path_factory.mktemp("ti")
    p1, p2 = d / "a.png", d / "b.png"
    Image.fromarray(img1 * 255).save(p1)
    Image.fromarray(img2 * 255).save(p2)

    t1, t2 = gan.load_ti(str(p1)), gan.load_ti(str(p2))
    assert not torch.equal(t1, t2)
    assert set(t1.unique().tolist()).issubset({-1.0, 1.0})
    assert torch.equal(t1.cpu(), torch.tensor(img1, dtype=torch.float32) * 2 - 1)


def test_h11_load_ti_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        gan.load_ti(str(tmp_path / "does_not_exist.png"))


@settings(max_examples=20, deadline=None)
@given(crop=st.integers(min_value=1, max_value=255).filter(lambda c: c % SCALE != 0))
def test_l13_train_rejects_non_multiple_crop(crop: int) -> None:
    with pytest.raises(ValueError, match="crop"):
        gan.train({"crop": crop, "batch_size": 2, "n_critic": 1})


def test_l13_train_rejects_non_positive_n_critic_and_invalid_crop_size() -> None:
    with pytest.raises(ValueError):
        gan.train({"crop": 64, "batch_size": 2, "n_critic": 0})
    ti = torch.ones((16, 16))
    with pytest.raises(ValueError):
        gan.crops(ti, 2, 0)
    with pytest.raises(ValueError):
        gan.crops(ti, 2, 17)


# ---------------------------------------------------------------------------
# H-13, L-02, L-03: figures.proportions_pct for arbitrary N >= 1 and (H, W)
# ---------------------------------------------------------------------------
@settings(max_examples=50, deadline=None)
@given(
    arr=st.tuples(
        st.integers(1, 30), st.integers(1, 20), st.integers(1, 20)
    ).flatmap(lambda shape: np_arrays(np.uint8, shape, elements=st.integers(0, 1)))
)
def test_h13_l02_l03_proportions_pct(arr: np.ndarray) -> None:
    sand, shale = figures.proportions_pct(arr)
    assert len(sand) == len(arr)
    assert len(shale) == len(arr)
    assert np.allclose(sand + shale, 100.0, atol=1e-12)
    assert np.isclose(sand[0], arr[0].mean() * 100.0, atol=1e-12)
    assert np.allclose(sand, arr.mean(axis=(1, 2)) * 100.0, atol=1e-12)


# ---------------------------------------------------------------------------
# H-14 & H-18: Nested checkpoint save/reload (weights_only=True) + CPU map_location
# ---------------------------------------------------------------------------
def test_h14_h18_nested_checkpoint_and_cpu_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    src_dev = sampling.DEVICE
    gen = GeneratorModel(z_ch=16).to(src_dev).eval()
    rel_path = Path("nested") / "deep" / "sub" / "generator.ckpt"
    rel_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 1, "score": 0.1, "z_ch": 16, "Generator": gen.state_dict()}, rel_path)

    # H-14: reload onto current DEVICE
    reloaded = sampling.load_generator(str(rel_path))
    assert reloaded.z_ch == 16
    assert reloaded.training is False
    for p1, p2 in zip(gen.parameters(), reloaded.parameters()):
        assert torch.equal(p1.cpu(), p2.cpu())

    # H-18: force CPU map_location even if saved from CUDA
    monkeypatch.setattr(sampling, "DEVICE", torch.device("cpu"))
    cpu_gen = sampling.load_generator(str(rel_path))
    assert all(p.device.type == "cpu" for p in cpu_gen.parameters())
    for p1, p2 in zip(gen.parameters(), cpu_gen.parameters()):
        assert torch.equal(p1.cpu(), p2)


# ---------------------------------------------------------------------------
# H-15: generate binarizes strictly at 0 (middle of tanh)
# ---------------------------------------------------------------------------
class _ConstGen(nn.Module):
    def __init__(self, val: float) -> None:
        super().__init__()
        self.register_buffer("val", torch.tensor(val, dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.full((z.shape[0], 1, 16, 16), float(self.val.item()), device=z.device, dtype=torch.float32)


@settings(max_examples=30, deadline=None)
@given(v=st.one_of(st.sampled_from([-0.25, -0.1, 0.0, 0.1, 0.25]), st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False, width=32)))
def test_h15_generate_binarizes_strictly_at_zero(v: float) -> None:
    gen = _ConstGen(v)
    out = sampling.generate(gen, torch.zeros(2, 4, 1, 1), size=8)
    expected = 1 if v > 0.0 else 0
    assert out.dtype == np.uint8
    assert np.all(out == expected)


def test_h15_negating_output_flips_all_nonzero_pixels() -> None:
    rng = torch.Generator().manual_seed(7)
    field = torch.randn(3, 1, 16, 16, generator=rng)
    field[field == 0] = 0.1

    class _FixedGen(nn.Module):
        def __init__(self, f: torch.Tensor) -> None:
            super().__init__()
            self.f = f

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.f[: z.shape[0]].to(z.device)

    pos = sampling.generate(_FixedGen(field), torch.zeros(3, 1, 1, 1), size=12)
    neg = sampling.generate(_FixedGen(-field), torch.zeros(3, 1, 1, 1), size=12)
    assert np.array_equal(neg, 1 - pos)


# ---------------------------------------------------------------------------
# H-16 & H-17: generate never drops samples; gifs.tile symmetric under ~a
# ---------------------------------------------------------------------------
@settings(max_examples=12, deadline=None)
@given(n=st.integers(min_value=1, max_value=10))
def test_h16_generate_never_drops_samples(n: int) -> None:
    gen = GeneratorModel(z_ch=8, dims=(8, 8, 8, 8, 8)).eval()
    z = torch.randn(n, 8, 1, 1)
    out = sampling.generate(gen, z, size=16)
    assert len(out) == n
    assert out.shape == (n, 16, 16)


@settings(max_examples=40, deadline=None)
@given(
    a=st.integers(min_value=8, max_value=40).flatmap(
        lambda s: np_arrays(np.bool_, (s, s), elements=st.booleans())
    ),
    size=st.integers(min_value=8, max_value=48),
)
def test_h17_gifs_tile_symmetry_under_inversion(a: np.ndarray, size: int) -> None:
    t_pos = gifs.tile(a, size)
    t_neg = gifs.tile(~a, size)
    assert t_pos.shape == (size, size) and t_pos.dtype == np.bool_

    # Compute raw resampled values to exclude exact 50/50 tie boundary (127/128)
    res = Image.Resampling.BOX if size < a.shape[0] else Image.Resampling.BILINEAR
    raw_pos = np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((size, size), res))
    non_tie = (raw_pos != 127) & (raw_pos != 128)
    assert np.array_equal(t_neg[non_tie], ~t_pos[non_tie])

    # Constant arrays preserve exact proportion
    assert gifs.tile(np.ones_like(a), size).all()
    assert not gifs.tile(np.zeros_like(a), size).any()


# ---------------------------------------------------------------------------
# H-19: Zero legacy snesim.exe / gan.par / cv2 / skimage; boitata.SNESIM only
# ---------------------------------------------------------------------------
def test_h19_no_legacy_deps_and_boitata_snesim_used() -> None:
    forbidden_tokens = ("snesim.exe", "gan.par")
    forbidden_imports = {"cv2", "skimage"}
    for path in _project_py_files():
        text = path.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden token {tok!r} in {path}"
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports

    snesim_src = (ROOT / "scripts" / "run_snesim.py").read_text(encoding="utf-8")
    assert "boitata" in snesim_src and "SNESIM" in snesim_src


# ---------------------------------------------------------------------------
# H-20, H-22, H-28, L-04, L-05, L-06, L-17: figures.py full verification
# ---------------------------------------------------------------------------
def test_h20_h22_h28_l04_l05_l06_l17_figures_suite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert plt.rcParams["text.usetex"] is False

    rng = np.random.default_rng(42)
    n = 6
    snesim_arr = rng.integers(0, 2, size=(n, 150, 150), dtype=np.uint8)
    gan_arr = rng.integers(0, 2, size=(n, 150, 150), dtype=np.uint8)
    # Give gan_arr slightly different spread so MDS centroid means differ cleanly
    gan_arr[0] = 0
    gan_arr[1] = 1
    snesim_p, gan_p = tmp_path / "snesim.npy", tmp_path / "gan.npy"
    np.save(snesim_p, snesim_arr)
    np.save(gan_p, gan_arr)

    inspected: dict[str, dict] = {}
    orig_save = figures._save
    orig_joint_mds = figures.joint_mds

    def spy_joint_mds(s, g, random_state: int = 0):
        res = orig_joint_mds(s, g, random_state=random_state)
        inspected["mds_emb"] = res
        return res

    def spy_save(fig, path: Path) -> None:
        name = path.name
        if name == "strebelle_ti.pdf":
            cax = fig.axes[-1]
            assert cax.get_ylabel() == "Facies"
            inspected["cb_labels"] = [t.get_text() for t in cax.get_yticklabels()]
            quad = next(c for c in cax.collections if isinstance(c, matplotlib.collections.QuadMesh))
            inspected["cb_colors"] = (quad.to_rgba(0), quad.to_rgba(1))
        elif name in ("etype.pdf", "std_plot.pdf", "uncertainty.pdf"):
            clims = [ax.images[0].get_clim() for ax in fig.axes[:2]]
            inspected[f"clims_{name}"] = clims
        elif name == "mds_distance.pdf":
            ax = fig.axes[0]
            inspected["mds_dist_texts"] = [(t.get_position()[0], t.get_text()) for t in ax.texts]
            inspected["mds_dist_xticks"] = [t.get_text() for t in ax.get_xticklabels()]
        elif name == "mds3d.pdf":
            ax3d = fig.axes[0]
            inspected["mds3d_labels"] = (ax3d.get_xlabel(), ax3d.get_ylabel(), ax3d.get_zlabel())
        orig_save(fig, path)

    monkeypatch.setattr(figures, "_save", spy_save)
    monkeypatch.setattr(figures, "joint_mds", spy_joint_mds)

    plt.close("all")
    out_dir = tmp_path / "figs"
    figures.main(
        snesim_path=snesim_p,
        gan_path=gan_p,
        data_dir=ROOT / "src" / "snesim" / "data",
        out_dir=out_dir,
        seed=69096,
    )

    # Zero open figures leaked (L-17)
    assert plt.get_fignums() == []

    # All 12 PDFs generated cleanly
    expected_pdfs = {
        "strebelle_ti.pdf",
        "sample_map.pdf",
        "snesim_grid.pdf",
        "gan_grid.pdf",
        "etype.pdf",
        "std_plot.pdf",
        "uncertainty.pdf",
        "absolute_diff.pdf",
        "uncertainty_histogram.pdf",
        "proportions.pdf",
        "mds_distance.pdf",
        "mds3d.pdf",
    }
    produced = {p.name for p in out_dir.glob("*.pdf")}
    assert produced == expected_pdfs
    for name in expected_pdfs:
        raw = (out_dir / name).read_bytes()
        assert raw.startswith(b"%PDF") and len(raw) > 500

    # Categorical colorbar maps 0 -> black ("Shale") and 1 -> white ("Sandstone")
    assert inspected["cb_labels"] == ["Shale", "Sandstone"]
    assert np.allclose(inspected["cb_colors"][0][:3], (0.0, 0.0, 0.0))
    assert np.allclose(inspected["cb_colors"][1][:3], (1.0, 1.0, 1.0))

    # Shared colorbars have identical clim (L-05)
    for name in ("etype.pdf", "std_plot.pdf", "uncertainty.pdf"):
        c0, c1 = inspected[f"clims_{name}"]
        assert c0 == c1

    # mds_distance: no "%" suffix and exact label-to-mean pairing (H-28, L-06)
    s_emb, g_emb = inspected["mds_emb"]
    d0 = float(np.linalg.norm(s_emb - s_emb.mean(axis=0), axis=1).mean())
    d1 = float(np.linalg.norm(g_emb - g_emb.mean(axis=0), axis=1).mean())
    texts = inspected["mds_dist_texts"]
    assert len(texts) == 2
    assert all("%" not in txt for _, txt in texts)
    assert inspected["mds_dist_xticks"] == ["Sliding Windows Only", "GANs"]
    assert texts[0][1] == f"{d0:.2f}"
    assert texts[1][1] == f"{d1:.2f}"

    # mds3d xlabel is "X dimension"
    assert inspected["mds3d_labels"] == ("X dimension", "Y dimension", "Z dimension")


def test_l04_joint_mds_shared_frame_identical_and_permuted() -> None:
    rng = np.random.default_rng(123)
    ens = rng.integers(0, 2, size=(6, 20, 20), dtype=np.uint8)
    e1, e2 = figures.joint_mds(ens, ens)
    assert e1.shape == (6, 3) and e2.shape == (6, 3)
    assert np.allclose(e1, e2, atol=1e-4)

    perm = np.array([4, 1, 5, 0, 3, 2])
    p1, p2 = figures.joint_mds(ens, ens[perm])
    assert np.allclose(p1[perm], p2, atol=1e-4)
    assert np.allclose(p1.mean(axis=0), p2.mean(axis=0), atol=1e-4)


def test_h22_categorical_cb_direct_color_mapping() -> None:
    fig, ax = plt.subplots()
    figures._categorical_cb(ax)
    cax = fig.axes[-1]
    quad = next(c for c in cax.collections if isinstance(c, matplotlib.collections.QuadMesh))
    assert [t.get_text() for t in cax.get_yticklabels()] == ["Shale", "Sandstone"]
    assert np.allclose(quad.to_rgba(0)[:3], (0.0, 0.0, 0.0))
    assert np.allclose(quad.to_rgba(1)[:3], (1.0, 1.0, 1.0))
    plt.close(fig)


# ---------------------------------------------------------------------------
# H-23: scripts/check.py catalog validation rules
# ---------------------------------------------------------------------------
def _prepare_check_env(tmp_path: Path, catalog: np.ndarray) -> None:
    (tmp_path / "src" / "snesim" / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(STREBELLE_PATH, tmp_path / "src" / "snesim" / "data" / "strebelle.png")
    np.save(tmp_path / "outputs" / "catalog.npy", catalog)


def test_h23_check_py_passes_when_mean_within_tol_even_if_individuals_deviate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with Image.open(STREBELLE_PATH) as img:
        ref = (np.asarray(img.convert("L")) > 127).astype(np.uint8)
    ref_p = float(ref.mean())  # ~0.2674
    # TI 0 is all 0 (deviates by ~0.267 > 2*tol); TI 1 has ~2*ref_p sand (deviates by ~0.267 > 2*tol)
    ti0 = np.zeros_like(ref)
    ti1 = np.zeros(ref.size, dtype=np.uint8)
    ti1[: round(2 * ref_p * ref.size)] = 1
    ti1 = ti1.reshape(ref.shape)
    cat = np.stack([ti0, ti1])
    assert abs(ti0.mean() - ref_p) > 0.20 and abs(ti1.mean() - ref_p) > 0.20

    _prepare_check_env(tmp_path, cat)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(ROOT / "scripts" / "check.py"))


@pytest.mark.parametrize(
    "bad_catalog",
    [
        np.ones((2, 250, 250), dtype=np.uint8),  # mean exceeds tol
        np.empty((0, 250, 250), dtype=np.uint8),  # empty catalog
        np.full((2, 250, 250), 2, dtype=np.uint8),  # non-binary
    ],
)
def test_h23_check_py_rejects_bad_catalogs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_catalog: np.ndarray
) -> None:
    _prepare_check_env(tmp_path, bad_catalog)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AssertionError):
        runpy.run_path(str(ROOT / "scripts" / "check.py"))


# ---------------------------------------------------------------------------
# H-24: gradient_penalty on linear critic f(x) = (w * x).sum() of norm c
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(
    c=st.one_of(
        st.sampled_from([0.0, 1.0, 2.5]),
        st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
)
def test_h24_gradient_penalty_linear_critic_exact_and_finite(c: float) -> None:
    class _LinearCritic(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            u = torch.randn(1, 1, 8, 8)
            u = u / u.norm()
            self.w = nn.Parameter(u * scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (self.w * x).sum(dim=(1, 2, 3))

    critic = _LinearCritic(c)
    real = torch.randn(4, 1, 8, 8)
    fake = torch.randn(4, 1, 8, 8)
    gp = gan.gradient_penalty(critic, real, fake)
    expected = (c - 1.0) ** 2
    assert torch.isclose(gp, torch.tensor(expected, dtype=torch.float32), atol=1e-4, rtol=1e-4)

    gp.backward()
    assert critic.w.grad is not None
    assert torch.isfinite(critic.w.grad).all()


# ---------------------------------------------------------------------------
# H-25: No gradient leak between critic step and generator step
# ---------------------------------------------------------------------------
def test_h25_no_gradient_leak_between_critic_and_generator() -> None:
    G = GeneratorModel(z_ch=8, dims=(8, 8, 8, 8, 8))
    D = CriticModel(dims=(8, 8, 8, 8, 8))
    G_opt = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.0, 0.9))
    D_opt = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.0, 0.9))
    real = torch.randn(2, 1, 32, 32)
    z = torch.randn(2, 8, 1, 1)

    # Critic step must leave G.parameters().grad as None and G weights unchanged
    g_before = [p.detach().clone() for p in G.parameters()]
    D.requires_grad_(True)
    with torch.no_grad():
        fake = G(z).float()
    scores = D(torch.cat([real, fake]))
    em = scores[:2].mean() - scores[2:].mean()
    gp = gan.gradient_penalty(D, real, fake)
    D_opt.zero_grad(set_to_none=True)
    (-em + 10.0 * gp).backward()
    D_opt.step()
    assert all(p.grad is None for p in G.parameters())
    assert all(torch.equal(a, b) for a, b in zip(g_before, G.parameters()))

    # Generator step must leave D.parameters().grad as None and D weights bit-identical
    D_opt.zero_grad(set_to_none=True)
    d_before = [p.detach().clone() for p in D.parameters()]
    D.requires_grad_(False)
    g_loss = -D(G(z).float()).mean()
    G_opt.zero_grad(set_to_none=True)
    g_loss.backward()
    G_opt.step()
    assert all(p.grad is None for p in D.parameters())
    assert all(torch.equal(a, b) for a, b in zip(d_before, D.parameters()))


# ---------------------------------------------------------------------------
# H-26: parameters.yaml WGAN-GP hyperparameter invariants
# ---------------------------------------------------------------------------
def test_h26_parameters_yaml_invariants() -> None:
    cfg = yaml.safe_load((ROOT / "src" / "generative_model" / "parameters.yaml").read_text(encoding="utf-8"))
    assert cfg["betas"] == [0.0, 0.9]
    assert 0.0 < cfg["learning_rate"] <= 1e-4
    assert cfg["n_critic"] >= 1
    assert cfg["crop"] % SCALE == 0


# ---------------------------------------------------------------------------
# H-29: environment.yml valid YAML, no `#` in dependency strings, boitata==0.5.0
# ---------------------------------------------------------------------------
def test_h29_environment_yml_valid_and_pinned() -> None:
    env = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
    assert isinstance(env, dict) and "dependencies" in env
    pip_deps: list[str] = []
    for item in env["dependencies"]:
        if isinstance(item, str):
            assert "#" not in item, f"Inline comment leaked into dep: {item!r}"
        elif isinstance(item, dict) and "pip" in item:
            for dep in item["pip"]:
                assert "#" not in dep, f"Inline comment leaked into pip dep: {dep!r}"
                pip_deps.append(dep)
    assert "boitata==0.5.0" in pip_deps


# ---------------------------------------------------------------------------
# L-01 & L-14: gifs.slerp, timing, hist_strip(ymax=0), realizations unequal len
# ---------------------------------------------------------------------------
@settings(max_examples=40, deadline=None)
@given(
    a_list=st.lists(st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=12),
    b_list=st.lists(st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=12),
    t=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_l01_slerp_properties(a_list: list[float], b_list: list[float], t: float) -> None:
    n = min(len(a_list), len(b_list))
    a = torch.tensor(a_list[:n], dtype=torch.float64)
    b = torch.tensor(b_list[:n], dtype=torch.float64)

    res = gifs.slerp(a, b, t)
    assert torch.isfinite(res).all()
    assert torch.allclose(gifs.slerp(a, b, 0.0), a, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gifs.slerp(a, b, 1.0), b, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gifs.slerp(a, a, t), a, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_l01_slerp_degenerate_cases(t: float) -> None:
    a = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float64)
    zero = torch.zeros_like(a)
    for x, y in [(a, a), (a, -a), (zero, a), (a, zero), (zero, zero), (a, a + 1e-8)]:
        out = gifs.slerp(x, y, t)
        assert torch.isfinite(out).all()


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(-5, 50),
    step=st.integers(10, 500),
    hold=st.integers(10, 2000),
)
def test_l14_gifs_timing_length(n: int, step: int, hold: int) -> None:
    durs = gifs.timing(n, step, hold)
    assert len(durs) == max(n, 0)
    if n > 0:
        assert durs[-1] == hold
        assert all(d == step for d in durs[:-1])


def test_l14_hist_strip_zero_ymax_and_realizations_unequal_lengths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    strip = gifs.hist_strip(np.array([0.2, 0.3]), 0.0, 1.0, 16, ymax=0)
    assert strip.shape == (gifs.HIST_H + 1, gifs.T)
    assert strip.dtype == np.uint8

    # Unequal lengths: len(prop) < len(base)
    (tmp_path / "outputs" / "snesim").mkdir(parents=True)
    (tmp_path / "outputs" / "gan").mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.save(tmp_path / "outputs" / "snesim" / "snesim.npy", rng.integers(0, 2, (5, 32, 32), dtype=np.uint8))
    np.save(tmp_path / "outputs" / "gan" / "gan.npy", rng.integers(0, 2, (3, 32, 32), dtype=np.uint8))
    monkeypatch.setattr(gifs, "ROOT", tmp_path)

    out_dir = tmp_path / "out"
    gifs.realizations(SimpleNamespace(frames=10), out_dir)
    out_gif = out_dir / "realizations.gif"
    assert out_gif.is_file()
    with Image.open(out_gif) as im:
        assert im.n_frames == 3


# ---------------------------------------------------------------------------
# L-10: diff_augment arbitrary (B, C, H, W), cutout size, finite gradients
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(
    b=st.integers(1, 3),
    c=st.integers(1, 4),
    h=st.integers(8, 40),
    w=st.integers(8, 40),
)
def test_l10_diff_augment_shape_cutout_and_grads(b: int, c: int, h: int, w: int) -> None:
    x = torch.ones((b, c, h, w), dtype=torch.float32, requires_grad=True)
    y = gan.diff_augment(x)
    assert y.shape == (b, c, h, w)
    assert y.device == x.device

    ch, cw = h // 2, w // 2
    # Every sample must contain at least one zeroed ch x cw cutout block shared across all channels
    for i in range(b):
        zero_mask = (y[i] == 0).all(dim=0).to(torch.int64)
        assert int(zero_mask.sum().item()) >= ch * cw
        s = torch.nn.functional.pad(zero_mask, (1, 0, 1, 0)).cumsum(0).cumsum(1)
        block_sums = s[ch:, cw:] - s[:-ch, cw:] - s[ch:, :-cw] + s[:-ch, :-cw]
        assert int(block_sums.max().item()) == ch * cw

    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------
# L-11: sampling.generate bounds checks & empty batch
# ---------------------------------------------------------------------------
def test_l11_generate_rejects_oversize_and_handles_empty_z() -> None:
    gen = GeneratorModel(z_ch=8, dims=(8, 8, 8, 8, 8)).eval()
    # 1x1 latent -> 32x32 output; requesting size=64 must raise ValueError
    with pytest.raises(ValueError, match="smaller than requested size"):
        sampling.generate(gen, torch.randn(1, 8, 1, 1), size=64)

    with pytest.raises(ValueError, match="positive"):
        sampling.generate(gen, torch.randn(1, 8, 1, 1), size=0)

    empty_np = sampling.generate(gen, torch.empty(0, 8, 1, 1), size=24, as_tensor=False)
    assert isinstance(empty_np, np.ndarray) and empty_np.shape == (0, 24, 24) and empty_np.dtype == np.uint8

    empty_t = sampling.generate(gen, torch.empty(0, 8, 1, 1), size=24, as_tensor=True)
    assert isinstance(empty_t, torch.Tensor) and empty_t.shape == (0, 24, 24) and empty_t.dtype == torch.uint8


# ---------------------------------------------------------------------------
# L-12: sampling.variogram exact match vs naive (NumPy & Torch) + error guards
# ---------------------------------------------------------------------------
def _naive_variogram(arr: np.ndarray, lags: int) -> np.ndarray:
    t = np.asarray(arr, dtype=np.float64)
    vx = [0.5 * float(np.mean((t[..., h:] - t[..., :-h]) ** 2)) for h in range(1, lags + 1)]
    vy = [0.5 * float(np.mean((t[..., h:, :] - t[..., :-h, :]) ** 2)) for h in range(1, lags + 1)]
    return np.stack([vx, vy])


@settings(max_examples=30, deadline=None)
@given(
    arr=st.tuples(
        st.integers(1, 4), st.integers(6, 20), st.integers(6, 20)
    ).flatmap(lambda shape: np_arrays(np.uint8, shape, elements=st.integers(0, 1)))
)
def test_l12_variogram_matches_naive_numpy_and_torch(arr: np.ndarray) -> None:
    lags = min(arr.shape[-2], arr.shape[-1]) - 1
    expected = _naive_variogram(arr, lags)

    v_np = sampling.variogram(arr, lags=lags)
    assert v_np.shape == (2, lags)
    assert np.all(v_np >= 0.0) and np.all(v_np <= 0.5 + 1e-12)
    assert np.allclose(v_np, expected, atol=1e-10)

    for dev_name in DEVICES:
        t = torch.tensor(arr, device=dev_name)
        v_t = sampling.variogram(t, lags=lags)
        assert np.allclose(v_t, expected, atol=1e-5)


def test_l12_variogram_constant_and_invalid_lags_and_score_guard() -> None:
    for val in (0, 1):
        const = np.full((2, 12, 12), val, dtype=np.uint8)
        assert np.allclose(sampling.variogram(const, lags=5), 0.0, atol=1e-12)

    with pytest.raises(ValueError):
        sampling.variogram(np.zeros((2, 10, 12), dtype=np.uint8), lags=10)
    with pytest.raises(ValueError):
        sampling.variogram(np.zeros((2, 10, 12), dtype=np.uint8), lags=0)

    gen = GeneratorModel(z_ch=8, dims=(8, 8, 8, 8, 8)).eval()
    const_ref = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        gan.score(gen, const_ref, np.zeros((2, 5)))
    const_one = np.ones((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        gan.score(gen, const_one, np.zeros((2, 5)))


# ---------------------------------------------------------------------------
# L-15: run_snesim.wells works for K = 1 well (ndmin=2) and any K >= 1
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(k=st.integers(min_value=1, max_value=20))
def test_l15_wells_handles_single_and_multiple_wells(
    tmp_path_factory: pytest.TempPathFactory, k: int
) -> None:
    p = tmp_path_factory.mktemp("wells") / "wells.dat"
    header = "Wells\n4\nX\nY\nZ\nFacies\n"
    rows = [f"{i + 1} {i + 2} 1 {i % 2}\n" for i in range(k)]
    p.write_text(header + "".join(rows), encoding="utf-8")

    coords, facies = run_snesim.wells(str(p))
    assert coords.shape == (k, 2)
    assert facies.shape == (k,)
    assert np.allclose(coords[:, 0], np.arange(1, k + 1) - 0.5)
    assert np.allclose(coords[:, 1], np.arange(2, k + 2) - 0.5)
    assert np.array_equal(facies, np.arange(k) % 2)


# ---------------------------------------------------------------------------
# L-16: scripts/docs_check.py rejects path traversal escaping docs/
# ---------------------------------------------------------------------------
def test_l16_docs_check_rejects_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("outside docs", encoding="utf-8")
    (tmp_path / "docs" / "index.html").write_text(
        '<!doctype html><a href="../README.md">escape</a>', encoding="utf-8"
    )
    script_copy = tmp_path / "scripts" / "docs_check.py"
    shutil.copy2(ROOT / "scripts" / "docs_check.py", script_copy)

    with pytest.raises(AssertionError, match="bad reference"):
        runpy.run_path(str(script_copy))
