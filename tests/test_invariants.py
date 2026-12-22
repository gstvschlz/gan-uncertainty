"""Executable formal invariants and quantitatively verified architectural counterexamples."""

from __future__ import annotations

import math
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings, strategies as st
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "src" / "generative_model", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import figures  # noqa: E402
import gan  # noqa: E402
import gifs  # noqa: E402
import sampling  # noqa: E402
from arch.models import SCALE, CriticModel, GeneratorModel  # noqa: E402

STREBELLE_PATH = ROOT / "src" / "snesim" / "data" / "strebelle.png"
DOCS_DIR = ROOT / "docs"


# ---------------------------------------------------------------------------
# 1. GeneratorModel scale factor 2**len(dims) and output bounds [-1, 1]
# ---------------------------------------------------------------------------
@settings(max_examples=12, deadline=None)
@given(
    n_stages=st.integers(min_value=1, max_value=5),
    h=st.integers(min_value=1, max_value=2),
    w=st.integers(min_value=1, max_value=2),
)
def test_generator_scale_factor_and_tanh_bounds(n_stages: int, h: int, w: int) -> None:
    dims = (8,) * n_stages
    gen = GeneratorModel(z_ch=8, dims=dims).eval()
    with torch.inference_mode():
        out = gen(torch.randn(2, 8, h, w) * 5.0)
    scale = 2**n_stages
    assert out.shape == (2, 1, scale * h, scale * w)
    assert float(out.min().item()) >= -1.0
    assert float(out.max().item()) <= 1.0


def test_default_generator_scale_matches_constant() -> None:
    gen = GeneratorModel(z_ch=8).eval()
    with torch.inference_mode():
        out = gen(torch.randn(1, 8, 1, 1))
    assert out.shape == (1, 1, SCALE, SCALE)
    assert SCALE == 2**5


# ---------------------------------------------------------------------------
# 2. CriticModel exact receptive field 2**(K+2) - 3 (= 125 for K=5)
#    and strict per-sample independence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_critic_exact_receptive_field(k: int) -> None:
    critic = CriticModel(dims=(2,) * k)
    with torch.no_grad():
        for mod in critic.modules():
            if isinstance(mod, nn.Conv2d):
                mod.weight.fill_(0.1)
                if mod.bias is not None:
                    mod.bias.zero_()

    expected_rf = 2 ** (k + 2) - 3
    # Choose spatial input large enough that the center output pixel never touches padding
    stride = 2**k
    center_out = math.ceil(expected_rf / (2 * stride)) + 1
    in_size = (2 * center_out + 1) * stride
    x = torch.ones((1, 1, in_size, in_size), dtype=torch.float32, requires_grad=True)

    feat = critic.net(x)
    (g,) = torch.autograd.grad(feat[0, 0, center_out, center_out], x)
    support = (g[0, 0] > 0).nonzero(as_tuple=False)
    h_span = int(support[:, 0].max() - support[:, 0].min() + 1)
    w_span = int(support[:, 1].max() - support[:, 1].min() + 1)

    assert h_span == expected_rf
    assert w_span == expected_rf
    assert len(support) == expected_rf * expected_rf
    if k == 5:
        assert expected_rf == 125


@settings(max_examples=15, deadline=None)
@given(
    batch=st.integers(min_value=2, max_value=5),
    target_idx=st.integers(min_value=0, max_value=4),
)
def test_critic_strict_per_sample_independence(batch: int, target_idx: int) -> None:
    i = target_idx % batch
    j = (i + 1) % batch
    critic = CriticModel(dims=(4, 4, 4))
    x1 = torch.randn(batch, 1, 32, 32, requires_grad=True)
    (g1,) = torch.autograd.grad(critic(x1).sum(), x1)

    x2_data = x1.detach().clone()
    x2_data[j] = torch.randn(1, 32, 32) * 10.0 + 3.0
    x2 = x2_data.requires_grad_(True)
    (g2,) = torch.autograd.grad(critic(x2).sum(), x2)

    assert torch.allclose(g1[i], g2[i], atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 3. ema_update exact convex combination identity
#    e_T = d^T * p_0 + (1 - d) * sum_{t=1}^T d^{T - t} * p_t
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    decay=st.floats(min_value=0.1, max_value=0.999, allow_nan=False, allow_infinity=False),
    steps=st.integers(min_value=1, max_value=15),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_ema_update_exact_convex_combination(decay: float, steps: int, seed: int) -> None:
    rng = torch.Generator().manual_seed(seed)

    class _Tiny(nn.Module):
        def __init__(self, init_w: torch.Tensor) -> None:
            super().__init__()
            self.w = nn.Parameter(init_w.clone())

    p0 = torch.randn(4, 4, dtype=torch.float64, generator=rng)
    ema = _Tiny(p0)
    model = _Tiny(p0)
    trajectory = [p0.clone()]

    for _ in range(steps):
        pt = torch.randn(4, 4, dtype=torch.float64, generator=rng)
        with torch.no_grad():
            model.w.copy_(pt)
        trajectory.append(pt)
        gan.ema_update(ema, model, decay)

    expected = (decay**steps) * trajectory[0]
    for t in range(1, steps + 1):
        expected = expected + (1.0 - decay) * (decay ** (steps - t)) * trajectory[t]

    assert torch.allclose(ema.w.detach(), expected, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. check.py 2D integral image matches sliding_window_view bit-for-bit
#    and tol = ceil(max_dev * 100) / 100 covers every 128x128 crop
# ---------------------------------------------------------------------------
def test_integral_image_matches_sliding_window_view_bit_exact() -> None:
    with Image.open(STREBELLE_PATH) as img:
        ref = (np.asarray(img.convert("L")) > 127).astype(np.uint8)
    s = np.pad(ref.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    integral_windows = (s[128:, 128:] - s[:-128, 128:] - s[128:, :-128] + s[:-128, :-128]) / (128 * 128)
    naive_windows = sliding_window_view(ref, (128, 128)).sum(axis=(2, 3), dtype=np.int64) / (128 * 128)

    assert np.array_equal(integral_windows, naive_windows)

    ref_p = float(ref.mean())
    max_dev = float(np.abs(integral_windows - ref_p).max())
    tol = math.ceil(max_dev * 100) / 100
    assert np.all(np.abs(integral_windows - ref_p) <= tol)


# ---------------------------------------------------------------------------
# 5. Documented architectural counterexamples verified quantitatively
# ---------------------------------------------------------------------------
def test_counterexample_crop_pixel_weighting_bias() -> None:
    with Image.open(STREBELLE_PATH) as img:
        ref = (np.asarray(img.convert("L")) > 127).astype(np.uint8)
    h, w = ref.shape
    crop = 128
    assert (h, w) == (250, 250)

    # Exact number of 128x128 crops covering each pixel (invariant to random x/y flips)
    wy = np.array([min(i + 1, h - i, h - crop + 1) for i in range(h)], dtype=np.int64)
    wx = np.array([min(j + 1, w - j, w - crop + 1) for j in range(w)], dtype=np.int64)
    weights = np.outer(wy, wx)

    assert int(weights.min()) == 1
    assert int(weights.max()) == (h - crop + 1) * (w - crop + 1) == 15_129
    assert int(weights.max() // weights.min()) == 15_129

    unweighted = float(ref.mean())
    weighted = float((ref * weights).sum() / weights.sum())
    bias = weighted - unweighted

    assert math.isclose(unweighted, 0.267424, abs_tol=1e-6)
    assert math.isclose(weighted, 0.298725, abs_tol=1e-6)
    assert math.isclose(bias, 0.031301, abs_tol=1e-6)


def test_counterexample_checkerboard_variogram_exceeds_sill() -> None:
    r, c = np.indices((32, 32))
    checker = ((r + c) % 2).astype(np.uint8)
    p = float(checker.mean())
    sill = p * (1.0 - p)
    assert math.isclose(sill, 0.25, abs_tol=1e-12)

    v = sampling.variogram(checker, lags=4)
    assert np.allclose(v[:, 0], 0.5, atol=1e-12)  # lag 1 = 0.5 > 0.25 sill
    assert np.allclose(v[:, 1], 0.0, atol=1e-12)  # lag 2 = 0.0
    assert float(v[:, 0].min()) > sill


def test_counterexample_samples50_gslib_indexing_convention() -> None:
    ref_ti, s50 = figures.load_samples(ROOT / "src" / "snesim" / "data")
    x, y, facies = s50[:, 0].astype(int), s50[:, 1].astype(int), s50[:, 3].astype(int)
    match_zero_based = int((ref_ti[y, x] == facies).sum())
    match_one_based = int((ref_ti[y - 1, x - 1] == facies).sum())
    assert len(facies) == 50
    assert match_zero_based == 50
    assert match_one_based == 44


# ---------------------------------------------------------------------------
# 6. docs/index.html WCAG 2.1 contrast ratios >= 4.5:1 (light & dark themes)
# ---------------------------------------------------------------------------
def _hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _relative_luminance(hex_color: str) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in _hex_to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = sorted((_relative_luminance(fg), _relative_luminance(bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def _extract_css_vars(block: str) -> dict[str, str]:
    return dict(re.findall(r"--([\w-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;", block))


def test_docs_wcag21_contrast_ratios_light_and_dark() -> None:
    html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    light_match = re.search(r":root\s*\{([^}]+)\}", html)
    dark_match = re.search(r':root\[data-theme="dark"\]\s*\{([^}]+)\}', html)
    assert light_match is not None and dark_match is not None

    light = _extract_css_vars(light_match.group(1))
    dark = _extract_css_vars(dark_match.group(1))
    required_keys = {"bg", "surface", "ink", "muted", "accent", "accent-ink"}
    assert required_keys.issubset(light) and required_keys.issubset(dark)

    pairs = [
        ("ink", "bg"),
        ("ink", "surface"),
        ("muted", "bg"),
        ("muted", "surface"),
        ("accent", "bg"),
        ("accent", "surface"),
        ("accent-ink", "accent"),
    ]
    for theme_name, tokens in (("light", light), ("dark", dark)):
        for fg_k, bg_k in pairs:
            cr = _contrast_ratio(tokens[fg_k], tokens[bg_k])
            assert cr >= 4.5, (
                f"{theme_name} theme {fg_k} ({tokens[fg_k]}) on {bg_k} ({tokens[bg_k]}) "
                f"contrast {cr:.2f}:1 < 4.5:1"
            )


# ---------------------------------------------------------------------------
# 7. docs/*.gif dimensions match docs/index.html attributes and gifs.py formulas
# ---------------------------------------------------------------------------
class _ImgAttrParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.imgs: dict[str, tuple[int, int]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            d = dict(attrs)
            if d.get("src") and d.get("width") and d.get("height"):
                self.imgs[d["src"]] = (int(d["width"]), int(d["height"]))


def test_docs_gif_dimensions_match_html_and_formulas() -> None:
    parser = _ImgAttrParser()
    parser.feed((DOCS_DIR / "index.html").read_text(encoding="utf-8"))

    def formula_size(sz: int, has_hists: bool) -> tuple[int, int]:
        w = 2 * sz + 3 * gifs.PAD
        h = (
            gifs.PAD
            + gifs.ROW
            + sz
            + gifs.ROW
            + gifs.PAD
            + (gifs.HIST_H + 2 * gifs.ROW if has_hists else 0)
            + gifs.ROW
        )
        return (w, h)

    expected = {
        "ti-latent-walk.gif": (430, 274, formula_size(gifs.T, False)),
        "ti-catalog.gif": (430, 274, formula_size(gifs.T, False)),
        "training-progression.gif": (550, 334, formula_size(260, False)),
        "realizations.gif": (430, 366, formula_size(gifs.T, True)),
    }

    for name, (exp_w, exp_h, f_size) in expected.items():
        assert f_size == (exp_w, exp_h), f"{name} formula {f_size} != {(exp_w, exp_h)}"
        assert parser.imgs.get(name) == (exp_w, exp_h), f"{name} HTML attrs {parser.imgs.get(name)} != {(exp_w, exp_h)}"
        with Image.open(DOCS_DIR / name) as im:
            assert im.size == (exp_w, exp_h), f"{name} actual size {im.size} != {(exp_w, exp_h)}"
