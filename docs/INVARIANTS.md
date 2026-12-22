# Formal Invariants, Proofs & Counterexamples

This document catalogs every mathematical, structural, numerical, and pipeline invariant across `gan-uncertainty`. Each invariant carries a status badge:
- **PROVEN** — holds unconditionally across all valid inputs; derived analytically and enforced by property tests.
- **CONDITIONALLY PROVEN** — holds under an explicit precondition (stated with a counterexample when violated).
- **REFUTED -> FIXED** — a real defect in the prior codebase with an exact counterexample, the applied fix, and its regression test.
- **REFUTED (ARCHITECTURAL)** — a verified structural bias or convention mismatch inherent to the workflow/dataset, documented quantitatively rather than silently hidden.

Continuous enforcement lives in [tests/test_invariants.py](../tests/test_invariants.py), [tests/test_historical_bugs.py](../tests/test_historical_bugs.py), and [tests/test_snesim_boitata.py](../tests/test_snesim_boitata.py) (`mise run test`).

---

## 1. Network Architecture (`src/generative_model/arch/models.py`)

### INV-1.1 — Generator Spatial Scale Factor & Range **PROVEN**
For `GeneratorModel(z_ch, dims)` with $K = \operatorname{len}(\text{dims})$ upsampling stages and input $z \in \mathbb{R}^{B \times C_z \times h \times w}$, the output has exact shape $(B, 1, 2^K h, 2^K w)$ and range $[-1, 1]$.
- **Proof:** Stage 0 applies a `3×3` conv with `padding=1` (stride 1, preserving $(h, w)$). Each of the $K$ subsequent blocks applies `Upsample(scale_factor=2)` followed by `Conv2d(k=3, padding=1, stride=1)`, multiplying both spatial dimensions by $2$ with zero border shrinkage. By induction, after $K$ blocks the spatial size is $(2^K h, 2^K w)$. For the default 5-tuple `dims=(256, 128, 64, 32, 32)`, $2^5 = 32 = \text{SCALE}$. The final `Conv2d(..., 1, 3, padding=1)` maps channels to $1$ and `Tanh()` bounds every output pixel to $[-1, 1]$. No `Linear` or `ConvTranspose2d` layers exist, so arbitrary $(h, w)$ grids are supported without checkerboard artifacts.
- **Tests:** `test_generator_scale_factor_and_tanh_bounds`, `test_default_generator_scale_matches_constant`, `test_h06_h27_fully_conv_generator_shapes`.

### INV-1.2 — Critic Exact Receptive Field **PROVEN**
For `CriticModel(dims)` with $K = \operatorname{len}(\text{dims})$ stride-2 `5×5` convolutions (`padding=2`) followed by a `1×1` projection, the exact interior receptive field of each feature-map cell is:
$$R_K = 2^{K+2} - 3.$$
- **Proof:** Recurrence for stride $s_i = 2$ and kernel $k_i = 5$: $R_0 = 1$, $R_i = R_{i-1} + (k_i - 1)\prod_{j=1}^{i-1} s_j = R_{i-1} + 4 \cdot 2^{i-1} = R_{i-1} + 2^{i+1}$. Telescoping gives $R_K = 1 + \sum_{i=1}^{K} 2^{i+1} = 1 + 4(2^K - 1) = 2^{K+2} - 3$. The final `1×1` conv adds $0$. For $K = 5$, $R_5 = 2^7 - 3 = \mathbf{125\text{ px}}$ (covering almost the entire $128 \times 128$ training crop).
- **Test:** `test_critic_exact_receptive_field` (verified via autograd Jacobian support for $K = 1..5$).

### INV-1.3 — WGAN-GP Per-Sample Critic Independence **PROVEN**
For any batch $x \in \mathbb{R}^{B \times 1 \times H \times W}$ and any $i \ne j$, $\frac{\partial D(x)_i}{\partial x_j} = 0$, so $\nabla_{x_i} \sum_k D(x)_k = \nabla_{x_i} D(x)_i$ is strictly invariant to all other samples in the batch.
- **Proof:** `CriticModel` contains only `Conv2d`, elementwise `LeakyReLU(0.2)`, and spatial `mean(dim=(1, 2, 3))` — zero batch-coupled layers (`BatchNorm` is forbidden by Gulrajani et al., 2017). Consequently, batching `D(torch.cat([real, fake]))` in `gan.py` is mathematically identical to evaluating `D(real)` and `D(fake)` separately.
- **Test:** `test_critic_strict_per_sample_independence`.

---

## 2. Training Loop (`src/generative_model/gan.py`, `parameters.yaml`)

### INV-2.1 — Gradient Penalty Exactness & Stability **REFUTED -> FIXED**
- **Original bugs:** (1) 2022 code penalized $\|\nabla D\|^2$ instead of the two-sided $(\|\nabla D\| - 1)^2$ and leaked generator gradients into critic updates. (2) Pre-refactor `gradient_penalty` used `.norm(dim=1)` (undefined derivative at $g = 0$: `0/0 = NaN` in backward) and hardcoded global `DEVICE` instead of `real.device`.
- **Fix:** `gradient_penalty` allocates interpolates on `real.device`, reduces `critic(x).float().sum()` in FP32, and computes $\sqrt{\|g\|_2^2 + 10^{-12}}$ so $\nabla_g \sqrt{\|g\|^2 + \epsilon}$ is smooth and finite at $g = 0$ without sacrificing BF16 Tensor Core throughput.
- **Exact identity:** For a linear critic $D(x) = \langle w, x \rangle$ with $\|w\|_2 = c$, $\operatorname{GP} = (\sqrt{c^2 + 10^{-12}} - 1)^2 = (c - 1)^2 + O(10^{-12})$ with finite $\partial \operatorname{GP}/\partial w$ even at $c = 0$.
- **Tests:** `test_h24_gradient_penalty_linear_critic_exact_and_finite`, `test_h25_no_gradient_leak_between_critic_and_generator`, `test_h03_l09_device_preservation`.

### INV-2.2 — EMA Convex Combination Identity **PROVEN**
After $T$ updates `ema_update(ema, model, d)` starting from $e_0 = p_0$, each parameter satisfies:
$$e_T = d^T p_0 + (1 - d) \sum_{t=1}^{T} d^{T-t} p_t, \qquad d^T + (1-d)\sum_{t=1}^{T} d^{T-t} = 1.$$
- **Proof:** Immediate by induction from `lerp_(p_t, 1 - d)` $\iff e_t = d e_{t-1} + (1 - d) p_t$. Buffers (`BatchNorm` running stats) are copied verbatim via `_foreach_copy_`.
- **Test:** `test_ema_update_exact_convex_combination`.

### INV-2.3 — DiffAugment Arbitrary-Shape & Shared-Channel Cutout **REFUTED -> FIXED**
- **Original bug:** Pre-refactor `diff_augment` hardcoded `DEVICE`, assumed square single-channel tensors (`size = x.shape[2]`, indexing channel `0`), and failed on rectangular or multi-channel inputs.
- **Fix:** Uses `x.device`, handles arbitrary `(B, C, H, W)` with `sh = H // 8`, `sw = W // 8`, `ch = H // 2`, `cw = W // 2`, zero-masks a contiguous `ch × cw` rectangle identically across all channels, and preserves finite gradients.
- **Tests:** `test_l10_diff_augment_shape_cutout_and_grads`, `test_h03_l09_device_preservation`.

### INV-2.4 — Training Preconditions & Config Resolution **CONDITIONALLY PROVEN**
- **Preconditions:** `crop % SCALE == 0`, `1 <= crop <= min(ti.shape)`, `n_critic >= 1`, `ref.mean() > 0`, `ref_vario.mean() > 0`, and `betas == [0.0, 0.9]`. Violating `crop % 32 != 0` causes latent/crop dimension mismatch (`crop // 32 * 32 != crop`); violating `p_ref > 0` or `v_ref > 0` causes division by zero in `score()`. All are now guarded by explicit `ValueError` checks. `CONFIG_FILE` resolves relative to `__file__` (CWD-independent).
- **Tests:** `test_h04_config_file_independent_of_cwd`, `test_h11_load_ti_distinct_paths`, `test_l13_train_rejects_non_multiple_crop`, `test_l13_train_rejects_non_positive_n_critic_and_invalid_crop_size`, `test_h26_parameters_yaml_invariants`.

### INV-2.5 — Random-Crop Center-Pixel Weighting Bias **REFUTED (ARCHITECTURAL)**
- **Claim tested:** *"Uniformly sampling $s \times s$ crops from an $H \times W$ TI samples every pixel uniformly, so the expected crop sand proportion equals the global TI sand proportion."*
- **Refutation & exact weight formula:** Along an axis of length $L$, pixel $i \in \{0, \dots, L-1\}$ belongs to all crops starting at $u \in [\max(0, i - s + 1), \min(i, L - s)]$. The exact inclusion count (invariant to random mirroring) is:
  $$w_L(i) = \min(i + 1,\; L - i,\; s,\; L - s + 1).$$
  In 2D, pixel $(i, j)$ has weight $W(i, j) = w_H(i)\,w_W(j)$.
- **Quantitative counterexample on `strebelle.png` ($250 \times 250$, $s = 128$):**
  - Corner pixel weight $W(0, 0) = 1 \times 1 = 1$; interior plateau weight ($122 \le i, j \le 127$) is $(250 - 128 + 1)^2 = 123^2 = \mathbf{15{,}129}$ — a **15,129×** oversampling ratio of the center relative to corners.
  - Global unweighted sand proportion: **`0.267424`**.
  - Crop-weighted expected sand proportion $\frac{\sum W(i,j)\,\text{TI}(i,j)}{\sum W(i,j)}$: **`0.298725`** — a systematic positive bias of **`+0.031301`** (which also explains why `check.py`'s `128×128` windows span `0.2416–0.3406`, skewed above `0.2674`).
- **Test:** `test_counterexample_crop_pixel_weighting_bias`.

---

## 3. Sampling & Wiener–Khinchin Variogram (`src/generative_model/sampling.py`)

### INV-3.1 — Binarization Threshold & Inference Isolation **CONDITIONALLY PROVEN**
- **Preconditions:** `size > 0` and generator output spatial size $(H, W)$ satisfies $H \ge \text{size}$ and $W \ge \text{size}$ (guaranteed by `latents()` choosing `cells = ceil(size / SCALE)`, so $32 \lceil \text{size}/32 \rceil \ge \text{size}$). Empty batch `z.shape[0] == 0` returns an empty `(0, size, size)` `uint8` array/tensor cleanly.
- **Properties:** Center crop offset `oh = (H - size) // 2`, `ow = (W - size) // 2`; binarization strictly at `> 0` (midpoint of `tanh` range `[-1, 1]`, so negating a non-zero field flips every pixel); executes under `torch.inference_mode()` so output has `requires_grad=False`, `grad_fn=None`, and all parameter `.grad` remain `None`. `load_generator` loads safely with `weights_only=True` and `map_location=DEVICE`.
- **Tests:** `test_h01_generate_inference_has_no_grad`, `test_h14_h18_nested_checkpoint_and_cpu_reload`, `test_h15_generate_binarizes_strictly_at_zero`, `test_h16_generate_never_drops_samples`, `test_l11_generate_rejects_oversize_and_handles_empty_z`.

### INV-3.2 — Exact Wiener–Khinchin Indicator Variogram Identity **PROVEN**
For any real tensor $t$ of shape $(\dots, H, W)$ and lag $h \in \{1, \dots, L-1\}$ along an axis of length $L$ (with $m = \prod_{i \ne \text{ax}} \text{shape}[i]$ slices), the mean semivariogram is:
$$\gamma(h) = \frac{1}{2 m (L - h)} \sum_{\text{slices}} \sum_{k=0}^{L-1-h} (t_{k+h} - t_k)^2 = \frac{\sum_{k=0}^{L-1-h} s_k + \sum_{k=h}^{L-1} s_k - 2\,C(h)}{2 m (L - h)},$$
where $s_k = \sum_{\text{slices}} t_k^2$ and $C(h) = \sum_{\text{slices}} \sum_{k=0}^{L-1-h} t_k t_{k+h}$.
- **Proof:** Expanding $(t_{k+h} - t_k)^2 = t_{k+h}^2 + t_k^2 - 2 t_k t_{k+h}$ splits the numerator into:
  1. $\sum_{k=0}^{L-1-h} s_k = S - \sum_{j=0}^{h-1} s_{L-1-j}$ (total minus trailing prefix sum of reversed $s$),
  2. $\sum_{k=h}^{L-1} s_k = S - \sum_{j=0}^{h-1} s_j$ (total minus leading prefix sum of $s$), giving $2S - \text{cumsum}(s)[h-1] - \text{cumsum}(s_{\text{rev}})[h-1]$.
  3. Zero-padding each length-$L$ signal to $N_{\text{fft}} \ge L + \text{lags}$ prevents circular wrap-around for all $h \le \text{lags}$. By the discrete Wiener–Khinchin theorem and linearity of the inverse DFT, summing the power spectrum $| \mathcal{F}(t) |^2$ across all $m$ slices before a single `irfft` recovers $C(h)$ exactly for $h = 1, \dots, \text{lags}$.
- **Numerical accuracy (verified):** CPU `float64` FFT matches exact `float64` definition to `2.78e-16` (tighter than the old `float32` loop's `7.42e-9`); GPU `float32` `torch.fft` with `float64` spectrum accumulation matches to `2.64e-9`.
- **Precondition guarded:** `tis.ndim >= 2`, `1 <= lags < min(H, W)`, non-empty array (`ValueError` otherwise).
- **Test:** `test_l12_variogram_matches_naive_numpy_and_torch`, `test_l12_variogram_constant_and_invalid_lags_and_score_guard`.

### INV-3.3 — Indicator Variogram Can Exceed the Global Sill $p(1-p)$ **REFUTED (ARCHITECTURAL)**
- **Myth in prior docstring:** *"the sill is $p(1-p)$"* (implying $\gamma(h) \le p(1-p)$).
- **Counterexample:** On a $32 \times 32$ binary checkerboard (`(r + c) % 2`), $p = 0.5$ so $p(1-p) = 0.25$, yet every lag-1 pair differs ($|t_{k+1} - t_k| = 1$), giving $\gamma(1) = \mathbf{0.50} = 2\,p(1-p)$ and $\gamma(2) = 0$. The true hard upper bound for binary indicators is $\gamma(h) \in [0, 0.5]$ (achieved under anti-correlation), with $p(1-p)$ being only the asymptotic *uncorrelated* sill.
- **Test:** `test_counterexample_checkerboard_variogram_exceeds_sill`.

---

## 4. SNESIM Conditioning & Layout (`scripts/run_snesim.py`, `src/snesim/data/*`)

### INV-4.1 — `boitata.BlockModel` Row-Major Bijection **PROVEN**
Passing `(nx, ny) = (ti.shape[1], ti.shape[0])` and `facies = ti.ravel().astype(np.int64)` with origin `(0, 0)` and cell size `(1, 1)` establishes a bijection between NumPy row-major index `ti[y, x]` and `BlockModel` cell center `(x + 0.5, y + 0.5)` at linear row `y * nx + x`.
- **Test:** `test_blockmodel_row_major_bijection`.

### INV-4.2 — Well Conditioning, Determinism & Parallel Bit-Exactness **PROVEN**
- All 50 wells in `samples50` are honored at `[y - 1, x - 1]` (`100%` match across every realization); outputs are binary `{0, 1}` with shape `(n, 150, 150)`.
- `wells()` uses `ndmin=2`, fixing the latent 1-well crash where `np.loadtxt` returns a 1D array (`L-15`).
- Identical seeds produce bit-exact realizations (`np.array_equal`); `ThreadPoolExecutor` over catalog TIs with deterministic per-TI seed `seed + i` is bit-identical to sequential execution.
- **Tests:** `test_snesim_honors_all_50_wells_binary_and_exact_shape`, `test_snesim_seed_determinism`, `test_snesim_threadpool_matches_sequential_bit_exact`, `test_l15_wells_handles_single_and_multiple_wells`.

### INV-4.3 — GSLIB `samples50` `- 0.5` Shift vs `reference_ti` **REFUTED (ARCHITECTURAL)**
- **Observation:** `samples50` stores 50 integer `(x, y)` coordinates (`x in [3, 139]`, `y in [2, 144]`, 44% sand). Comparing against `reference_ti` (`150 × 150`, sand proportion `0.3332`):
  - Under 0-based indexing `reference_ti[y, x]`: **50 / 50** wells match exactly.
  - Under GSLIB 1-based cell convention `samples50[:, :2] - 0.5` $\to$ cell `(y - 1, x - 1)` (used by `run_snesim.py` to reproduce `snesim.exe` cell assignment): only **44 / 50** wells match `reference_ti[y - 1, x - 1]`.
- This 1-cell shift is an inherited GSLIB convention from the original `samples50` / `snesim.exe` workflow and is preserved intentionally for paper reproducibility.
- **Test:** `test_counterexample_samples50_gslib_indexing_convention`.

---

## 5. Figures (`src/figures.py`) & Animations (`scripts/gifs.py`)

### INV-5.1 — Uncertainty, Proportions, Joint MDS & Plotting Bugs **REFUTED -> FIXED**
All historical & latent defects in `figures.py` and deleted `src/helper/plot.py` were refuted and fixed:
- **Off-by-one proportions (`H-13`, `L-02`, `L-03`):** Old `get_dicts` looped `range(1, len(realization))`, silently dropping realization 0, and hardcoded `150**2` and `[72.34, 27.66]` ground-truth lines (neither matching `reference_ti`'s `33.32%` nor `strebelle.png`'s `26.74%`). Fixed via vectorized `proportions_pct` over all $N$ realizations and dynamic `reference_ti.mean() * 100`.
- **Separate MDS frames & swapped labels (`L-04`, `H-28`, `L-06`):** Old code fit two independent `MDS` instances (incomparable coordinate systems!), appended `"%"` to Euclidean distances, and sorted dict values while leaving text labels fixed at indices `0` and `1` (mislabeling whenever means swapped). Fixed via `joint_mds(snesim, gan)` in one shared metric space and aligned labels with no `"%"`.
- **Unshared colorbars & leaked figures (`L-05`, `L-17`):** Old `_pair_grid` plots bound the shared colorbar to the right panel only (`vmin/vmax` unshared) and never called `plt.close(fig)`. Fixed with joint `(vmin, vmax)` and `_save()` closing every figure (`plt.get_fignums() == []`).
- **Tests:** `test_h05_calculate_uncertainty_properties`, `test_h13_l02_l03_proportions_pct`, `test_h20_h22_h28_l04_l05_l06_l17_figures_suite`, `test_l04_joint_mds_shared_frame_identical_and_permuted`, `test_h22_categorical_cb_direct_color_mapping`.

### INV-5.2 — `slerp` Singularity, `timing`, `hist_strip` & Unequal Lengths **REFUTED -> FIXED**
- **Original bugs (`L-01`, `L-14`):** `slerp(a, b, t)` divided by `sin(omega)` and `norm(a)` without guarding `a = 0`, `a = b`, or `a = -b` (producing `NaN`/`Inf`); `timing(0, ...)` returned `[hold]` of length 1 instead of `[]`; `hist_strip(..., ymax=0)` divided by zero; `realizations()` assumed `len(base) == len(prop)`.
- **Fix:** `slerp` falls back to linear interpolation `(1 - t)*a + t*b` whenever `na == 0`, `nb == 0`, or `|sin(omega)| < 1e-6`; `timing(n, ...)` returns `[]` for `n <= 0`; `hist_strip` guards `ymax > 0`; `realizations` uses `n = min(len(base), len(prop))` and guards `lo == hi`.
- **Tests:** `test_l01_slerp_properties`, `test_l01_slerp_degenerate_cases`, `test_l14_gifs_timing_length`, `test_l14_hist_strip_zero_ymax_and_realizations_unequal_lengths`, `test_h17_gifs_tile_symmetry_under_inversion`.

### INV-5.3 — Vertical Orientation Flip Between Figures and GIFs **REFUTED (ARCHITECTURAL)**
- `src/figures.py` renders all 2D maps with `ax.imshow(..., origin="lower")` (Cartesian $y$ increasing upward, matching `samples50` scatter coordinates).
- `scripts/gifs.py` paints NumPy row 0 at the top of the image canvas (standard image-space coordinates, $y$ increasing downward).
- Consequently, the same realization array renders vertically mirrored between `outputs/figures/*.pdf` and `docs/*.gif` — a known display-convention difference rather than a data mutation.

---

## 6. Validation, Site & Environment (`check.py`, `docs_check.py`, `docs/index.html`, `mise.toml`, `environment.yml`)

### INV-6.1 — Integral-Image Parity & Tolerance Ceiling (`scripts/check.py`) **REFUTED -> FIXED**
- **Original bugs:** (1) `tol = round(max_dev, 2)` rounded `0.073152` *down* to `0.07 < max_dev`, violating the invariant that every `128×128` crop of the reference TI lies within `tol`. (2) Empty catalog `(0, 250, 250)` was not explicitly rejected before `mean()`.
- **Fix:** 2D `int64` integral image matches `sliding_window_view` bit-for-bit (`np.array_equal=True`), `tol = math.ceil(max_dev * 100) / 100 = 0.08 >= max_dev`, and `len(catalog) > 0` is asserted alongside binary validation `((catalog == 0) | (catalog == 1)).all()`.
- **Tests:** `test_integral_image_matches_sliding_window_view_bit_exact`, `test_h23_check_py_passes_when_mean_within_tol_even_if_individuals_deviate`, `test_h23_check_py_rejects_bad_catalogs`.

### INV-6.2 — Path Traversal Guard (`scripts/docs_check.py`) **REFUTED -> FIXED**
- **Original bug (`L-16`):** Checking `(DOCS / path).is_file()` without `.resolve().is_relative_to(DOCS)` allowed `../README.md` to pass.
- **Fix:** Resolves both `DOCS` and every relative `src`/`href` target and asserts `target.is_relative_to(DOCS) and target.is_file()`, plus total `docs/` size `<= 5,000,000` bytes.
- **Test:** `test_l16_docs_check_rejects_path_traversal`.

### INV-6.3 — WCAG 2.1 AA Contrast & GIF Dimension Parity (`docs/index.html`) **PROVEN**
Using WCAG 2.1 relative luminance $L = 0.2126 R_{\text{lin}} + 0.7152 G_{\text{lin}} + 0.0722 B_{\text{lin}}$ and contrast ratio $(L_1 + 0.05)/(L_2 + 0.05)$:
- **Light theme:** `ink/bg` `15.74:1`, `muted/bg` `5.65:1`, `muted/surface` `5.20:1`, `accent/bg` `4.91:1`, `accent/surface` `4.52:1` (all $\ge 4.5\text{:}1$ AA; previous `#83993e` failed at `3.00:1` / `2.76:1`).
- **Dark theme:** `ink/bg` `15.11:1`, `muted/bg` `7.91:1`, `muted/surface` `7.00:1`, `accent/bg` `11.15:1`, `accent/surface` `9.87:1`.
- **GIF geometry:** All four `docs/*.gif` files match both `gifs.py`'s exact pixel formulas ($w = 2\,\text{sz} + 3\,\text{PAD}$, $h = 2\,\text{PAD} + 3\,\text{ROW} + \text{sz} + [\text{HIST\_H} + 2\,\text{ROW}]$) and `docs/index.html`'s `width`/`height` attributes (`430×274`, `430×274`, `550×334`, `430×366`).
- **Tests:** `test_docs_wcag21_contrast_ratios_light_and_dark`, `test_docs_gif_dimensions_match_html_and_formulas`.

### INV-6.4 — Toolchain & Dependency Hygiene (`mise.toml`, `environment.yml`) **PROVEN**
- Zero `except A or B:` (`ast.BoolOp`), zero legacy `snesim.exe`/`gan.par`/`cv2`/`skimage` references across `src/` and `scripts/`; all `.py` files parse and compile cleanly; `environment.yml` pins `boitata==0.5.0` with no inline `#` comment leakage in dependency strings; `mise.toml` wires `test` (`pytest -q`) into `mise run all`.
- **Tests:** `test_h02_no_boolop_in_except_handlers`, `test_h07_all_python_sources_parse_and_compile`, `test_h19_no_legacy_deps_and_boitata_snesim_used`, `test_h29_environment_yml_valid_and_pinned`.
