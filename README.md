> Code to reproduce Scholze, Bassani and Costa (2023), *Generative Adversarial Networks to incorporate the Training Image uncertainty in multiple-point statistics simulation*, Geoenergy Science and Engineering 230, 212257. Paper: <https://doi.org/10.1016/j.geoen.2023.212257>.

Standard multiple-point statistics (MPS) workflows draw every realization from a single training image (TI), leaving out uncertainty about the TI itself and understating spatial uncertainty. This repository trains a spatial WGAN-GP on Strebelle's 250x250 fluvial-channel TI, samples a catalog of 250x250 TIs, and simulates one conditional SNESIM realization per catalog TI via [boitata](https://github.com/gstvschlz/boitata). Both the catalog workflow and the single-TI baseline condition on the same 50 wells (`src/snesim/data/samples50`).

| Latent walk | TI catalog |
|---|---|
| ![Slerp path through the generator's latent space next to the reference TI](docs/ti-latent-walk.gif) | ![Flipbook of catalog TIs with their sand proportions](docs/ti-catalog.gif) |
| Slerp path through the latent space beside the reference TI. | Catalog TIs labelled with their sand proportion. |

| Training | Realizations |
|---|---|
| ![Four fixed latent grids rendered every 500 training steps, beside the reference TI](docs/training-progression.gif) | ![Baseline and catalog realizations with running histograms of sand proportion](docs/realizations.gif) |
| The same four fixed latent grids every 500 steps. | Baseline (left) and catalog (right) realizations with running histograms. |

## Reproduce

Install [mise](https://mise.jdx.dev). It installs micromamba, and `mise run setup` builds a conda environment in `.conda/` from `environment.yml` (Python 3.11, PyTorch 2.13 from conda-forge with CUDA when an NVIDIA driver is present, and `boitata==0.5.0` from PyPI for cross-platform SNESIM on Linux, macOS and Windows). Nothing pretrained ships; every artifact regenerates.

```sh
mise run setup    # build .conda/ from environment.yml
mise run train    # WGAN-GP, 6,000 steps (~8 min on an RTX 5090 Laptop GPU)
mise run sample   # sample the 250x250 TI catalog into outputs/catalog.npy
mise run snesim   # 100 baseline + 100 catalog realizations via boitata (~3.5 s)
mise run figures  # write all 12 paper figures to outputs/figures/*.pdf
mise run gifs     # render the four docs/*.gif animations
mise run check    # compile sources and validate catalog shape and sand proportion
mise run test     # run the 69 pytest + Hypothesis property and invariant tests
mise run docs     # check docs/index.html links, GIFs, and 5 MB size cap
mise run all      # run the full pipeline end to end
```

`train`, `sample`, `snesim`, and `gifs` accept `--seed` (default `69096`). Run `mise run <task> -- --help` for all flags. GPU training uses cuDNN autotuning and `bf16` arithmetic, so reruns with the same seed select slightly different checkpoints and numbers.

## Results (re-run, not the paper's figures)

Seed `69096`, 6,000 generator steps on an RTX 5090 Laptop GPU (step-5,000 checkpoint), 100 catalog TIs, 100 realizations per workflow. Sand proportion:

| Set | n | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| Reference TI | 1 | 0.2674 | | | |
| Catalog TIs | 100 | 0.2723 | 0.0153 | 0.229 | 0.321 |
| Realizations, single TI (baseline) | 100 | 0.2945 | 0.0264 | 0.2292 | 0.3545 |
| Realizations, GAN catalog | 100 | 0.2890 | 0.0314 | 0.2044 | 0.3644 |

- **TI fidelity:** Catalog TIs average `0.272` sand against `0.267` in the reference, 99 of 100 lie within `0.05` of the reference mean, and x/y indicator variograms (lags 1 to 50) differ by 2% on average. Both workflows simulate from 250x250 TIs at the same pixel scale.
- **Well conditioning:** Both realization sets average `0.29` sand against `0.27` in the reference because the 50 conditioning wells hold 44% sand and SNESIM runs without a servosystem, matching the paper's parameters.
- **Spread vs. baseline:** Catalog realizations show a higher standard deviation (`0.0314` vs. `0.0264`, variance ratio `1.42`). A one-sided F-test gives `p = 0.04`, Levene's test gives `p = 0.15`, and a bootstrap 95% interval for the standard-deviation ratio spans `0.99` to `1.43`. Mean per-cell standard deviation matches across workflows (`0.444` vs. `0.443`), and a step-3,500 checkpoint gave equal spreads (`0.0267` vs. `0.0264`). This re-run agrees with the paper in direction, while the margin at `n = 100` stays within sampling noise.

## Repository layout

| Path | Role |
|---|---|
| `src/generative_model/` | Spatial WGAN-GP (`arch/models.py`), training loop (`gan.py`), catalog sampling & FFT variogram (`sampling.py`), hyperparameters (`parameters.yaml`) |
| `src/figures.py` | Generates all 12 paper PDF figures into `outputs/figures/` |
| `src/snesim/data/` | Reference Strebelle TI (`strebelle.png`), 150x150 ground truth (`reference_ti`), and 50 conditioning wells (`samples50`) |
| `scripts/run_snesim.py` | Parallel `boitata.SNESIM` baseline and catalog simulation |
| `scripts/gifs.py` | Direct palette-mode generator for the four `docs/*.gif` animations |
| `scripts/check.py`, `scripts/docs_check.py` | Catalog sanity check (2D integral-image tolerance) and GitHub Pages site verifier |
| `tests/` | 69 `pytest` + Hypothesis property tests covering every fixed bug, formal invariant, and `boitata` SNESIM contract |
| `docs/` | GitHub Pages site (`index.html`), animations, [formal invariants & counterexamples](docs/INVARIANTS.md), and [benchmarks & Roofline proofs](docs/PERFORMANCE.md) |

## Differences from the 2022 code

**Model and training**
- **Spatial WGAN-GP:** Fully convolutional generator with a 64-channel spatial latent (Jetchev et al. 2016; Laloy et al. 2018). It trains on random 128x128 native-scale crops (randomly mirrored in x and y) and samples 250x250 TIs from an 8x8 latent grid, removing the old multi-step resize chain (`150 -> 128 -> 256 -> 250 -> 150`).
- **Gulrajani et al. (2017) training loop:** Two-sided gradient penalty `(||grad|| - 1)^2` (replacing `||grad||^2`), Adam with `lr = 1e-4` and `betas = (0, 0.9)`, 5 critic updates per generator update, and zero gradient leakage between generator and critic steps.
- **DiffAugment and EMA:** Critic inputs receive random translation (up to 16 px) and 64x64 cutout (Zhao et al. 2020) so the critic does not memorize the single TI. An EMA generator (`decay = 0.999`) is scored every 500 steps on 32 TIs (sand proportion plus x/y indicator variograms to lag 50), saving the best checkpoint to `checkpoints/generator.ckpt`.
- **Sampling fixes:** Nearest-upsampling convolutions replace transposed convolutions, generator `tanh` outputs binarize at `0` (not `0.5`), and the broken `SSIM >= 0.9` filter is gone.
- **GPU efficiency:** On-GPU cropping, `channels_last`, `bf16` autocast, TF32, fused Adam, batched critic passes, and GPU Wiener-Khinchin FFT variograms run 6,000 steps in ~8 min (down from 1,600 steps in ~2 h). See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for measured benchmarks and hardware Roofline bounds.

**Simulation and verification**
- **boitata SNESIM:** Replaces GSLIB's `snesim.exe` with [boitata](https://github.com/gstvschlz/boitata)'s Rust SNESIM under the paper's parameters (30 conditioning cells, 6 multigrids, at least 10 replicates, no servosystem). Parallel catalog execution finishes both workflows in ~3.5 s against 1,235 s for `snesim.exe` (355x faster). Both honor all 50 wells; boitata's realizations hold about `0.05` less sand than `snesim.exe` (`0.295` vs. `0.347` on the baseline). A well at integer `(x, y)` maps to cell `(x - 1, y - 1)`, matching the GSLIB convention.
- **Testing and invariants:** Every fixed historical and latent bug is encoded as a property test in `tests/`; mathematical proofs and counterexamples are documented in [docs/INVARIANTS.md](docs/INVARIANTS.md).

## Cite

```bibtex
@article{scholze2023gan,
  author  = {Scholze, Gustavo Pretto and Bassani, Marcel Antonio Arcari and Costa, Jo{\~a}o Felipe Coimbra Leite},
  title   = {Generative Adversarial Networks to incorporate the Training Image uncertainty in multiple-point statistics simulation},
  journal = {Geoenergy Science and Engineering},
  volume  = {230},
  pages   = {212257},
  year    = {2023},
  doi     = {10.1016/j.geoen.2023.212257}
}
```

`CITATION.cff` holds the same metadata for GitHub's "Cite this repository". SNESIM: Strebelle (2002); implementation: [boitata](https://github.com/gstvschlz/boitata).

## Licence

GNU General Public License v3; see `COPYING.txt`.
