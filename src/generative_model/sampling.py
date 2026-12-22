"""Sample the TI catalog: latent grids -> WGAN-GP generator -> binary 250x250 TIs."""

import argparse, math, os
import numpy as np, torch
from scipy.fft import irfft, next_fast_len, rfft
from arch.models import SCALE, GeneratorModel

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TI_SIZE = 250

def load_generator(model_path: str) -> GeneratorModel:
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model = GeneratorModel(ckpt["z_ch"]).to(DEVICE)
    model.load_state_dict(ckpt["Generator"])
    return model.eval()

def latents(n: int, z_ch: int, size: int = TI_SIZE) -> torch.Tensor:
    cells = math.ceil(size / SCALE)
    return torch.randn(n, z_ch, cells, cells, device=DEVICE)

def generate(generator: GeneratorModel, z: torch.Tensor, size: int = TI_SIZE, *, as_tensor: bool = False):
    """Generator output, centre-cropped to size x size at native scale, binarized at > 0."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    dev = next(generator.parameters(), z).device if hasattr(generator, "parameters") else z.device
    if z.shape[0] == 0:
        empty = torch.empty((0, size, size), dtype=torch.uint8, device=dev)
        return empty if as_tensor else empty.cpu().numpy()
    with torch.inference_mode(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        out = torch.cat([generator(b.to(dev)) for b in z.split(100)])[:, 0]
    h, w = out.shape[-2], out.shape[-1]
    if h < size or w < size:
        raise ValueError(f"generator output {(h, w)} smaller than requested size {size}")
    oh, ow = (h - size) // 2, (w - size) // 2
    res = (out[:, oh : oh + size, ow : ow + size] > 0).to(torch.uint8)
    return res if as_tensor else res.cpu().numpy()

def variogram(tis: np.ndarray | torch.Tensor, lags: int = 50) -> np.ndarray:
    """Mean indicator variogram along x and y, lags 1..lags: shape (2, lags)."""
    is_t = isinstance(tis, torch.Tensor)
    if tis.ndim < 2 or not (1 <= lags < min(tis.shape[-2], tis.shape[-1])) or (tis.numel() if is_t else tis.size) == 0:
        raise ValueError(f"invalid variogram shape {tuple(tis.shape)} for lags={lags}")
    t = (tis if tis.is_floating_point() else tis.float()) if is_t else np.asarray(tis, dtype=np.float64)
    sq, out = t * t, []
    for ax in (t.ndim - 1, t.ndim - 2):
        length, other = t.shape[ax], tuple(i for i in range(t.ndim) if i != ax)
        m, n_fft = math.prod(t.shape[i] for i in other), next_fast_len(length + lags, real=True)
        if is_t:
            s = sq.sum(dim=other, dtype=torch.float64).cpu().numpy()
            f = torch.fft.rfft(t, n=n_fft, dim=ax)
            spec = (f.real.square() + f.imag.square()).sum(dim=other, dtype=torch.float64).cpu().numpy()
        else:
            s = sq.sum(axis=other, dtype=np.float64)
            f = rfft(t, n=n_fft, axis=ax, workers=-1)
            fv = np.moveaxis(f, ax, -1).reshape(-1, f.shape[ax])
            spec = np.einsum("ij,ij->j", fv.real, fv.real) + np.einsum("ij,ij->j", fv.imag, fv.imag)
        corr = irfft(spec, n=n_fft)[1 : lags + 1]
        denom = 2.0 * m * (length - np.arange(1, lags + 1, dtype=np.float64))
        out.append(np.maximum((2.0 * s.sum() - np.cumsum(s)[:lags] - np.cumsum(s[::-1])[:lags] - 2.0 * corr) / denom, 0.0))
    return np.stack(out)

def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    generator = load_generator(args.model_path)
    catalog = generate(generator, latents(args.num_samples, generator.z_ch))
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    np.save(args.output_file, catalog)
    print(f"Saved {len(catalog)} TIs {catalog.shape} to {args.output_file} (sand proportion {catalog.mean():.4f})")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Sample the TI catalog")
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--model_path", default="checkpoints/generator.ckpt")
    p.add_argument("--output_file", default="outputs/catalog.npy")
    p.add_argument("--seed", type=int, default=69096)
    main(p.parse_args())
