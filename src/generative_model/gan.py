"""Train the WGAN-GP on random native-scale crops of the reference TI (`mise run train`)."""

import argparse, copy, pathlib, time
import numpy as np, tensorboardX, torch, torchvision, yaml
import torch.nn.functional as F
from PIL import Image
from torch.autograd import grad
from arch.models import SCALE, CriticModel, GeneratorModel
from sampling import DEVICE, generate, latents, variogram

CONFIG_FILE = pathlib.Path(__file__).with_name("parameters.yaml")

def load_ti(path: str) -> torch.Tensor:
    with Image.open(path) as img:
        return torch.tensor(np.asarray(img.convert("L")) > 127, dtype=torch.float32, device=DEVICE) * 2 - 1

def crops(ti: torch.Tensor, n: int, size: int, k: torch.Tensor | None = None) -> torch.Tensor:
    if not (1 <= size <= min(ti.shape)):
        raise ValueError(f"crop size {size} invalid for TI shape {tuple(ti.shape)}")
    dev = ti.device
    k = torch.arange(size, device=dev) if k is None else k
    idx = lambda m: torch.randint(0, m - size + 1, (n, 1), device=dev) + torch.where(torch.rand(n, 1, device=dev) < 0.5, size - 1 - k, k)  # noqa: E731
    return ti[idx(ti.shape[0])[:, :, None], idx(ti.shape[1])[:, None, :]].unsqueeze(1)

def gradient_penalty(critic, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    dev = real.device
    x = (real + torch.rand(real.size(0), 1, 1, 1, device=dev) * (fake - real)).requires_grad_(True)
    (g,) = grad(critic(x).float().sum(), x, create_graph=True)
    return (((g.flatten(1).pow(2).sum(1) + 1e-12).sqrt() - 1) ** 2).mean()

def diff_augment(x: torch.Tensor, k_h=None, k_w=None, idx_n=None) -> torch.Tensor:
    dev, (n, _, h, w) = x.device, x.shape
    sh, sw, ch, cw = h // 8, w // 8, h // 2, w // 2
    kh = torch.arange(h, device=dev) if k_h is None else k_h
    kw = torch.arange(w, device=dev) if k_w is None else k_w
    idx = torch.arange(n, device=dev) if idx_n is None else idx_n
    rows, cols = torch.randint(0, 2 * sh + 1, (n, 1), device=dev) + kh, torch.randint(0, 2 * sw + 1, (n, 1), device=dev) + kw
    x = F.pad(x, (sw, sw, sh, sh))[idx[:, None, None], :, rows[:, :, None], cols[:, None, :]].movedim(-1, 1)
    cy, cx = torch.randint(0, h - ch + 1, (n, 1), device=dev), torch.randint(0, w - cw + 1, (n, 1), device=dev)
    cut = ((kh >= cy) & (kh < cy + ch))[:, None, :, None] & ((kw >= cx) & (kw < cx + cw))[:, None, None, :]
    return x * ~cut

@torch.no_grad()
def ema_update(ema, model, decay: float) -> None:
    if ep := list(ema.parameters()): torch._foreach_lerp_(ep, list(model.parameters()), 1 - decay)
    if eb := list(ema.buffers()): torch._foreach_copy_(eb, list(model.buffers()))

def score(generator, ref: np.ndarray, ref_vario: np.ndarray, n: int = 32) -> float:
    p_ref, v_ref = float(ref.mean()), float(ref_vario.mean())
    if p_ref <= 0 or v_ref <= 0:
        raise ValueError("reference sand proportion and variogram mean must be positive")
    tis = generate(generator, latents(n, generator.z_ch), as_tensor=True)
    return float(abs(tis.float().mean().item() - p_ref) / p_ref + np.abs(variogram(tis) - ref_vario).mean() / v_ref)

def train(args: dict) -> None:
    crop, bs = args["crop"], args["batch_size"]
    if crop % SCALE != 0 or args["n_critic"] < 1:
        raise ValueError(f"require crop % {SCALE} == 0 and n_critic >= 1")
    ckpt_dir, progress_dir = pathlib.Path(args["checkpoint"]), pathlib.Path(args["sample_images"])
    for d in (ckpt_dir, progress_dir): d.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True

    ti = load_ti(args["training_image"])
    ref = (ti > 0).cpu().numpy()
    ref_vario = variogram(ref)

    is_cuda = DEVICE.type == "cuda"
    mem = torch.channels_last if is_cuda else torch.contiguous_format
    G = GeneratorModel(args["latent_channels"]).to(DEVICE, memory_format=mem)
    D = CriticModel().to(DEVICE, memory_format=mem)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    opt = dict(lr=args["learning_rate"], betas=tuple(args["betas"]), fused=is_cuda)
    G_opt, D_opt = torch.optim.Adam(G.parameters(), **opt), torch.optim.Adam(D.parameters(), **opt)

    writer, cells = tensorboardX.SummaryWriter("outputs/logs/wgan-gp"), crop // SCALE
    k_crop, idx_bs = torch.arange(crop, device=DEVICE), torch.arange(bs, device=DEVICE)
    z_fixed = torch.randn(100, G.z_ch, cells, cells, device=DEVICE).to(memory_format=mem)
    z = lambda: torch.randn(bs, G.z_ch, cells, cells, device=DEVICE).to(memory_format=mem)  # noqa: E731
    aug = lambda x: diff_augment(x, k_crop, k_crop, idx_bs).to(memory_format=mem)  # noqa: E731
    amp = lambda: torch.autocast(DEVICE.type, torch.bfloat16, enabled=is_cuda)  # noqa: E731
    best, t0 = float("inf"), time.time()

    for step in range(1, args["steps"] + 1):
        D.requires_grad_(True)
        for _ in range(args["n_critic"]):
            real = aug(crops(ti, bs, crop, k_crop))
            with amp():
                with torch.no_grad(): fake = aug(G(z()).float())
                scores = D(torch.cat([real, fake]))
                em_distance = scores[:bs].float().mean() - scores[bs:].float().mean()
                gp = gradient_penalty(D, real, fake)
            D_opt.zero_grad(set_to_none=True)
            (-em_distance + args["gp_weight"] * gp).backward()
            D_opt.step()

        D.requires_grad_(False)
        with amp(): g_loss = -D(aug(G(z()).float())).float().mean()
        G_opt.zero_grad(set_to_none=True)
        g_loss.backward()
        G_opt.step()
        ema_update(G_ema, G, args["ema_decay"])

        if step % 50 == 0:
            for tag, val in (("Critic/em_dist", em_distance), ("Critic/gradient_penalty", gp), ("Generator/g_loss", g_loss)):
                writer.add_scalar(tag, val.item(), step)
        if step % args["eval_every"] == 0 or step == args["steps"]:
            s = score(G_ema, ref, ref_vario)
            writer.add_scalar("Eval/score", s, step)
            with torch.inference_mode():
                torchvision.utils.save_image((G_ema(z_fixed) + 1) / 2, progress_dir / f"Step {step}.jpg", nrow=10)
            kept = s < best
            if kept:
                best = s
                torch.save({"step": step, "score": s, "z_ch": G.z_ch, "Generator": G_ema.state_dict()}, ckpt_dir / "generator.ckpt")
            print(f"step {step}/{args['steps']}  W {em_distance.item():.3f}  gp {gp.item():.3f}  score {s:.4f}{' (kept)' if kept else ''}  {(time.time() - t0) / 60:.1f} min", flush=True)
    writer.close()
    print(f"Best score {best:.4f}: {ckpt_dir / 'generator.ckpt'}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the WGAN-GP")
    p.add_argument("--seed", type=int, default=69096)
    p.add_argument("--steps", type=int, help="Overrides steps (generator updates)")
    p.add_argument("--eval_every", type=int, help="Overrides eval_every")
    cli = p.parse_args()
    torch.manual_seed(cli.seed)
    param = yaml.safe_load(CONFIG_FILE.read_text())
    for k in ("steps", "eval_every"):
        if getattr(cli, k) is not None: param[k] = getattr(cli, k)
    train(param)
