"""C9 の安定化の候補の診断（B0 の 100 エポックから Adam lr 1e-4 で最大 2500 ステップ = 100 エポック相当）．"""
import sys, json, copy
sys.path.insert(0, "/home/user/workspace/bfr-cae-research/programs/ex001_div2k_bfr_cae")
import torch, torch.nn.functional as F
from data import load_dataloader
from model import CAE, load_model, flip_bits, sample_flip_mask
from train import DEFAULTS
CK = "/home/user/workspace/bfr-cae-research/outputs/ex0016_div2k_bfr_cae_c9/bfr_cae_fixed_xor/lc128_lr0.0001_ber0.05_bs32/0/checkpoint_epoch100.pth"
dev, BER, LAYER = "cuda", 0.05, 5
loader, _ = load_dataloader(0, 32, {**DEFAULTS["data"], "num_workers": 4})
batches = []
for x in loader:
    batches.append(x)
    if len(batches) == 25: break

def run(name, lam, steps, mode="sg", ema=0.999):
    m = load_model(CAE, CK, latent_channels=128).to(dev).train()
    teacher = copy.deepcopy(m.decoder).eval().requires_grad_(False) if mode == "ema" else None
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    gen = torch.Generator(device=dev).manual_seed(0)
    hist = []
    for s in range(steps):
        x = batches[s % len(batches)].to(dev)
        _, zh = m.encode(x)
        zt = flip_bits(zh, sample_flip_mask(zh, BER, gen), "xor")
        xh, fc = m.decode_with_features(zh, LAYER)
        xt, fn = m.decode_with_features(zt, LAYER)
        if mode == "sg":
            target = fc.detach()
        elif mode == "nosg":
            target = fc
        else:  # EMA の Decoder（学習しない）でクリーン特徴を計算
            with torch.no_grad():
                target = teacher[:LAYER + 1](zh)
        lb0 = (F.mse_loss(xh, x) + F.mse_loss(xt, x)) / 2
        ld = F.mse_loss(fn, target)
        opt.zero_grad(); (lb0 + lam * ld).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if teacher is not None:
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), m.decoder.parameters()):
                    pt.mul_(ema).add_(ps, alpha=1 - ema)
        if s % 100 == 0 or s == steps - 1:
            hist.append((s, lb0.item(), F.mse_loss(fn, fc).item(), fc.detach().pow(2).mean().sqrt().item()))
        if not torch.isfinite(lb0) or ld.item() > 1e6:
            hist.append((s, lb0.item(), ld.item(), float("nan"))); break
    print(f"{name:32s}", " ".join(f"[{s}: LB0 {a:.4f} d {b:.2e} |f| {c:.3g}]" for s, a, b, c in hist[::5] + [hist[-1]]), flush=True)
    return hist

out = {}
for name, lam, steps, mode in [("sg λ=0.01", 0.01, 2500, "sg"), ("sg λ=0.003", 0.003, 2500, "sg"),
                               ("no-sg λ=0.3", 0.3, 1000, "nosg"), ("EMA teacher λ=0.3", 0.3, 1000, "ema")]:
    out[name] = run(name, lam, steps, mode)
json.dump(out, open("/tmp/claude-1000/-home-user-workspace-bfr-cae-research/0eaf92b5-04ab-4919-911f-60bf4ae55b96/scratchpad/diverge_diag2.json", "w"))
