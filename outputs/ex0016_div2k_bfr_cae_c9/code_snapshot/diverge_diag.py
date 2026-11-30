"""C9 の発散の診断：B0（スクリーニング，学習 BER 0.05，seed 0，100 エポック）から Adam（lr 1e-4，新しい状態）で
数百ステップ最適化し，蒸留項と特徴の大きさの推移を条件間で比較する（学習データ：DIV2K Train のパッチ）．"""
import sys, json
sys.path.insert(0, "/home/user/workspace/bfr-cae-research/programs/ex001_div2k_bfr_cae")
import torch, torch.nn.functional as F
from data import load_dataloader
from model import CAE, load_model, flip_bits, sample_flip_mask
from train import DEFAULTS
CK = "/home/user/workspace/bfr-cae-research/outputs/ex0016_div2k_bfr_cae_c9/bfr_cae_fixed_xor/lc128_lr0.0001_ber0.05_bs32/0/checkpoint_epoch100.pth"
dev, BER, STEPS, LAYER = "cuda", 0.05, int(sys.argv[1]) if len(sys.argv) > 1 else 400, 5
loader, _ = load_dataloader(0, 32, {**DEFAULTS["data"], "num_workers": 4})
batches = []
for i, x in enumerate(loader):
    batches.append(x)
    if len(batches) == 25: break

def run(name, lam, b0=True, enc_distill=True, clip=1.0):
    m = load_model(CAE, CK, latent_channels=128).to(dev).train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    gen = torch.Generator(device=dev).manual_seed(0)
    hist = []
    for s in range(STEPS):
        x = batches[s % len(batches)].to(dev)
        _, zh = m.encode(x)
        mask = sample_flip_mask(zh, BER, gen)
        zt = flip_bits(zh if enc_distill else zh, mask, "xor")
        xh, fc = m.decode_with_features(zh, LAYER)
        if enc_distill:
            xt, fn = m.decode_with_features(zt, LAYER)
        else:  # 蒸留項の勾配を Encoder へ流さない（反転経路の MSE の勾配は流す）
            xt, _ = m.decode_with_features(zt, LAYER)
            _, fn = m.decode_with_features(zt.detach(), LAYER)
        lb0 = (F.mse_loss(xh, x) + F.mse_loss(xt, x)) / 2
        ld = F.mse_loss(fn, fc.detach())
        loss = (lb0 if b0 else 0) + lam * ld
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        opt.step()
        if s % 25 == 0 or s == STEPS - 1:
            hist.append((s, lb0.item(), ld.item(), fc.detach().pow(2).mean().sqrt().item()))
    print(name, " ".join(f"[{s}: LB0 {a:.4f} dist {b:.2e} |f| {c:.3f}]" for s, a, b, c in hist[::4] + [hist[-1]]), flush=True)
    return hist

out = {}
out["B0 only"] = run("B0 only", 0.0)
out["B0+0.3 distill"] = run("B0+0.3 distill", 0.3)
out["B0+0.03 distill"] = run("B0+0.03 distill", 0.03)
out["distill only (λ=0.3)"] = run("distill only (λ=0.3)", 0.3, b0=False)
out["B0+0.3 distill, no enc grad"] = run("B0+0.3 distill, no enc grad", 0.3, enc_distill=False)
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "/dev/null", "w"))
