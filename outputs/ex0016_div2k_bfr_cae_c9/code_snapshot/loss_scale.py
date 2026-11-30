"""order_011 の損失スケールの測定（学習なし，DIV2K Train のパッチ 128，バッチ 32 を 8 バッチ）．"""
import json, sys, os
sys.path.insert(0, "/home/user/workspace/bfr-cae-research/programs/ex001_div2k_bfr_cae")
import torch, torch.nn.functional as F
from data import load_dataloader
from model import CAE, load_model, flip_bits, sample_flip_mask
from train import DEFAULTS
R = "/home/user/workspace/bfr-cae-research/outputs/ex0014_div2k_bfr_cae_ep200/bfr_cae_fixed_xor/lc128_lr0.0001_ber{b}_bs32/0/checkpoint_epoch{e}.pth"
LAYERS = [2, 3, 4, 5, 8]
dev = "cuda"
cfg = {**DEFAULTS["data"], "num_workers": 4}
loader, _ = load_dataloader(0, 32, cfg)
batches = []
for i, x in enumerate(loader):
    batches.append(x)
    if i == 7: break
out = {}
for name, path, ber in [("init", None, 0.05), ("init", None, 0.1)] + [(f"b0_ber{b}_ep{e}", R.format(b=b, e=e), b) for b in ("0.05", "0.1") for e in ("100", "200")]:
    ber = float(ber)
    m = load_model(CAE, path, seed=0, latent_channels=128).to(dev)
    gen = torch.Generator(device=dev).manual_seed(123)
    acc = {"mse_clean": 0, "mse_noisy": 0, **{f"feat{l}": 0 for l in LAYERS}, **{f"featvar{l}": 0 for l in LAYERS}}
    gn = {"b0": 0, "distill": 0}
    for x in batches:
        x = x.to(dev)
        z, zh = m.encode(x)
        mask = sample_flip_mask(zh, ber, gen)
        zt = flip_bits(zh, mask, "xor")
        hc, hn = zh, zt
        feats_c, feats_n = {}, {}
        for i, layer in enumerate(m.decoder):
            hc, hn = layer(hc), layer(hn)
            if i in LAYERS:
                feats_c[i], feats_n[i] = hc, hn
        xh, xt = hc.clamp(0, 1), hn.clamp(0, 1)
        lc, ln = F.mse_loss(xh, x), F.mse_loss(xt, x)
        acc["mse_clean"] += lc.item() / len(batches); acc["mse_noisy"] += ln.item() / len(batches)
        for l in LAYERS:
            acc[f"feat{l}"] += F.mse_loss(feats_n[l], feats_c[l]).item() / len(batches)
            acc[f"featvar{l}"] += feats_c[l].var().item() / len(batches)
        # 勾配ノルム（全パラメータ）：B0 項と蒸留項（層 5）の比
        lb0 = (lc + ln) / 2
        g1 = torch.autograd.grad(lb0, list(m.parameters()), retain_graph=True, allow_unused=True)
        ld = F.mse_loss(feats_n[5], feats_c[5].detach())
        g2 = torch.autograd.grad(ld, list(m.parameters()), allow_unused=True)
        n = lambda g: torch.sqrt(sum((t ** 2).sum() for t in g if t is not None)).item()
        gn["b0"] += n(g1) / len(batches); gn["distill"] += n(g2) / len(batches)
    acc["l_b0"] = (acc["mse_clean"] + acc["mse_noisy"]) / 2
    acc["grad_norm_b0"], acc["grad_norm_distill5"] = gn["b0"], gn["distill"]
    out[f"{name}_ber{ber:g}"] = acc
    print(f"{name} ber{ber:g}: " + " ".join(f"{k}={v:.3e}" for k, v in acc.items()), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "loss_scale.json"), "w"), indent=2)
