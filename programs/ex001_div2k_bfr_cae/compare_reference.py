"""参照実装（../autoencoder，読み取り専用）と新規実装の数値比較．

同一の重み・入力・反転マスクを与え，以下の最大絶対誤差を記録する．
    1. 同一 seed での初期パラメータ
    2. 順伝播（z，z_hat，x_hat）
    3. BSC（p=0，中間確率，p=1）
    4. 損失と全パラメータの勾配（CAE / BFR-CAE 平均損失）
    5. 1 エポックの学習後のパラメータ（参照 train_standard / train_bitflip(random_ber=False) と epoch 関数）
    6. Kodak での評価値（MSE，PSNR，SSIM，MS-SSIM，MSE(x̂, x̃)，bpp）

実行例:
    python programs/ex001_div2k_bfr_cae/compare_reference.py --ref-dir ../autoencoder
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import PROJECT_ROOT, SyntheticImages, kodak_dataset  # noqa: E402
from evaluate import evaluate_ber  # noqa: E402
from model import CAE, bsc, load_model  # noqa: E402
from train import epoch as new_epoch  # noqa: E402
from train import loss_func  # noqa: E402
from machine_learning_utils import set_seed  # noqa: E402


def import_reference(ref_dir):
    """参照実装のモジュールを import する．

    Args:
        ref_dir (Path): 参照リポジトリのルート．
    Returns:
        dict[str, module]: models, channels, losses, train, evaluate．
    """
    sys.path.insert(0, str(ref_dir))
    import src.channels as channels
    import src.evaluate as evaluate
    import src.losses as losses
    import src.models as models
    import src.train as train
    return {"models": models, "channels": channels, "losses": losses, "train": train, "evaluate": evaluate}


def copy_weights(src, dst):
    """パラメータを定義順に対応付けてコピーする（キー名は異なるが順序と形状は一致する）．

    Args:
        src (nn.Module): コピー元．
        dst (nn.Module): コピー先．
    Returns:
        None
    """
    s, d = list(src.state_dict().values()), dst.state_dict()
    if len(s) != len(d):
        raise ValueError(f"パラメータ数が異なる: {len(s)} vs {len(d)}")
    for (k, v), w in zip(d.items(), s):
        if v.shape != w.shape:
            raise ValueError(f"形状不一致: {k} {v.shape} vs {w.shape}")
    dst.load_state_dict(dict(zip(d.keys(), s)))


def max_param_diff(a, b, use_grad=False):
    """定義順に対応付けたパラメータ（または勾配）の最大絶対誤差．

    Args:
        a (nn.Module): モデル A．
        b (nn.Module): モデル B．
        use_grad (bool): True なら勾配を比較する．
    Returns:
        float: 最大絶対誤差．
    """
    diffs = []
    for p, q in zip(a.parameters(), b.parameters()):
        x, y = (p.grad, q.grad) if use_grad else (p, q)
        diffs.append((x - y).abs().max().item())
    return max(diffs)


def _maxdiff(a, b):
    """2 テンソルの最大絶対誤差．"""
    return (a.float() - b.float()).abs().max().item()


def compare_init(ref):
    """同一 seed で生成した初期パラメータを比較する．"""
    set_seed(0)
    r = ref["models"].CAE(latent_channels=128)
    n = load_model(CAE, seed=0, latent_channels=128)
    return {"init_param_maxdiff": max_param_diff(r, n),
            "num_params": [sum(p.numel() for p in m.parameters()) for m in (r, n)]}


def compare_forward_channel_grad(ref, r, n, x, ber):
    """順伝播・BSC・損失・勾配を比較する．

    Args:
        ref (dict): 参照モジュール．
        r (nn.Module): 参照モデル．
        n (CAE): 新規モデル（r と同じ重み）．
        x (torch.Tensor): 入力．形状 (B, 3, H, W)．
        ber (float): 中間確率の BER．
    Returns:
        dict[str, float]: 各項目の最大絶対誤差など．
    """
    out = {}
    with torch.no_grad():
        rx, rz, rzh = r(x)
        nx, nz, nzh = n(x)
    out.update(forward_z=_maxdiff(rz, nz), forward_z_hat=_maxdiff(rzh, nzh), forward_x_hat=_maxdiff(rx, nx))
    for p in [0.0, ber, 1.0]:
        torch.manual_seed(7)
        rt = ref["channels"].BitFlipChannel(p)(rzh)
        torch.manual_seed(7)
        nt = bsc(nzh, p)
        out[f"bsc_p{p:g}_maxdiff"] = _maxdiff(rt, nt)
        out[f"bsc_p{p:g}_flip_rate"] = (nt != nzh).float().mean().item()

    for mode, objective in [("cae", "clean"), ("bfr_average", "average")]:
        r.zero_grad(), n.zero_grad()
        torch.manual_seed(11)
        if objective == "clean":
            rl, _, _ = ref["losses"].recon_loss(r, x)
        else:
            rl, _, _, _ = ref["losses"].recon_loss_with_bitflip(r, x, ref["channels"].BitFlipChannel(ber), "average")
        rl.backward()
        torch.manual_seed(11)
        x_hat, _, z_hat = n(x)
        x_tilde = n.decode(bsc(z_hat, ber)) if objective == "average" else x_hat
        nl = loss_func({"x_hat": x_hat, "x_tilde": x_tilde}, x, objective)
        nl.backward()
        out[f"{mode}_loss_ref"] = rl.item()
        out[f"{mode}_loss_absdiff"] = abs(rl.item() - nl.item())
        out[f"{mode}_grad_maxdiff"] = max_param_diff(r, n, use_grad=True)
        out[f"{mode}_grad_maxabs"] = max(p.grad.abs().max().item() for p in n.parameters())
    return out


def compare_one_epoch(ref, device, ber, tmp):
    """参照の学習関数と新規 epoch 関数で 1 エポック学習した後のパラメータを比較する．

    Args:
        ref (dict): 参照モジュール．
        device (str): デバイス．
        ber (float): 固定の学習 BER．
        tmp (str): 参照学習関数がチェックポイントを書き出す一時ディレクトリ．
    Returns:
        dict[str, float]: 手法ごとの学習後パラメータ最大絶対誤差．
    """
    data = SyntheticImages(16, 64, seed=3)
    loader = DataLoader(data, batch_size=4, shuffle=False)
    val_loader = DataLoader(SyntheticImages(2, 64, seed=4), batch_size=1, shuffle=False)
    out = {}
    for method, objective in [("cae", "clean"), ("bfr_cae_fixed", "average")]:
        set_seed(0)
        r = ref["models"].CAE(latent_channels=32).to(device)
        n = CAE(latent_channels=32).to(device)
        copy_weights(r, n)
        ropt = torch.optim.Adam(r.parameters(), lr=1e-3)
        rsch = torch.optim.lr_scheduler.ReduceLROnPlateau(ropt, mode="min", factor=0.3, patience=3)
        torch.manual_seed(5)
        torch.cuda.manual_seed_all(5)
        if objective == "clean":
            ref["train"].train_standard(r, loader, val_loader, ropt, rsch, ber, 1, 1, device, tmp)
        else:
            ref["train"].train_bitflip(r, loader, val_loader, ropt, rsch, ber, ber, 1, device, tmp, random_ber=False)
        nopt = torch.optim.Adam(n.parameters(), lr=1e-3)
        torch.manual_seed(5)
        torch.cuda.manual_seed_all(5)
        hp = {"objective": objective, "ber_sampling": "fixed", "train_ber_max": ber, "grad_clip": 1.0, "val_mask_seed": 0}
        new_epoch(n, loader, nopt, hp)
        out[f"{method}_after_1epoch_param_maxdiff"] = max_param_diff(r, n)
        out[f"{method}_param_change_maxabs"] = max_param_diff(n, _initial_copy(ref, device, n))
    return out


def _initial_copy(ref, device, like):
    """compare_one_epoch と同じ初期値のモデルを再生成する（学習による変化量の基準）．"""
    set_seed(0)
    r = ref["models"].CAE(latent_channels=like.latent_channels).to(device)
    n = CAE(latent_channels=like.latent_channels).to(device)
    copy_weights(r, n)
    return n


def compare_evaluation(ref, r, n, dataset, device, ber_list):
    """Kodak での評価値を比較する（同じ大域乱数シードから同じ反転マスクを生成）．

    Args:
        ref (dict): 参照モジュール．
        r (nn.Module): 参照モデル．
        n (CAE): 新規モデル．
        dataset (Dataset): Kodak データセット．
        device (str): デバイス．
        ber_list (list[float]): BER．
    Returns:
        list[dict]: BER ごとの参照値・新規値・絶対誤差．
    """
    rows = []
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    for p in ber_list:
        torch.manual_seed(100)
        rm = ref["evaluate"].evaluate_with_bitflip(r, dataset, device, p)
        torch.manual_seed(100)
        rs = ref["evaluate"].evaluate_reconstruction_shift(r, dataset, device, p)
        torch.manual_seed(100)
        nm = evaluate_ber(n, dataset, p, mask_seed=None)
        refv = {"mse": rm["mse"], "psnr": rm["psnr"], "ssim": rm["ssim"], "ms_ssim": rm["ms_ssim"],
                "mse_hat_tilde": rs["mse"], "psnr_hat_tilde": rs["psnr"]}
        if p == 0.0:
            refv["bpp"] = ref["evaluate"].evaluate_quality_metrics(r, loader, device)["bpp"]
        rows.append({"ber": p, "ref": refv, "new": {k: nm[k] for k in refv},
                     "absdiff": {k: abs(refv[k] - nm[k]) for k in refv}})
    return rows


def main(argv=None):
    """比較を実行して JSON に保存する．"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref-dir", type=str, default=str(PROJECT_ROOT.parent / "autoencoder"))
    p.add_argument("--kodak-limit", type=int, default=4)
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "ex001_div2k_bfr_cae" / "reference_comparison"))
    a = p.parse_args(argv)

    ref_dir = Path(a.ref_dir).resolve()
    sha = subprocess.run(["git", "-C", str(ref_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ref = import_reference(ref_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = {"reference_dir": str(ref_dir), "reference_sha": sha, "device": device, "torch": torch.__version__}
    result["init"] = compare_init(ref)

    set_seed(0)
    r = ref["models"].CAE(latent_channels=128).to(device)
    n = CAE(latent_channels=128).to(device)
    copy_weights(r, n)
    kodak = kodak_dataset(limit=a.kodak_limit)
    x_patch = torch.stack([kodak[i][:, :128, :128] for i in range(2)]).to(device)
    result["patch_128"] = compare_forward_channel_grad(ref, r, n, x_patch, 0.05)
    result["kodak_full"] = compare_forward_channel_grad(ref, r, n, kodak[0].unsqueeze(0).to(device), 0.05)
    with tempfile.TemporaryDirectory() as tmp:
        result["one_epoch"] = compare_one_epoch(ref, device, 0.1, tmp)
    result["evaluation"] = compare_evaluation(ref, r, n, kodak, device, [0.0, 0.05, 0.1])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "result.json", "w") as f:
        json.dump(result, f, indent=4)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
