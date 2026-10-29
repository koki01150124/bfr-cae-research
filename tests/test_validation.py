"""検証経路のテスト（order_002）．

- Validation で逆伝播・パラメータ更新が起きない．
- ReduceLROnPlateau と best の選択が DIV2K Validation の損失のみに基づき，Kodak に依存しない．
- 同じ設定・seed・チェックポイントで Validation の結果が再現する．
- 旧プロトコル・別設定の結果を上書きしない．評価 CLI が使用チェックポイントと分割を記録する．
"""

import json

import numpy as np
import pytest
import torch

import data
import evaluate
import train as train_mod
from data import SyntheticImages, load_dataloader
from model import CAE, load_model
from test_data import make_png_dir
from train import METHODS, epoch, train, validate_checkpoint


def _hp(method, tmp_path):
    """tmp_path に作成した小さな PNG を DIV2K Train / Validation として使う設定．"""
    return {**METHODS[method], "method": method, "latent_channels": 8, "lr": 1e-3, "train_ber_max": 0.1,
            "batch_size": 4, "grad_clip": 1.0, "scheduler_factor": 0.3, "scheduler_patience": 0,
            "val_mask_seed": 0, "bpp": 8 / 64,
            "data": {"data_source": "div2k", "patch_size": 32, "train_limit": 8, "val_limit": 3, "val_crop": None,
                     "num_workers": 0,
                     "div2k_train_dir": str(make_png_dir(tmp_path / "train", [f"{i:04d}.png" for i in range(1, 9)],
                                                         (64, 64))),
                     "div2k_valid_dir": str(make_png_dir(tmp_path / "valid", ["0801.png", "0802.png", "0803.png"],
                                                         (56, 44)))}}


@pytest.fixture
def cpu_only(monkeypatch):
    """GPU があっても CPU で実行する（テストの決定性と速度のため）．"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def no_kodak(monkeypatch):
    """Kodak の読み込みを禁止する．"""
    def forbidden(*args, **kwargs):
        raise AssertionError("Kodak が学習経路から読み込まれた")
    monkeypatch.setattr(data, "list_kodak", forbidden)
    monkeypatch.setattr(data, "kodak_dataset", forbidden)
    monkeypatch.setattr(data, "KODAK_DIR", None)


@pytest.mark.parametrize("method", ["cae", "bfr_cae_fixed"])
def test_validation_has_no_backward_or_update(method):
    """検証 epoch はパラメータ・勾配・Adam の状態を変えず，順伝播は勾配無効で実行される．"""
    model = load_model(CAE, seed=0, latent_channels=8)
    loader = torch.utils.data.DataLoader(SyntheticImages(3, 32, seed=1), batch_size=1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    grad_flags = []
    model.encoder.register_forward_hook(lambda m, i, o: grad_flags.append(torch.is_grad_enabled()))
    model.decoder.register_forward_hook(lambda m, i, o: grad_flags.append(o.requires_grad))
    hp = {**METHODS[method], "train_ber_max": 0.1, "grad_clip": 1.0, "val_mask_seed": 0}
    with torch.no_grad():
        epoch(model, loader, None, hp)
    epoch(model, loader, None, hp)  # no_grad の外で呼んだ場合も逆伝播は行わない
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert not model.training
    assert grad_flags.count(False) >= 3 * 2


@pytest.mark.parametrize("method", ["cae", "bfr_cae_uniform"])
def test_scheduler_and_best_use_div2k_valid_only(tmp_path, method, monkeypatch, cpu_only, no_kodak):
    """Scheduler に渡る値と best の選択が DIV2K Validation の損失に一致し，Kodak は読み込まれない．"""
    seen, steps = [], []
    orig_step = torch.optim.lr_scheduler.ReduceLROnPlateau.step
    monkeypatch.setattr(torch.optim.lr_scheduler.ReduceLROnPlateau, "step",
                        lambda self, metric: (seen.append(float(metric)), orig_step(self, metric))[1])
    orig_adam = torch.optim.Adam.step
    monkeypatch.setattr(torch.optim.Adam, "step", lambda self, *a, **k: (steps.append(1), orig_adam(self, *a, **k))[1])

    hp, run = _hp(method, tmp_path), tmp_path / "run"
    train(run, CAE, load_dataloader, 4, 4, 0, hp)
    log = json.load(open(run / "log.json"))
    ckpt = torch.load(run / "last_checkpoint.pth", weights_only=False)

    assert seen == log["val_loss"][1:]
    assert len(steps) == 4 * 2  # 4 エポック x (学習 8 枚 / バッチ 4)．検証での更新は 0 回
    assert ckpt["best_epoch"] == int(np.argmin(log["val_loss"]))
    assert ckpt["best_val_loss"] == min(log["val_loss"])
    cfg = json.load(open(run / "config.json"))
    assert cfg["protocol"] == "div2k_official_val"
    assert cfg["data_split"]["valid"]["dir"].endswith("valid") and cfg["data_split"]["valid"]["num_images"] == 3
    assert cfg["data_split"]["train"]["num_images"] == 8


def test_validation_reproducible_from_checkpoint(tmp_path, cpu_only, no_kodak):
    """last / best のチェックポイントから再評価した検証値が学習時の記録と一致し，再実行でも一致する．"""
    hp, run = _hp("bfr_cae_fixed", tmp_path), tmp_path / "run"
    train(run, CAE, load_dataloader, 3, 4, 0, hp)
    log = json.load(open(run / "log.json"))
    best_ep = torch.load(run / "last_checkpoint.pth", weights_only=False)["best_epoch"]
    last1, last2 = validate_checkpoint(run, "last"), validate_checkpoint(run, "last")
    best = validate_checkpoint(run, "best")
    for k in ["loss", "mse_clean", "mse_flip", "mse_hat_tilde"]:
        assert last1[k] == last2[k]
        assert last1[k] == pytest.approx(log[f"val_{k}"][-1], rel=1e-6, abs=1e-12)
        assert best[k] == pytest.approx(log[f"val_{k}"][best_ep], rel=1e-6, abs=1e-12)


def test_same_seed_same_validation_log(tmp_path, cpu_only, no_kodak):
    """同じ設定・seed で学習すると検証ログが完全に一致する．"""
    hp = _hp("bfr_cae_uniform", tmp_path)
    train(tmp_path / "a", CAE, load_dataloader, 2, 4, 0, hp)
    train(tmp_path / "b", CAE, load_dataloader, 2, 4, 0, hp)
    la, lb = (json.load(open(tmp_path / d / "log.json")) for d in "ab")
    assert all(la[k] == lb[k] for k in la if k.startswith("val_"))


def test_refuses_legacy_or_different_config(tmp_path, cpu_only):
    """旧プロトコル（protocol キーなし）や設定の異なる run ディレクトリは上書きしない．"""
    hp = _hp("cae", tmp_path)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    json.dump({**hp, "data": {**hp["data"], "val_source": "kodak"}}, open(legacy / "config.json", "w"))
    with pytest.raises(RuntimeError, match="別プロトコル"):
        train(legacy, CAE, load_dataloader, 1, 4, 0, hp)
    run = tmp_path / "run"
    train(run, CAE, load_dataloader, 1, 4, 0, hp)
    with pytest.raises(RuntimeError, match="設定が異なる"):
        train(run, CAE, load_dataloader, 2, 4, 0, {**hp, "lr": 5e-4})
    train(run, CAE, load_dataloader, 2, 4, 0, hp)  # エポック数の延長は許可される
    assert json.load(open(run / "log.json"))["epoch"] == [0, 1, 2]


def test_evaluate_records_checkpoint_and_refuses_overwrite(tmp_path, cpu_only):
    """評価 CLI は Kodak のみを使い，last / best のエポック・分割・設定を記録し，既存結果を上書きしない．"""
    hp, run = _hp("bfr_cae_fixed", tmp_path), tmp_path / "run"
    train(run, CAE, load_dataloader, 2, 4, 0, hp)
    kodak = make_png_dir(tmp_path / "kodak", ["kodim01.png", "kodim02.png"], (128, 128))
    args = ["--run-dir", str(run), "--kodak-dir", str(kodak), "--ber-list", "0", "0.1"]
    for which in ["last", "best"]:
        evaluate.main(args + ["--which", which])
        out = json.load(open(run / f"eval_kodak_{which}.json"))
        ckpt = torch.load(run / "last_checkpoint.pth", weights_only=False)
        assert out["checkpoint"]["which"] == which
        assert out["checkpoint"]["epoch"] == (ckpt["epoch"] if which == "last" else ckpt["best_epoch"])
        assert out["protocol"] == "div2k_official_val" and out["data_split"]["valid"]["num_images"] == 3
        assert out["test"]["files"] == ["kodim01.png", "kodim02.png"]
        assert out["train_config"]["lr"] == hp["lr"] and [r["ber"] for r in out["results"]] == [0.0, 0.1]
    with pytest.raises(FileExistsError):
        evaluate.main(args)
    evaluate.main(args + ["--overwrite"])


def test_train_module_has_no_kodak_reference():
    """train.py は Kodak の読み込み関数・パスを import していない．"""
    assert not hasattr(train_mod, "kodak_dataset") and not hasattr(train_mod, "KODAK_DIR")


def test_save_epochs_and_run_history(tmp_path, cpu_only):
    """save_epochs のチェックポイントはそのエポックの last と同一であり，再開履歴が config.json に追記される．"""
    hp, run = _hp("bfr_cae_fixed", tmp_path), tmp_path / "run"
    train(run, CAE, load_dataloader, 2, 4, 0, hp, save_epochs=(2,))
    last2 = torch.load(run / "last_checkpoint.pth", weights_only=False)
    train(run, CAE, load_dataloader, 4, 4, 0, hp, save_epochs=(3, 4))
    for ep in (2, 3, 4):
        ck = torch.load(run / f"checkpoint_epoch{ep:03d}.pth", weights_only=False)
        assert ck["epoch"] == ep and set(ck) >= {"model", "optimizer", "scheduler", "rng", "best_epoch"}
    ck2 = torch.load(run / "checkpoint_epoch002.pth", weights_only=False)
    assert all(torch.equal(ck2["model"][k], last2["model"][k]) for k in ck2["model"])
    ck4 = torch.load(run / "checkpoint_epoch004.pth", weights_only=False)
    last4 = torch.load(run / "last_checkpoint.pth", weights_only=False)
    assert all(torch.equal(ck4["model"][k], last4["model"][k]) for k in ck4["model"])
    hist = json.load(open(run / "config.json"))["run_history"]
    assert [(h["requested_epochs"], h["resumed_from_epoch"]) for h in hist] == [(2, None), (4, 2)]


def test_run_history_from_legacy_config(tmp_path, cpu_only):
    """run_history を持たない config.json（order_003 形式）は 1 件目の履歴として引き継がれる．"""
    hp, run = _hp("cae", tmp_path), tmp_path / "run"
    train(run, CAE, load_dataloader, 1, 4, 0, hp)
    cfg = json.load(open(run / "config.json"))
    cfg.pop("run_history")
    json.dump(cfg, open(run / "config.json", "w"))
    train(run, CAE, load_dataloader, 2, 4, 0, hp)
    hist = json.load(open(run / "config.json"))["run_history"]
    assert [(h["requested_epochs"], h["resumed_from_epoch"]) for h in hist] == [(1, None), (2, 1)]
    assert hist[0]["git"] == cfg["git"]


def test_evaluate_epoch_checkpoint(tmp_path, cpu_only):
    """--which epoch はエポック別チェックポイントを評価し，eval_kodak_epoch{NNN}.json にエポックを記録する．"""
    hp, run = _hp("cae", tmp_path), tmp_path / "run"
    train(run, CAE, load_dataloader, 2, 4, 0, hp, save_epochs=(1, 2))
    kodak = make_png_dir(tmp_path / "kodak", ["kodim01.png"], (128, 128))
    base = ["--run-dir", str(run), "--kodak-dir", str(kodak), "--ber-list", "0", "0.1"]
    evaluate.main(base + ["--which", "epoch", "--epoch", "1"])
    evaluate.main(base + ["--which", "epoch", "--epoch", "2"])
    evaluate.main(base + ["--which", "last"])
    e1, e2, el = (json.load(open(run / n)) for n in
                  ["eval_kodak_epoch001.json", "eval_kodak_epoch002.json", "eval_kodak_last.json"])
    assert (e1["checkpoint"]["epoch"], e2["checkpoint"]["epoch"]) == (1, 2)
    assert [r["psnr"] for r in e2["results"]] == [r["psnr"] for r in el["results"]]
    assert [r["psnr"] for r in e1["results"]] != [r["psnr"] for r in e2["results"]]
    evaluate.main(base + ["--which", "best", "--out-name", "eval_kodak_best_custom.json"])
    assert (run / "eval_kodak_best_custom.json").exists()
