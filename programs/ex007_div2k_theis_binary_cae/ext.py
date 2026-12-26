"""order_022：既存の実験と Theis らの CAE の再現実装のモジュールを読み取り専用で読み込む．

ex003 の common.py の load_external（同名のモジュールを一時的に退避して別名で読み込む仕組み）を用いる．
読み込むディレクトリのファイルは変更しない．

提供するモジュール:
    c3 : ex003 の common.py（OUTPUT_ROOT，THEIS_OUT，set_precision）
    m3 : ex003 の model.py（TheisAE，load_model，round_image）
    d3 : ex003 の data.py（load_dataloader，load_kodak，to_tensor，latent_to_rows，rows_to_latent）
    t3 : ex003 の train.py（loss_func，metrics_func，iteration，epoch，should_drop_lr，_log_line，_save_checkpoint）
    v3 : ex003 の vpcae.py（learn，bcd_encode，reconstruct_rows，load_trained_ae，extract_features）
    m1 : ex001 の model.py（binarize：しきい値 0.5 の二値化と STE）
    tm : 再現実装の metrics.py（all_metrics，psnr）
"""

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = PROJECT_ROOT / "programs" / "ex003_kodak_vpcae_theis"
EX001_DIR = PROJECT_ROOT / "programs" / "ex001_div2k_bfr_cae"
EX002_DIR = PROJECT_ROOT / "programs" / "ex002_div2k_ae_binary_pattern"
EX006_OUT = PROJECT_ROOT / "outputs" / "ex006_kodak_bsc_2bpp"
EXP_NAME = "ex007_div2k_theis_binary_cae"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME


def _load_ex003_common():
    """ex003 の common.py を別名 ex003_common で読み込む．

    Returns:
        module: ex003 の common モジュール．
    """
    spec = importlib.util.spec_from_file_location("ex003_common", EX003_DIR / "common.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ex003_common"] = module
    spec.loader.exec_module(module)
    return module


def _clean_sys_path():
    """読み込んだモジュールが sys.path に加えたディレクトリを取り除く（本実験のモジュールとの衝突を防ぐ）．"""
    others = {EX003_DIR.resolve(), EX001_DIR.resolve(), EX002_DIR.resolve(), c3.THEIS_PROG.resolve()}
    sys.path[:] = [p for p in sys.path if Path(p).resolve() not in others]


c3 = _load_ex003_common()
THEIS_OUT = c3.THEIS_OUT
EX003_OUT = c3.OUTPUT_ROOT
set_precision = c3.set_precision
m3 = c3.load_external("model", EX003_DIR)
d3 = c3.load_external("data", EX003_DIR)
t3 = c3.load_external("train", EX003_DIR)
v3 = c3.load_external("vpcae", EX003_DIR)
m1 = c3.load_external("model", EX001_DIR)
tm = c3.theis("metrics")
_clean_sys_path()
