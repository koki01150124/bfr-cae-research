"""order_021：既存の実験と Theis らの CAE の再現実装のモジュールを読み取り専用で読み込む．

ex003 の common.py の load_external（同名のモジュールを一時的に退避して別名で読み込む仕組み）を用いる．
読み込むディレクトリのファイルは変更しない．

提供するモジュール:
    m3 : ex003 の model.py（round_image）
    d3 : ex003 の data.py（load_kodak，to_tensor，latent_to_rows，rows_to_latent）
    v3 : ex003 の vpcae.py（learn，bcd_encode，reconstruct_rows，load_trained_ae）
    m1 : ex001 の model.py（二値 CAE / BFR-CAE の CAE クラス，load_model）
    tf : 再現実装の finetune_scales.py（load_trained，model_dir）
    te : 再現実装の evaluate.py（rate_settings）
    ec : 再現実装の entropy_coding.py（HistogramModel，decode）
    bl : 再現実装の baselines.py（jpeg_counted_bytes）
    tm : 再現実装の metrics.py（all_metrics，psnr）
    set_precision : ex003 の common.set_precision（TF32 の切り替え）
"""

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = PROJECT_ROOT / "programs" / "ex003_kodak_vpcae_theis"
EX001_DIR = PROJECT_ROOT / "programs" / "ex001_div2k_bfr_cae"
EX002_DIR = PROJECT_ROOT / "programs" / "ex002_div2k_ae_binary_pattern"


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
    others = {EX003_DIR.resolve(), EX001_DIR.resolve(), EX002_DIR.resolve(), _c3.THEIS_PROG.resolve()}
    sys.path[:] = [p for p in sys.path if Path(p).resolve() not in others]


_c3 = _load_ex003_common()
THEIS_OUT = _c3.THEIS_OUT
set_precision = _c3.set_precision
m3 = _c3.load_external("model", EX003_DIR)
d3 = _c3.load_external("data", EX003_DIR)
v3 = _c3.load_external("vpcae", EX003_DIR)
m1 = _c3.load_external("model", EX001_DIR)
tf = _c3.theis("finetune_scales")
te = _c3.theis("evaluate")
ec = _c3.theis("entropy_coding")
bl = _c3.theis("baselines")
tm = _c3.theis("metrics")
_clean_sys_path()
