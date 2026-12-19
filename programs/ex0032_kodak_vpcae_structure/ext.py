"""order_020：ex003，ex0031，ex002 のモジュールを読み取り専用で読み込む（ex004 の ext.py と同じ仕組み）．ex005 からも用いる．

ex003 と本実験は data.py，model.py，train.py という同じ名前のファイルを持つため，ex003 の common.py の
load_external（同名のモジュールを一時的に退避して別名で読み込む仕組み）を用いて読み込む．
ex003，ex0031 のファイルは変更しない．

提供するモジュール:
    m3 : ex003 の model.py（TheisAE，load_model，round_image）
    d3 : ex003 の data.py（load_dataloader，valid_patches，feature_patches，load_kodak，latent_to_rows，rows_to_latent）
    v3 : ex003 の vpcae.py（learn，bcd_encode，reconstruct_rows，load_trained_ae，features_for，patch_psnr など）
    L  : ex0031 の large_dt.py（evaluate_kodak，valid_rel_err，rel_err_centered）
    pt : ex002 の patterns.py（init_patterns，encode，TOL_REL）
    set_precision : ex003 の common.set_precision（TF32 の切り替え）
"""

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = PROJECT_ROOT / "programs" / "ex003_kodak_vpcae_theis"
EX0031_DIR = PROJECT_ROOT / "programs" / "ex0031_kodak_vpcae_theis_large_dt"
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
    """読み込んだモジュールが sys.path に加えた ex003，ex002 のディレクトリを取り除く（本実験の同名モジュールとの衝突を防ぐ）．"""
    others = {EX003_DIR.resolve(), EX002_DIR.resolve()}
    sys.path[:] = [p for p in sys.path if Path(p).resolve() not in others]


_c3 = _load_ex003_common()
set_precision = _c3.set_precision
m3 = _c3.load_external("model", EX003_DIR)
d3 = _c3.load_external("data", EX003_DIR)
v3 = _c3.load_external("vpcae", EX003_DIR)
L = _c3.load_external("large_dt", EX0031_DIR)
pt = _c3.ex002("patterns")
_clean_sys_path()
