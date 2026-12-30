"""order_030：ex007（と，ex007 が用いる ex003，ex002，theis-cae）のモジュールを読み取り専用で読み込む．

ex007 の ext.py は通常の名前 ext で登録されるため，本ファイルは名前の衝突を避けて ft_common とする．
読み込むディレクトリのファイルは変更しない．

提供するもの:
    ev7 : ex007 の evaluate.py（VPCodec，load_or_learn_v，evaluate_kodak，summarize，vp_dir）
    tr7 : ex007 の train.py（run_dir，check_failure，_resume）
    c3，d3，m3，t3，v3，set_precision : ex007 の ext.py が読み込んだ ex003 のモジュール
"""

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EX007_DIR = PROJECT_ROOT / "programs" / "ex007_div2k_theis_binary_cae"
EXP_NAME = "ex008_div2k_vpcae_decoder_ft"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME


def _load_ex007_ext():
    """ex007 の ext.py を名前 ext で読み込む（読み込み済みならそれを返す）．

    Returns:
        module: ex007 の ext モジュール．
    """
    loaded = sys.modules.get("ext")
    if loaded is not None and Path(loaded.__file__).resolve() == (EX007_DIR / "ext.py").resolve():
        return loaded
    spec = importlib.util.spec_from_file_location("ext", EX007_DIR / "ext.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ext"] = module
    spec.loader.exec_module(module)
    return module


ext7 = _load_ex007_ext()
c3, d3, m3, t3, v3, set_precision = ext7.c3, ext7.d3, ext7.m3, ext7.t3, ext7.v3, ext7.set_precision
EX007_OUT = ext7.OUTPUT_ROOT
tr7 = c3.load_external("train", EX007_DIR)
ev7 = c3.load_external("evaluate", EX007_DIR)
sys.path[:] = [p for p in sys.path if Path(p).resolve() != EX007_DIR.resolve()]
