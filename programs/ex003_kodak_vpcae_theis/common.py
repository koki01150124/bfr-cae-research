"""order_016：ex003 の共通設定（保存先，外部モジュールの読み込み，数値精度の設定）．

外部モジュール（いずれも読み取り専用で用い，変更しない）:
    - Theis らの CAE の再現実装 `/home/user/workspace/theis-cae/programs/ex001_kodak_cae/`
      （model.py：Encoder / Decoder，data.py：前処理済み DIV2K と Kodak24，metrics.py：PSNR / SSIM / MS-SSIM，
      baselines.py：JPEG / JPEG 2000 の符号化）
    - 本プロジェクトの ex002 `programs/ex002_div2k_ae_binary_pattern/`
      （model.py：3 層構造の Encoder / Decoder，patterns.py：V の学習と BCD）
これらは本実験と同じ名前のモジュール（data，model，train など）を内部で import するため，
`load_external` で sys.modules を一時的に退避してから別名で読み込み，読み込み後に元へ戻す．
"""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_NAME = "ex003_kodak_vpcae_theis"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXP_NAME
THEIS_ROOT = Path("/home/user/workspace/theis-cae")
THEIS_PROG = THEIS_ROOT / "programs" / "ex001_kodak_cae"
THEIS_OUT = THEIS_ROOT / "outputs" / "ex001_kodak_cae"
EX002_PROG = PROJECT_ROOT / "programs" / "ex002_div2k_ae_binary_pattern"

# 外部モジュールと名前が衝突しうる本実験・外部のモジュール名
_SHADOWED = ("data", "model", "train", "metrics", "patterns", "features", "evaluate", "baselines", "plot_figure4")
_CACHE = {}


@contextmanager
def _isolated_imports(directory):
    """外部ディレクトリのモジュールを読み込む間だけ，同名モジュールを sys.modules から退避する．

    Args:
        directory (Path): 外部モジュールのディレクトリ（sys.path の先頭に一時的に追加する）．
    Yields:
        None
    """
    saved = {k: sys.modules.pop(k) for k in _SHADOWED if k in sys.modules}
    sys.path.insert(0, str(directory))
    try:
        yield
    finally:
        sys.path.remove(str(directory))
        for k in _SHADOWED:  # 外部の読み込みで登録された同名モジュールを除き，退避したものを戻す
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def load_external(name, directory):
    """外部ディレクトリのモジュールを別名で読み込む（同じものは 1 度だけ読み込む）．

    Args:
        name (str): モジュール名（ファイル名から .py を除いたもの）．
        directory (Path): モジュールのディレクトリ．
    Returns:
        module: 読み込んだモジュール．sys.modules には "ext_{ディレクトリ名}_{name}" で登録する．
    """
    alias = f"ext_{Path(directory).name}_{name}"
    if alias in _CACHE:
        return _CACHE[alias]
    with _isolated_imports(directory):
        spec = importlib.util.spec_from_file_location(alias, Path(directory) / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    _CACHE[alias] = module
    return module


def theis(name):
    """再現実装（theis-cae）のモジュールを読み込む．

    Args:
        name (str): "model"，"data"，"metrics"，"baselines"，"plot_figure4" など．
    Returns:
        module: 読み込んだモジュール．
    """
    return load_external(name, THEIS_PROG)


def ex002(name):
    """ex002 のモジュールを読み込む．

    Args:
        name (str): "model" または "patterns"．
    Returns:
        module: 読み込んだモジュール．
    """
    return load_external(name, EX002_PROG)


def set_precision(tf32):
    """行列積と畳み込みの TF32 の使用を切り替える．

    Args:
        tf32 (bool): True なら TF32 を有効にする（AE の学習），False なら FP32（特徴量，BCD，評価）．
    Returns:
        None
    """
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
