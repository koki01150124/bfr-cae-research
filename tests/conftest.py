"""テスト共通設定: 実験ディレクトリを import パスに追加する．"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "programs" / "ex001_div2k_bfr_cae"))
