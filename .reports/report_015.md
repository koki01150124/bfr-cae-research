# report_015：手法名を VP-CAE に変更したグラフの作成

## 1. 概要

order_013 の BP-AE（ベクトルパターンの和による二値表現）の表示名を VP-CAE に変更し，英語版と日本語版のグラフを作り直した．
変更したのは図の表示名のみであり，結果の数値と，ファイル名の条件名（`bp_main_*` など）は変更していない．
以前の図（`figures/order013_quantitative/`，`figures/slides/`，`figures/qualitative/zoom`）は上書きせずに残した．

## 2. 作成した図

保存先は `outputs/ex002_div2k_ae_binary_pattern/figures/order015_vpcae/` であり，各図を PNG と PDF で保存した．

| 版 | ファイル | 内容 | 作成方法 |
|---|---|---|---|
| 英語版（`en/`） | `learning_curves` | 通常 AE と二値 CAE の学習曲線 | `visualize_result.ipynb`（`BP_CFG["method_name"] = "VP-CAE"`） |
| | `alternating_optimization` | 交互最適化の推移 | 同上 |
| | `lambda_relations` | λ' とスパース率，PSNR，SSIM，潜在の相対二乗誤差 | 同上 |
| | `sparsity_error_vs_psnr` | スパース率と PSNR，潜在の誤差と PSNR | 同上 |
| | `method_comparison` | 手法ごとの画質と符号化・復号時間 | 同上 |
| | `summary.csv`，`prelim_init_comparison.csv` | 要約表，予備実験の表 | 同上 |
| | `zoom` | 代表画像 5 枚の拡大比較 | `qualitative.py zoom --method-name VP-CAE` |
| 日本語版（`ja/`） | `fig_lambda` | λ' とスパース率，λ' と PSNR（スライド 9 枚目の図） | `make_bp_ae_figures.py --method-name VP-CAE` |
| | `fig_methods` | 手法ごとの PSNR と二値 CAE との差（スライド 10 枚目の図） | 同上 |
| | `fig_curves` | 学習曲線（スライドの付録の図） | 同上 |
| | `crop_*`，`thumb_*` | 拡大比較の切り出し画像（表示名を含まないため内容は以前と同じ） | 同上 |

- 要約表の数値（時間を除く）と，スライド用の数値（`numbers.json`）は，以前の図と完全に一致することを確認した．
- 100 枚分の比較図（`side_by_side/`，`lambda_sweep/`）は画像の比較であり，作り直していない．

## 3. 実装の変更

- `programs/slides/make_bp_ae_figures.py`：手法名（`--method-name`）と保存先（`--out-dir`）を引数で指定できるようにした．PDF も保存する．既定値は以前と同じ（BP-AE，`figures/slides/`）である．
- `programs/ex002_div2k_ae_binary_pattern/qualitative.py`：拡大比較図の手法名（`--method-name`）と保存先（`--zoom-out`）を指定できるようにした．既定値は以前と同じである．
- `visualize_result.ipynb`：order_013 の解析セルで，表示名を `BP_CFG["method_name"]` から作るようにし，保存先を `order015_vpcae/en` とした．

## 4. 未対応の事項

- 発表スライド（`slides_bp_ae_20261201.pptx`）はユーザーが編集しているため，作り直していない．スライドの図の差し替えと，本文の「BP-AE」の表記の変更は必要である．
- `report_013.md`，`document.md` などの文書の本文は BP-AE の表記のままである．
