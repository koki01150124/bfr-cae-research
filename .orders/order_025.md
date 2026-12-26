# order_025：report_016 の Figure 4 形式の図を CAE と VP-CAE（Theis 構造）の 2 本にする

## 指示の履歴
1. （2026-12-23）report_016の結果で，折れ線がCAEとVP-CAE(Theis構造)の2本の折れ線で図を作って．凡例は「VP-CAE」にして（report_016 の Figure 4 形式の図（`figure4_vpcae_paper_wide.png`）の画像を添付）

## 指示の解釈
- 添付の図は ex003 の `figure4_vpcae_paper_wide.png`（比較手法は論文の値）である．同じ形式（PSNR，SSIM，MS-SSIM の 3 枚）で，折れ線を CAE（Theis et al. の論文の値，ensemble）と VP-CAE（Theis 構造，ex003 の 3 seed の平均と標準偏差）の 2 本だけにする．
- VP-CAE の凡例は「VP-CAE」とする．CAE の凡例は元の図と同じ「CAE (ensemble)」とする．
- 値は report_016 のもの（ex003 の `figures/tables/vpcae_curves.csv`，theis-cae の `curves.csv`）をそのまま使い，計算し直さない．VP-CAE は report_016 のとおり $`\boldsymbol\mu`$ を含む $`\mathbf V`$ の結果である．
- 図の文字は元の図と同じく英語とする．保存先は，ex003 の既存の結果を変えないよう `outputs/ex003_kodak_vpcae_theis/figures/slides/` に新しいファイルとして加える（make_ex003_figures.py と同じ場所）．
- 実行中の order_022 の学習には影響させない．commit は行わない．

## 実施の記録
- `programs/slides/make_report016_cae_vp.py` を作り，`outputs/ex003_kodak_vpcae_theis/figures/slides/` に `fig_rd_cae_vpcae.png`（3 枚を並べた図，19.2×6.4）と `fig_rd_cae_vpcae_{psnr,ssim,msssim}.png`（正方形，6.4×6.4）を作った（PNG と PDF）．
- 縦軸の範囲は元の wide 版と同じ規則とした（3 層構造の線が無くなったため，SSIM と MS-SSIM の下端は元の図より高い：SSIM 0.4，MS-SSIM 0.65）．ex003 の既存のファイルは変更していない．
