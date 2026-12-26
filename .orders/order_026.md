# order_026：report_018 のスライド用の図（D̃ と画質の 3 指標）の縦軸から「(Kodak24)」を外した版を作る

## 指示の履歴
1. （2026-12-23）縦軸の「(Kodak24)」を外したバージョンの図を作って（report_018 のスライド用の図 `fig_quality3.png` の画像を添付）

2. （2026-12-23，作業中）ビットレートと PSNR の図（`fig_rd.png`，CAE，JPEG 2000，JPEG，VP-CAE（Theis構造），「約6倍」の矢印）の画像を追加で添付（文面なし．同じく縦軸の「(Kodak24)」を外す指示と解釈した）

3. （2026-12-23）凡例の「VP-CAE (Theis構造)」を「VP-CAE」にして

## 指示の解釈
- 添付の図は `programs/slides/make_ex018_figures.py` の `fig_quality3`（D̃ と PSNR，SSIM，MS-SSIM．AE 単体を破線で示す）である．縦軸のラベルから「(Kodak24)」だけを外した版を作る．それ以外（値，配色，フォント，大きさ）は変えない．
- 元の図は残し，別のファイル名（末尾 `_nokodak`）で保存する．元のプログラムは変更せず，その関数を使う新しいプログラムを作る．1 指標ずつの図（fig_psnr，fig_ssim，fig_msssim）も同じく作る．
- commit は行わない．

## 実施の記録
- `programs/slides/make_ex018_figures_nokodak.py` を作り，`outputs/ex0031_kodak_vpcae_theis_large_dt/figures/slides/` に `fig_quality3_nokodak`，`fig_{psnr,ssim,msssim}_nokodak`，`fig_rd_nokodak`（PNG と PDF）を作った．
- 元の `make_ex018_figures.py` と元の図は変更していない．fig_rd は元の関数をそのまま呼び，縦軸のラベルの「 (Kodak24)」だけを外した．
- （2026-12-23）「凡例の「VP-CAE (Theis構造)」を「VP-CAE」にして」により，fig_rd_nokodak の凡例を「VP-CAE」にした（元の fig_rd は変更していない）．
