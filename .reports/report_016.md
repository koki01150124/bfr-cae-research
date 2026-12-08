# report_016：Theis らの CAE と同じネットワークを用いた VP-CAE の評価

## 1. 概要と結論

VP-CAE の Encoder と Decoder を Theis et al.（ICLR 2017）の Compressive Autoencoder（CAE）と同じ構造（Theis 構造）にし，これまでの 3 層の畳み込みによる構造（3 層構造）と比べて，Kodak24 で評価した．
2 種類の構造とも潜在の次元は $`D = 96`$ とし，MSE だけで 1,000,000 更新学習した AE（各 3 seed）に，パターン数 $`\tilde D = 16〜192`$（0.25〜3.0 bpp）の固定長の VP-CAE を適用した．
実験条件は `.orders/order_016.md` の「実験計画」のとおりであり，計画からの変更はない．

結論は次のとおりである．

1. **固定長の VP-CAE は，全てのビットレートで比較した全ての手法を大きく下回った．** VP-CAE（Theis 構造）の PSNR は，CAE（再現値）より 0.5 bpp で 6.5 dB，2.0 bpp で 10.9 dB 低かった．エントロピー符号化を用いない Toderici et al.（2016b）と比べても，0.25 bpp で 3.0 dB，2.0 bpp で 5.7 dB 低かった（表 2）．
2. **Theis 構造は 3 層構造より，全てのビットレートで PSNR が 2.6〜2.8 dB 高かった．** SSIM と MS-SSIM も全てのビットレートで Theis 構造が高かった．3 seed の標準偏差は PSNR で 0.2 dB 以下であり，差は seed のばらつきより十分大きい．
3. **画質の低下の大部分は，$`\mathbf V \mathbf a`$ による近似で生じた．** AE 単体（量子化なし）の検証パッチの PSNR は Theis 構造で約 50.3 dB，3 層構造で約 41.9 dB であったが，VP-CAE では最も高い $`\tilde D = 192`$ でもそれぞれ 30.4 dB と 28.3 dB であった．
4. **復元画像では，VP-CAE は 8×8 画素の単位で色の付いたノイズが現れた．** 2.0 bpp でもノイズが残り，CAE，JPEG 2000，JPEG との差は目視でも明らかであった．

## 2. 実験条件

### 2.1 VP-CAE と AE

| 項目 | 条件 |
|---|---|
| 構造 | Theis 構造（再現実装の Encoder / Decoder），3 層構造（ex002 の Encoder / Decoder，$`D`$ のみ 128 から 96 に変更） |
| AE の学習 | DIV2K Train 800 枚（長辺 1536 px 以下），128×128 のランダム切り出し，MSE，Adam，batch size 32，1,000,000 更新，seed 0〜2 |
| 学習率 | $`10^{-4}`$ で開始し，検証 PSNR が直近 10 エポックで 0.05 dB 以上伸びなくなった時点で $`10^{-5}`$ |
| パターン | 学習特徴量 100,000 本，$`\lambda' = 0`$，$`\mathbf V`$ の初期値は学習特徴量 × $`2/\tilde D`$，チャネル平均 $`\boldsymbol\mu`$ を引いてから近似 |
| 符号 | $`\mathbf a`$ を固定長のビット列としてファイルに書き，読み戻して復号．bpp $`= \tilde D / 64`$ |
| 評価 | Kodak24（PSNR，SSIM，MS-SSIM は再現実装の `metrics.py`）．DIV2K Validation でも記録 |

比較手法の CAE（3 モデルのアンサンブル），JPEG，JPEG 2000 の値は再現実装の計測値を，Toderici et al. の値は論文の図からの抽出値を用いた．

### 2.2 実装の確認

- CAE の重みを読み込んだ Theis 構造の AE は，再現実装の Encoder / Decoder と同じ出力を返した（`tests/test_ex003.py`，6 件全て合格）．
- 再現 CAE の復元画像から計算した PSNR，SSIM，MS-SSIM と，符号化し直した JPEG，JPEG 2000 の bpp と指標は，再現実装の値と浮動小数点の誤差（$`10^{-14}`$ 以下）の範囲で一致した（`outputs/ex003_kodak_vpcae_theis/checks/verify_reproduction.json`）．

## 3. 予備実験と設定の確認

再現 CAE（$`\alpha = 0.01`$，96 ch）の Encoder / Decoder を用い，$`\tilde D = 32, 64, 128`$ の検証パッチ 200 枚の PSNR で $`\mathbf V`$ の設定を比べた（表 1）．

**表 1　予備実験の PSNR [dB]（検証パッチ 200 枚）**

| $`c`$ | 平均を引く | $`\tilde D = 32`$ | 64 | 128 | 平均 |
|---|:---:|:---:|:---:|:---:|:---:|
| $`2/\tilde D`$ | する | 25.74 | 27.89 | 30.59 | **28.08** |
| $`2/\tilde D`$ | しない | 25.79 | 27.83 | 30.58 | 28.07 |
| 1/8 | しない | 25.69 | 27.68 | 29.10 | 27.49 |
| 1/8 | する | 25.68 | 27.65 | 29.05 | 27.46 |

$`c = 2/\tilde D`$ は 1/8 より平均で 0.6 dB，$`\tilde D = 128`$ で 1.5 dB 高かった．
平均を引くかどうかの差は 0.007 dB であり，ほぼ差がなかった．
計画の規則に従い，平均の最も高い「$`c = 2/\tilde D`$，平均を引く」を選んだ．

学習した AE（seed 0）の $`\tilde D = 64`$ で確認した結果，Theis 構造では「平均を引かない」が 0.03 dB 高く，3 層構造では選んだ設定が最も高かった．
いずれも 0.1 dB 未満の差であり，設定は妥当と判断した（`prelim/check.json`）．
3 層構造では平均を引く効果が大きく（$`c = 1/8`$ で 0.72 dB），Theis 構造では小さかった．

## 4. AE の学習

![learning curves](../outputs/ex003_kodak_vpcae_theis/figures/learning_curves.png)

図 1：AE の学習曲線（3 seed の平均 ± 標準偏差．実線：学習，破線：検証．PSNR は 128×128 パッチ）．

6 条件とも 1,000,000 更新まで学習し，非有限の損失や発散はなかった．
学習率は全ての条件で検証 PSNR の停滞により下がり，800,000 更新の期限には達しなかった．
学習率を下げた時点は，Theis 構造で 165,000〜325,000 更新，3 層構造で 470,000〜605,000 更新であった．
最終の検証 PSNR は Theis 構造で 49.77〜50.02 dB，3 層構造で 42.00〜42.13 dB であり，Theis 構造の方が約 8 dB 高かった．
両構造とも検証の値が学習の値と同等以上であり，過学習はみられなかった．
Theis 構造は最初の約 200,000 更新で値が上下し，約 100,000 更新で損失が一時的に増えたが，学習率を下げた後は安定した．

## 5. レート・歪み曲線

![figure 4 paper](../outputs/ex003_kodak_vpcae_theis/figures/figure4_vpcae_paper_wide.png)

図 2：論文 Figure 4 の形式の比較（比較手法は論文の図からの抽出値．VP-CAE は 3 seed の平均と標準偏差．VP-CAE が論文の軸の範囲を下回るため，縦軸を広げた版を示す）．
計測した比較手法の値による図は `figures/figure4_vpcae_ours_wide.png` である．

**表 2　Kodak24 の平均（VP-CAE は 3 seed の平均．比較手法は曲線の線形補間．「—」は曲線の範囲外）**

| 手法 | 指標 | 0.25 bpp | 0.5 bpp | 1.0 bpp | 1.5 bpp | 2.0 bpp |
|---|---|:---:|:---:|:---:|:---:|:---:|
| VP-CAE（3 層構造） | PSNR [dB] | 19.93 | 21.69 | 23.58 | 24.90 | 26.01 |
| VP-CAE（Theis 構造） | PSNR [dB] | 22.52 | 24.42 | 26.34 | 27.73 | 28.80 |
| Toderici et al.（論文値） | PSNR [dB] | 25.48 | 28.10 | 31.46 | 33.47 | 34.48 |
| JPEG（計測値） | PSNR [dB] | 26.98 | 29.91 | 33.05 | 35.23 | 37.00 |
| JPEG 2000（計測値） | PSNR [dB] | 29.31 | 32.22 | 36.02 | 38.69 | 40.82 |
| CAE（計測値） | PSNR [dB] | — | 30.94 | 34.83 | 37.54 | 39.72 |
| VP-CAE（3 層構造） | SSIM | 0.265 | 0.357 | 0.480 | 0.565 | 0.628 |
| VP-CAE（Theis 構造） | SSIM | 0.456 | 0.559 | 0.657 | 0.715 | 0.755 |
| CAE（計測値） | SSIM | — | 0.861 | 0.927 | 0.956 | 0.971 |
| VP-CAE（3 層構造） | MS-SSIM | 0.553 | 0.685 | 0.796 | 0.850 | 0.883 |
| VP-CAE（Theis 構造） | MS-SSIM | 0.699 | 0.800 | 0.866 | 0.899 | 0.918 |
| CAE（計測値） | MS-SSIM | — | 0.960 | 0.982 | 0.990 | 0.994 |

全ての数値は `figures/tables/metrics_at_bpp.csv`，VP-CAE の全ての $`\tilde D`$ の値と標準偏差は `figures/tables/vpcae_curves.csv` にある．
VP-CAE の 3 seed の標準偏差は，PSNR で 0.01〜0.20 dB，SSIM で 0.015 以下であった．

**Theis 構造と 3 層構造の比較．**
Theis 構造の PSNR は，3 層構造より 0.25 bpp で 2.59 dB，0.5 bpp で 2.72 dB，1.0 bpp で 2.76 dB，1.5 bpp で 2.82 dB，2.0 bpp で 2.79 dB 高かった．
差はビットレートによらずほぼ一定であった．
AE 単体の差（約 8 dB）に比べると，VP-CAE での差は小さくなった．

**比較手法との差．**
VP-CAE（Theis 構造）と CAE の差は，0.5 bpp で −6.5 dB，1.0 bpp で −8.5 dB，1.5 bpp で −9.8 dB，2.0 bpp で −10.9 dB であり，ビットレートが高いほど大きくなった．
エントロピー符号化を用いない Toderici et al. との差も，0.25 bpp の −3.0 dB から 2.0 bpp の −5.7 dB へと広がった．
VP-CAE は 1 bpp 増やしても PSNR が約 2.4 dB しか上がらず，比較手法（CAE で約 4.9 dB）より曲線の傾きが小さい．

## 6. 近似の誤差と AE 単体の画質

**表 3　$`\tilde D`$ ごとの近似の誤差と画質（3 seed の平均）**

| 構造 | $`\tilde D`$ | 学習特徴量の相対誤差 | 検証パッチの PSNR [dB] | Kodak24 の PSNR [dB] |
|---|:---:|:---:|:---:|:---:|
| Theis 構造 | 16 | 0.269 | 22.86 | 22.52 |
| Theis 構造 | 64 | 0.156 | 26.52 | 26.34 |
| Theis 構造 | 192 | 0.064 | 30.42 | 30.53 |
| Theis 構造 | AE 単体 | — | 50.30 | 50.04 |
| 3 層構造 | 16 | 0.104 | 19.77 | 19.93 |
| 3 層構造 | 64 | 0.037 | 24.08 | 23.58 |
| 3 層構造 | 192 | 0.013 | 28.30 | 27.78 |
| 3 層構造 | AE 単体 | — | 41.91 | 41.33 |

相対誤差は，平均を引いた学習特徴量 $`\mathbf Z - \mathbf 1 \boldsymbol\mu^\top`$ に対する $`\|\mathbf Z - \mathbf 1 \boldsymbol\mu^\top - \mathbf A \mathbf V^\top\|_F^2 / \|\mathbf Z - \mathbf 1 \boldsymbol\mu^\top\|_F^2`$ である．

- 全ての条件で，全てのパターンが使われた（使われたパターン数 = $`\tilde D`$）．
- 54 条件のうち 35 条件は目的関数の停滞で，19 条件は交互最適化の上限（100 回）で終了した．
- 3 層構造は相対誤差が Theis 構造の 1/5〜2/5 と小さいにもかかわらず，PSNR は低かった．相対誤差は構造ごとに特徴量の大きさと分布が異なるため，構造の間では比べられない．
- AE 単体の画質と VP-CAE の画質の差は，$`\tilde D = 192`$ でも Theis 構造で約 20 dB，3 層構造で約 14 dB あった．画質を決めているのは AE の画質ではなく，近似の誤差に対する Decoder の出力の変化と考えられる．ただし，この点は直接は検証していない．

**量子化なしの AE の復元画像．**
計画の評価に加えて，Encoder の出力 $`\mathbf z`$ をそのまま Decoder に入力した AE 単体の復元画像を，Kodak24 の全 24 枚で評価した（`programs/ex003_kodak_vpcae_theis/ae_only.py`）．
$`\mathbf z`$ は 32 bit の実数であり，ビットレートは定義されないため，この結果は参考値である．
Kodak24 の平均（3 seed の平均 ± 標準偏差）は，3 層構造で PSNR 41.33 ± 0.26 dB，SSIM 0.9895，MS-SSIM 0.9981，Theis 構造で PSNR 50.04 ± 0.17 dB，SSIM 0.9975，MS-SSIM 0.9997 であった．
24 枚全てで Theis 構造の PSNR が高く，差は 6.5〜10.8 dB であった．
PSNR が最も低い画像は，3 層構造で kodim08（37.28 dB），Theis 構造で kodim24（44.26 dB）であった．

![ae only kodim16](../outputs/ex003_kodak_vpcae_theis/figures/ae_only_kodim16.png)

図 3：量子化なしの AE の復元画像（kodim16，seed 0．拡大位置は 7 章の図 4 と同じ）．
全 24 枚の図は `figures/ae_only_all_crops.pdf`（拡大）と `figures/ae_only_all_full.pdf`（画像全体），画像ごとの PSNR は `figures/tables/ae_only_kodak_per_image.csv` にある．

- 拡大位置は，7 章の復元画像の比較と同じ規則（0.5 bpp で VP-CAE（Theis 構造）と CAE の二乗誤差の差が最大の 128×128 px）で画像ごとに決めた．
- どちらの構造でも，VP-CAE で現れた 8×8 画素ごとの色の付いたノイズは，24 枚のどの画像にも現れなかった．
- 3 層構造では，細かい模様がわずかにぼけ，色がにじんだ（例：kodim24 の木の葉）．Theis 構造は，多くの画像で原画像と目視では区別できなかった．
- 以上から，VP-CAE のノイズは AE 自体ではなく，$`\mathbf V \mathbf a`$ による近似で生じたことが確認できた．例えば kodim16 では，Theis 構造の AE 単体は 53.08 dB であるが，同じ AE の VP-CAE は 2.0 bpp で 30.00 dB であり，近似によって約 23 dB 下がった（いずれも seed 0）．

## 7. 復元画像

画像は，seed 0 の 0.5 bpp での VP-CAE（Theis 構造）と CAE の PSNR の差から機械的に選んだ．
差が平均（−6.12 dB）に最も近い kodim16（−5.84 dB），差が最も大きい kodim23（−9.79 dB），差が最も小さい kodim13（−2.42 dB）である．

![figure 5 kodim16](../outputs/ex003_kodak_vpcae_theis/figures/figure5_vpcae_kodim16.png)

図 4：kodim16 の復元画像の比較（128×128 px の拡大．列は左から原画像，VP-CAE（3 層構造），VP-CAE（Theis 構造），CAE，JPEG 2000，JPEG．各画像の下は実際の bpp と PSNR）．
kodim23，kodim13 の図と，画像全体の図は `figures/figure5_vpcae_{画像名}[_full].png` にある．

- VP-CAE は，8×8 画素（潜在の 1 位置）ごとに色の付いたノイズが現れた．低いビットレートほど強く，0.25〜0.5 bpp では物体の形が崩れた．
- 3 層構造のノイズは Theis 構造より強かった．
- 2.0 bpp でも，水面などの平坦な領域に粒状のノイズが残った．CAE，JPEG 2000，JPEG ではこのようなノイズはみられない．
- CAE，JPEG 2000，JPEG の bpp は，VP-CAE の bpp を超えない範囲で選んだ．CAE と JPEG は設定が離散的なため，VP-CAE より最大で約 0.1 bpp 低い設定になった（例：kodim16 の 1.0 bpp で CAE は 0.897 bpp）．
- kodim13 の 0.25 bpp では，0.25 bpp 以下になる CAE の設定がなかったため，CAE の欄は空欄（n/a）である．

## 8. 符号化と復号の時間

Kodak24 の 1 枚（768×512）の時間の中央値（GPU は RTX 3090，学習の終了後に計測）は次のとおりである．

| 構造 | Encoder [ms] | BCD（$`\tilde D = 16`$） [s] | BCD（$`\tilde D = 192`$） [s] | Decoder [ms] |
|---|:---:|:---:|:---:|:---:|
| Theis 構造 | 3.6〜6.6 | 0.036 | 0.823 | 3.0〜5.6 |
| 3 層構造 | 0.6〜0.8 | 0.036 | 0.805 | 3.8〜5.5 |

BCD の時間は $`\tilde D`$ にほぼ比例して増え，Encoder と Decoder より 1〜2 桁長かった（`figures/tables/timing_kodak_median.csv`）．

## 9. 考察

**ネットワークの構造の効果．**
Theis 構造にすることで，VP-CAE の PSNR は全てのビットレートで約 2.7 dB 上がった．
ただし，AE 単体での差（約 8 dB）の約 1/3 しか VP-CAE には反映されなかった．

**CAE との差の要因．**
同じ Theis 構造でも，VP-CAE は CAE より 6.5〜10.9 dB 低かった．
計画で予想した要因（エントロピー符号化の有無，レートの項の有無，アンサンブルの有無）に加え，本実験の結果は次の要因を示唆する．
AE は量子化を含まずに学習しているため，Decoder は Encoder の出力そのものしか入力として受け取っていない．
このため，$`\mathbf V \mathbf a`$ による近似の誤差に対して Decoder の出力が大きく変わり，8×8 画素ごとのノイズとして現れたと考えられる．
CAE は学習中から丸めた潜在を Decoder に入力しており，量子化の誤差を含む入力に適応している．
この説明は，AE 単体と VP-CAE の大きな差（14〜20 dB）や，AE 単体の復元画像にノイズが現れないこと（6 章）とは整合するが，近似の誤差に対する Decoder の感度は本実験では直接は検証していない．

**新規性の主張への影響．**
本実験の範囲では，固定長の VP-CAE はレート・歪み性能で既存手法に及ばない．
VP-CAE の利点を主張するには，レート・歪み性能ではなく，ビット誤りへの強さなど別の観点での比較が必要である．

## 10. 成果物

| 内容 | 保存先 |
|---|---|
| プログラム | `programs/ex003_kodak_vpcae_theis/`（量子化なしの AE の評価は `ae_only.py`），`tests/test_ex003.py` |
| AE | `outputs/ex003_kodak_vpcae_theis/ae_{theis,3layer}/lr0.0001_bs32/{seed}/` |
| 予備実験と設定の確認 | `outputs/ex003_kodak_vpcae_theis/prelim/` |
| VP-CAE の評価 | `outputs/ex003_kodak_vpcae_theis/vpcae_{theis,3layer}/Dt{D̃}/{seed}/` |
| 量子化なしの AE の評価 | `outputs/ex003_kodak_vpcae_theis/ae_{theis,3layer}/lr0.0001_bs32/{seed}/kodak_ae_only/`（per_image.csv，recon/） |
| 図と表 | `outputs/ex003_kodak_vpcae_theis/figures/` |
| 実行スクリプトとログ | `outputs/ex003_kodak_vpcae_theis/{run_train.sh,run_after_train.sh,*.log}` |

`visualize_result.ipynb` の末尾に ex003 のセル（学習曲線，予備実験）を追加した．
仮想環境に scikit-image 0.26.0 を追加し，`requirements_pytorch.txt` に記録した．

## 11. 未解決の論点と次に検討すべき候補

以下は本実験の結果から得た候補であり，いずれも未実施である．

1. **Decoder が近似の誤差に弱いという仮説の検証．** 例えば，AE の潜在に同程度の大きさのノイズを加えたときの PSNR の低下を調べる．計画の段階で除外した Decoder の追加学習も，この仮説を確かめる手段になる．
2. **近似の誤差に強い AE の学習．** 例えば，学習中に潜在へノイズを加える方法は，勾配の近似を用いずに Decoder を誤差に慣らすことができる．
3. **ビット誤りの実験．** VP-CAE の利点として想定している，ビット誤りの影響が局所にとどまる性質を，CAE や二値 CAE と比べる．
4. **同じネットワークの二値 CAE との比較．** 固定長の符号どうしで量子化の方式を比べる．
5. 論文の JPEG 2000 は計測値より PSNR で 0.6〜1.4 dB 低い（表 2 の範囲）．VP-CAE の結論はどちらの値と比べても変わらない．
6. seed は 3 個であり，再現 CAE は seed 0 のみである．

## 12. 発表スライド

本報告の内容を，研究室のゼミ（先生と研究室のメンバー，前回までの VP-CAE の説明を聞いていることを前提とする）向けの発表スライドにまとめた．
`slides/20261207_vpcae_theis/slides_vpcae_theis_20261207.pptx`（PDF も同じフォルダ）であり，本編 16 枚と補足 3 枚の計 19 枚である．
結果のスライド（8，9 枚目）には，PSNR に加えて SSIM と MS-SSIM の曲線と数値を載せた．
各スライドに発表者ノートを付けた．
スライド用の図と数値は `programs/slides/make_ex003_figures.py` で `outputs/ex003_kodak_vpcae_theis/figures/slides/` に作り，スライドは `programs/slides/build_ex003_slides.py` で作る．
スライドの比較手法の値は，本報告の表 2 と同じく再現実装の計測値（Toderici et al. のみ論文値）である．
pptx-render による PDF で，文字のはみ出しと重なりがないことを確認した．
発表時間は指定されていないため，1 枚 1 分程度で本編 15 分前後を想定した．
