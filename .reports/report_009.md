# report_009：BFR-CAE の改良候補 α の探索

## 1. 目的と範囲

本報告は，既存の BFR-CAE を基盤とする改良候補（追加技術 $`\alpha`$）を，画像圧縮，デジタル JSCC，通信路符号化，誤り耐性学習の先行研究から幅広く探索した結果である．目的は，BER = 0 の復元画質とビット反転耐性を改善することである．

- 基盤 B0：2 項損失 + 代数的 XOR（`bfr_cae_fixed_xor`）．別の基盤モデルへの移行は検討しない．
- 範囲：report_008 の $`\alpha_1`$〜$`\alpha_5`$ に加えて，新たな候補を探索する．各候補を比較し，優先順位を付けた 8 案と，最初に行う予備実験を提案する．コードの変更と学習は行っていない．
- 評価の観点：送信ビット数は原則として 2 bpp を維持する．各候補について，次を区別する．
  - B0 との差分を切り分けられるか
  - 単なる既存技術の追加か，技術的な独自性を持つ改良か
  - 実験的な有効性の見込みと学術的な新規性の可能性（両者は別々に評価する）

論文の実在と要旨の内容は，arXiv の要旨ページ，会議・学会の書誌，または関連研究マップ（Image Coding Map）のデータで確認した．要旨に書かれていない方法の詳細は「未確認」と明記する．

## 2. BFR-CAE の構造，既知の課題，導入済みの技術

### 2.1 構造

既存実装（`programs/ex001_div2k_bfr_cae/`）の構造は次のとおりである．

- Encoder と Decoder：いずれも 1/4 解像度の残差ブロックを 3 個ずつ持つ．総パラメータ数は 3,283,212，演算量は 256×256 画像あたり Encoder 約 9.9 GFLOPs，Decoder 約 11.1 GFLOPs である．
- 潜在：GroupNorm と Sigmoid の後，しきい値 0.5 で二値化した $`\hat z \in \{0, 1\}^{128 \times H/8 \times W/8}`$（2 bpp）．エントロピー符号化と通信路符号は用いない．
- 通信路：BSC（$`\tilde z = \hat z \oplus m`$）．
- B0 の目的関数：$`(\mathrm{MSE}(x, \hat x) + \mathrm{MSE}(x, \tilde x)) / 2`$．BSC の逆伝播は $`1 - 2m`$ とする．

### 2.2 既知の課題

order_003〜007 で判明した課題を K1〜K7 とする．

- **K1：クリーン画質と BER 特化の両立が難しい．** 1 項損失は一致 BER の画質を高めるが，Train BER ≥ 0.04 で Test BER = 0 の PSNR が 2 項より平均 0.9 dB 低い．B0（2 項）はクリーン画質を保つが，一致 BER の PSNR はクリーン画質より 0.08〜0.70 dB 低い．
- **K2：run ごとのばらつきが大きい．** ReduceLROnPlateau の減衰時期の違いで，一致 BER の PSNR に 0.1〜0.3 dB の差が生じる（減衰時期と PSNR の相関は 0.65〜0.88）．
- **K3：未収束である．** 200 エポックでも Validation 損失は改善を続けている（175→200 で平均 1.7%）．
- **K4：2 項の PSNR が Train BER に対して非単調である．** 3 seed の平均でも，0.03→0.04 と 0.07→0.08 で上昇する．
- **K5：BER の不一致に対応できない．** 1 つのモデルは 1 つの Train BER に対して学習される．1 項は Test BER が Train BER に近いときに PSNR が最大となる．
- **K6：誤りの検出と訂正の構造を持たない．** 受信側は反転したビットの位置を知る手段を持たず，Decoder が暗黙に対処している．
- **K7：反転の影響の空間的な広がりを制御していない．** Decoder の受容野を通じて，1 ビットの誤りが周辺の画素へ広がる．

### 2.3 導入済みの技術

- 残差ブロック（Encoder と Decoder に 3 個ずつ）
- 二値化と出力クリップの STE
- BSC の逆伝播の XOR 方式
- 2 項 / 1 項の目的関数
- 学習 BER の一様抽出（`bfr_cae_uniform`，$`p \sim U[0, p_{\max}]`$．実装済みだが order_005 以降の比較には用いていない）
- 手法間で反転マスク系列を揃える専用の乱数生成器
- 継続学習の機構

## 3. Image Coding Map のパターン表の確認

関連研究マップのデータ（GitHub `koki01150124/image-coding-map` の `data/patterns.json` と `data/nodes/` の 44 ノード）から，各方式の「採用技術」を集計した．BFR-CAE と同じく「二値の潜在符号の直接伝送」と「通信路のモデルを含む学習」を採用する方式は，次の 4 件である．

| 方式 | 年 | 改良パターン | 採用技術 |
| :-- | :-: | :-- | :-- |
| NECST | 2018 | 通信路を含む共同学習，計算量の削減 | 学習型の符号化器・復号器，VAE，二値潜在，通信路を含む学習 |
| IABF | 2020 | 誤りへの頑健性 | 上記に加えて敵対的学習 |
| BlindSC | 2025 | 通信路条件への適応 | 二値潜在，デジタル変調，通信路を含む学習 |
| BFR-CAE | 2026 | 通信路を含む共同学習，誤りへの頑健性 | 量子化の近似，二値潜在，通信路を含む学習 |

この 4 件には，次の採用技術を組み合わせた方式が無い．

- 誤り訂正符号
- コンテキストモデル（空間・チャネル方向）
- 注意機構・Transformer
- 確率的・逐次的な通信路復号
- ハイパープライア
- 符号帳・ベクトル量子化

ただし，このマップは 44 ノードのみを収録している．空白はマップに収録されていないことを示すだけで，新規性の証拠ではない．実際に，4 章で調査した先行研究の多くはマップの外にある．具体的には，ISEC（反復復号），ECCT（符号の Transformer 復号），Split DeepJSCC（ビットの重要度），CAVQ（通信路を考慮した VQ）である．マップは「組み合わせの候補を発想する道具」として用い，新規性の判断は 6 章で個別に行う．

## 4. 探索した候補

### 4.1 候補の一覧と比較

探索した 14 候補を表 1 に示す．C1〜C5 は report_008 の $`\alpha_1`$〜$`\alpha_5`$ に対応する．難易度と計算量は B0 に対する相対値である．

| 候補 | 内容 | 狙う課題 | 2 bpp | 実装難易度 | 追加計算量（学習 / 推論） | 区分 |
| :-- | :-- | :-- | :-: | :-: | :-- | :-- |
| C1（$`\alpha_1`$） | 残差ブロックの増設・注意付き残差ブロック | 復元画質全般 | 維持 | 低 | +20〜30% / +20〜30% | 既存技術の追加 |
| C2（$`\alpha_4`$） | 反転ビットを明示的に推定する潜在修復モジュール | K6 | 維持 | 中 | +10〜20% / +10〜20% | 独自性の余地あり |
| C3 | 再符号化の整合性による反復復号（受信側のみ） | K6，K5 | 維持 | 低〜中 | なし / 反復回数 × (E + D) | 独自性の余地あり |
| C4 | 2 bpp 内に小さな線形符号のパリティを埋め込み，シンドロームを Decoder に与える | K6 | 維持（情報ビットは減る） | 中 | 小 / 小 | 独自性の余地あり |
| C5（$`\alpha_5`$） | 誤り耐性型 VQ（通信路を考慮した符号帳とインデックス割り当て） | K1，K6 | 維持 | 高 | 中 / 小 | 既存技術の転用 |
| C6 | Gray 符号による多ビットのスカラー量子化（例：64 チャネル × 2 ビット） | K1，K7 | 維持 | 中 | 小 / 小 | 既存技術の転用（独自性は組み合わせ次第） |
| C7（$`\alpha_2`$） | ビット反転感度正則化（単一ビット・敵対的） | K1 | 維持 | 低〜中 | +30〜50% / なし | 敵対的版は既存技術 |
| C8（$`\alpha_3`$） | 誤り局所化正則化 | K7 | 維持 | 中 | +30% / なし | 独自性の余地あり |
| C9 | クリーン経路を教師とする反転経路の整合性学習（自己蒸留） | K1 | 維持 | 低 | 小 / なし | 判断保留 |
| C10 | BER を条件とする Decoder（チャネル注意・FiLM）と複数 BER での学習 | K5，K1 | 維持（BER は既知と仮定） | 低〜中 | 小 / 小 | 既存技術の転用 |
| C11 | 二値化の改良（確率的二値化，ソフトからハードへの段階的な切り替え） | 復元画質，STE の勾配の誤差 | 維持 | 低 | なし / なし | 既存技術の追加 |
| C12 | 画像領域の後処理による修復（CNN または拡散モデル） | K6（画像側） | 維持 | 中〜高 | 大 / 大 | 既存技術の追加 |
| C13 | 2 項 / 1 項の重みの連続化（$`\lambda`$ による内挿）と，期待値をとる BER の分布 | K1 | 維持 | 低 | なし / なし | 既存技術の追加（目的関数の調整） |
| C14 | 学習率スケジュールの固定，重みの指数移動平均（EMA），長期学習 | K2，K3 | 維持 | 低 | 小 / なし | α ではなく共通基盤の改善 |

次の 2 つは候補から除外した．

- インターリーブ（ビットの並べ替え）：BSC の反転は独立同分布なので，並べ替えても誤りの統計は変わらない．
- 符号化率の低い既存の通信路符号との連結（分離設計 SSCC）：B0 の基盤を変えることになる．

### 4.2 C2：潜在修復モジュール（$`\alpha_4`$）

- 仕組み：Decoder の前段に修復ネットワーク $`R`$ を置く．
  - 入力：受信した $`\tilde z`$
  - 出力：各ビットの反転確率 $`q = R(\tilde z)`$
  - Decoder への入力：補正した軟判定値 $`z' = \tilde z (1 - q) + (1 - \tilde z) q`$
  - 損失：再構成誤差に，反転マスクに対する二値交差エントロピー $`\mathrm{BCE}(q, m)`$ を加える．
- 導入方法：`model.py` に $`R`$（1/8 解像度の膨張畳み込みの残差ブロック数個）を追加し，`train.py` に検出損失を追加する．
- 効果の仮説：高 BER で一致 BER の PSNR を改善する．クリーン画質への影響は小さい（反転が無ければ $`q \approx 0`$ を学習する）．
- 比較方法：B0，容量を揃えた Decoder（C1），検出損失なしの $`R`$ の 3 条件と比較し，「明示的な検出」の効果を切り分ける．

### 4.3 C3：再符号化の整合性による反復復号

- 仕組み：受信側で次の手順を行う．
  1. $`\tilde x = D(\tilde z)`$ を復元し，学習済みの Encoder で再符号化して $`z^{(1)} = E(\tilde x)`$ を得る．
  2. 受信ビット $`\tilde z`$ と $`\mathrm{bin}(z^{(1)})`$ が一致せず，かつ Encoder の出力の確信度 $`|z^{(1)} - 0.5|`$ が大きいビットを，反転の疑いがあるビットとする．
  3. 疑いのあるビットを反転（または軟判定値に置換）して再び復号する．これを $`T`$ 回繰り返す．
  - 学習を追加しない受信側のみの手法である．また，送信側（Encoder）は受信側にも存在すると仮定する．
- 導入方法：評価用のスクリプトのみで実装できる．学習済みの B0 をそのまま用いる．
- 効果の仮説：Encoder は自然画像の像から一貫した潜在を出力するように学習されている．このため，反転ビットによる不整合を検出できる可能性がある．効果は低〜中 BER で大きく，高 BER では再符号化そのものが誤るため小さくなると予想する．クリーン画質は，反転の疑いが誤検出されない限り変わらない．
- 比較方法：同じ B0 のチェックポイントで $`T = 0`$（通常の復号）と比較する．学習が不要なので，B0 との差分を完全に切り分けられる．追加の指標は反転ビットの検出の適合率と再現率である．

### 4.4 C4：パリティの埋め込みとシンドロームを用いる復号

- 仕組み：各空間位置の 128 ビットのうち $`r`$ ビット（例：$`r = 8`$〜$`16`$）を，残りの $`128 - r`$ ビットに対する固定の線形ブロック符号（例：短縮ハミング符号の組み合わせ）のパリティとする．受信側ではシンドローム $`s = H \tilde z`$ を計算し，Decoder（または C2 の $`R`$）の追加入力とする．
  - 送信ビット数は 2 bpp のままで，情報源の情報量は $`(128 - r) / 128`$ に減る．
  - パリティはクリーン経路では冗長であり，Encoder はパリティを出力しない（符号化は固定の演算）．
- 導入方法：`model.py` に符号化と復号の固定行列を追加し，Encoder の出力チャネル数を $`128 - r`$ にする．
- 効果の仮説：シンドロームは反転の存在と位置の手掛かりを与える．このため，情報ビットを減らす損失を上回る耐性の改善が得られる可能性がある．BER = 0 の画質は情報ビットの減少分だけ低下すると予想する（同じ構造の $`C = 120`$ の CAE の画質で上限を見積もれる）．
- 比較方法：B0，同じ情報ビット数の B0（$`C = 128 - r`$，パリティなし），同じ情報ビット数で 2 bpp まで繰り返し符号を加えた条件と比較する．

### 4.5 C6：Gray 符号による多ビットのスカラー量子化

- 仕組み：128 個の二値チャネルの代わりに，64 チャネルをそれぞれ 4 値（2 ビット）に量子化し，Gray 符号でビットに写像する．1 ビットの反転は隣接する量子化値への変化（Gray 符号の性質）またはより大きな変化となる．Encoder と Decoder は，その誤りの構造に合わせて学習される．
- 導入方法：`model.py` の二値化を多値の量子化（STE）と Gray 写像に置き換え，BSC はビット単位のまま適用する．
- 効果の仮説：多値の潜在は二値より量子化誤差が小さい（Learning Content-Weighted Deep Image Compression の報告．検索結果の要約による確認で本文は未確認），クリーン画質を改善する可能性がある．一方で，上位ビットの反転は大きな誤差になるため，耐性は悪化する可能性がある．C4 と組み合わせて上位ビットを優先的に保護する（不均一誤り保護）ことが自然な発展である．
- 比較方法：B0 と同じ 128 ビット/位置で比較する．自然二進符号の写像と Gray 写像を比較して，写像の効果を切り分ける．

### 4.6 C9：クリーン経路を教師とする整合性学習

- 仕組み：反転経路の出力 $`\tilde x`$ を原画像 $`x`$ だけでなく，同じモデルのクリーン復元 $`\hat x`$（勾配停止）や，Decoder の中間特徴にも近づける．損失は $`\mathcal L = \mathcal L_{\mathrm{B0}} + \lambda \| \phi(\tilde z) - \mathrm{sg}[\phi(\hat z)] \|^2`$ とする．ここで $`\phi`$ は Decoder の中間特徴，$`\mathrm{sg}`$ は勾配停止である．
- 導入方法：`train.py` の損失のみを変更する．
- 効果の仮説：1 項損失のようにクリーン経路を捨てることなく，反転経路の歪みを Decoder の内部で吸収させる．この結果，K1 のクリーン画質と耐性の両立が改善すると予想する．
- 比較方法：B0 と比較する．$`\lambda`$ は DIV2K Validation で 3 値から選ぶ．

### 4.7 C10：BER を条件とする Decoder

- 仕組み：Decoder の特徴を，BER $`p`$ を入力とするチャネル注意（ADJSCC が SNR を用いる方式と同様）で調整する．1 つのモデルを複数の BER で学習する．
- 前提：受信側が BER を知っていると仮定する．実運用では推定が必要であり，C2 の $`q`$ の平均から推定することも可能である．
- 効果の仮説：1 つのモデルで各 BER に特化でき，K5 の不一致を解消する．BER 0 の入力ではクリーン画質に近づく．
- 比較方法：Train BER ごとに個別に学習した B0（order_006 の結果）と，条件付けなしで複数 BER を学習した B0（`bfr_cae_uniform` に相当）と比較する．

### 4.8 その他の候補の要点

- C1（$`\alpha_1`$），C5（$`\alpha_5`$），C7（$`\alpha_2`$），C8（$`\alpha_3`$）：方式の詳細は report_008 の 4 章に記載したとおりである．C1 は新規性を主張する候補ではなく，C2 と C4 の容量の対照条件として必ず行う．
- C11：確率的二値化と，ソフトな量子化から段階的にハードな量子化へ移す学習（Agustsson et al.）は，STE の勾配の誤差を減らし，クリーン画質を改善する可能性がある．既存技術の追加である．
- C12：拡散モデルによる画像領域の修復（Yilmaz et al.，DiffJSCC）は知覚品質を重視しており，PSNR の改善は保証されない．計算量も大きい．画像領域の小さな CNN による修復は，Decoder の容量の増加（C1）と区別しにくい．
- C13：2 項と 1 項の間を $`\lambda`$ で内挿する目的関数 $`\lambda \mathrm{MSE}(x, \hat x) + (1 - \lambda) \mathrm{MSE}(x, \tilde x)`$ は，K1 の両立点を探す簡便な方法である．新規性はないが，C9 などの効果がこの単純な調整で再現できないことを示す対照条件として有用である．
- C14：学習率スケジュールの固定と EMA は K2 と K3 を緩和する．全候補の比較の前提となる共通基盤であり，α としては扱わない．

## 5. 先行研究との対応

表 2 に，候補ごとの関連論文と，共通点・相違点を示す．公開年は初出（arXiv の初版）とし，会議・論文誌は確認できたもののみ記す．

| 候補 | 論文（公開年，URL） | 主要な貢献（要旨から確認） | 共通点 | 相違点・未確認事項 |
| :-- | :-- | :-- | :-- | :-- |
| 基盤 | Choi et al., Neural Joint Source-Channel Coding（2018，ICML 2019，https://arxiv.org/abs/1811.07557） | 離散 VAE で圧縮と誤り訂正を同時に学習し，雑音を加えた潜在で通信路を模擬した | 二値潜在 + BSC の共同学習 | 主な対象は小規模画像 |
| C1 | Theis et al., Lossy Image Compression with Compressive Autoencoders（2017，http://arxiv.org/abs/1703.00395） | 残差ブロックを持つ圧縮用の自己符号化器 | 既存 CAE の構造 | 通信路の誤りは扱わない |
| C1 | Cheng et al., Learned Image Compression With Discretized Gaussian Mixture Likelihoods and Attention Modules（CVPR 2020，https://doi.org/10.1109/cvpr42600.2020.00796） | 注意モジュールと残差ブロック | 注意付き残差ブロック | エントロピー符号化を用いる |
| C2 | Wang et al., ResiComp（2025，IEEE TCSVT 採録，https://arxiv.org/abs/2502.10812） | マスク Transformer で潜在の文脈をモデル化し，エントロピーモデルと欠損補完を兼用した | 潜在の文脈で破損した潜在を修復する | 通信路はパケット損失（位置既知の消失）であり，位置不明のビット反転ではない |
| C3 | Lee et al., Deep Joint Source-Channel Coding with Iterative Source Error Correction（ISEC，2023，AISTATS 2023，https://arxiv.org/abs/2302.09174） | Deep JSCC の Encoder / Decoder の組と，ニューラルな雑音除去器による事前分布の勾配の近似を用いて，受信した符号語を反復的に MAP 推定へ更新した | Encoder / Decoder の組を用いた受信側の反復的な誤り訂正 | 通信路が連続値（AWGN）か二値かは要旨からは未確認．符号語の勾配による更新であり，二値潜在のビット単位の判定とは異なる可能性がある（本文未確認） |
| C4 | Choukroun and Wolf, Error Correction Code Transformer（ECCT，2022，https://arxiv.org/abs/2203.14966） | 線形符号の軟判定復号に Transformer を用い，符号の構造をマスク付き自己注意で組み込んだ | 線形符号の構造を学習型の復号器に与える | 通信路符号の単独の復号器であり，画像の情報源符号化と組み合わせていない．入力にシンドロームを用いるかは要旨からは未確認（二次資料ではシンドロームを用いると記載） |
| C4 | Tung et al., Multi-level Reliability Interface for Semantic Communications over Wireless Networks（Split DeepJSCC，2024，https://arxiv.org/abs/2407.05487） | 多段階の信頼度を持つインタフェースで，学習型の情報源と通信路の写像を分けて設計した | 学習型の情報源符号と通信路の保護の分担 | インタフェースが BSC の並びであることは二次資料による（要旨からは未確認） |
| C5 | Farvardin, A Study of Vector Quantization for Noisy Channels（1990，IEEE Trans. Inf. Theory，https://doi.org/10.1109/18.53739） | 雑音のある通信路向けの VQ とインデックス割り当て | 通信路誤りを考慮した VQ | 古典的な設計 |
| C5 | Meng et al., Channel-Aware Vector Quantization for Robust Semantic Communication on Discrete Channels（CAVQ，2025，https://arxiv.org/abs/2510.18604） | 通信路の遷移確率を量子化に組み込み，取り違えやすい記号を意味の近い符号語に対応づけた | 学習型 VQ の符号帳に通信路を反映する | 変調を含む意味通信が対象 |
| C5 | Shin et al., ESC-MVQ（2025，https://arxiv.org/abs/2504.11709） | 学習可能な反転確率を持つ並列 BSC で，複数の VQ 符号帳を学習した | VQ + BSC の共同学習 | 変調と電力の適応を含む |
| C6 | Kong and Zhang, Learning-Based Interface for Semantic Communication with Bit Importance Awareness（2025，https://arxiv.org/abs/2507.12850） | Split DeepJSCC のビット単位のインタフェースの母数を学習可能にし，ビットの重要度を指定できるようにした | ビット位置ごとの重要度 | Gray 写像は扱わない．学習される重要度の詳細は要旨からは未確認 |
| C6 | Farvardin（C5 と同じ） | 二値インデックスの割り当て | 反転時の誤差を小さくする写像 | VQ のインデックスの写像であり，スカラー量子化の Gray 写像ではない |
| C7 | Song et al., Infomax Neural Joint Source-Channel Coding via Adversarial Bit Flip（IABF，2020，AAAI 2020，https://arxiv.org/abs/2004.01454） | 相互情報量の最大化と敵対的な枠組みによる復号器の正則化で NECST の頑健性を改善した | ビット反転に対する復号器の正則化 | 反転するビットの選び方は要旨からは未確認 |
| C8 | Deng et al., BitFlat（2026，https://arxiv.org/abs/2610.25682） | 拡散型圧縮のビット列を独立な固定幅の単位に分け，誤りをその単位内に限定した | 誤りの影響の局所化 | ビット列の設計による局所化であり，学習時の正則化ではない |
| C8 | Vaisman et al., On the Robustness of Diffusion-Based Image Compression to Bit-Flip Errors（2026，AIGENS @ CVPR 2026，https://arxiv.org/abs/2604.05743） | 拡散型圧縮のビット反転耐性を評価し，頑健な変種を提案した | ビット反転の伝搬の抑制 | 頑健な変種の方式は要旨からは未確認 |
| C9 | Ding et al., Large-Scale Model Enabled Semantic Communication Based on Robust Knowledge Distillation（2025，https://arxiv.org/abs/2508.02148） | 大規模モデル（教師）から小規模な符号化器（生徒）への 2 段階の頑健な蒸留 | 蒸留による通信路への頑健性 | 教師は大規模モデルであり，同じモデルのクリーン経路ではない．クリーン経路を教師とする JSCC の研究は調査の範囲では見つからなかったが，用語の違いによる見落としの可能性がある |
| C10 | Xu et al., Wireless Image Transmission Using Deep Source Channel Coding With Attention Modules（ADJSCC，2020，IEEE TCSVT 2021，https://arxiv.org/abs/2012.00533） | SNR に応じてチャネル方向のソフトな注意で特徴を調整し，1 つのモデルで複数の SNR に対応した | 通信路条件を条件とする特徴の調整 | アナログ型の JSCC（SNR）であり，BSC の BER ではない |
| C10 | Park et al., Joint Source-Channel Coding for Channel-Adaptive Digital Semantic Communications（2023，https://arxiv.org/abs/2311.08146） | 二元対称消失通信路の母数を多様な分布から抽出して学習した | 複数の通信路条件での学習 | 消失を含む通信路と変調の適応 |
| C11 | Agustsson et al., Soft-to-Hard Vector Quantization for End-to-End Learning Compressible Representations（2017，NeurIPS 2017，https://arxiv.org/abs/1704.00648） | ソフトな量子化とエントロピーの近似を段階的に離散化する学習 | 量子化の学習の改善 | 通信路の誤りは扱わない |
| C11 | Toderici et al., Variable Rate Image Compression with Recurrent Neural Networks（2015，https://arxiv.org/abs/1511.06085） | 再帰型ネットワークによる可変レートの画像圧縮 | 二値の潜在 | 確率的二値化の使用は要旨からは未確認 |
| C12 | Yilmaz et al., High Perceptual Quality Wireless Image Delivery with Denoising Diffusion Models（2023，INFOCOM 2024 Workshops，https://arxiv.org/abs/2309.15889） | DeepJSCC で値域空間を送り，受信側の拡散モデルで零空間を段階的に復元した | 受信側の生成的な修復 | アナログ型の JSCC で，知覚品質を重視する |
| C12 | Wu et al., CDDM: Channel Denoising Diffusion Models for Wireless Semantic Communications（2023，https://arxiv.org/abs/2309.08895） | 通信路の等化の後に拡散モデルで通信路雑音を除去した | 受信信号の雑音除去 | 連続値の信号が対象 |

## 6. 実験的な有効性と学術的な新規性の評価

表 3 に，2 つの評価を分けて示す．有効性の見込みは，既知の課題（K1〜K7）と B0 の構造からの推論であり，実験による確認ではない．

| 候補 | 実験的な有効性の見込み | 根拠 | 学術的な新規性の可能性 | 根拠と未確認事項 |
| :-- | :-: | :-- | :-: | :-- |
| C1 | 中 | 容量の増加はクリーン画質と耐性を一様に改善しうる | 低 | 標準的な構成であり，既存 CAE も採用している |
| C2 | 中〜高 | 反転ビットの検出が可能なら，高 BER での改善が大きい | 中 | 消失の修復（ResiComp）とは異なり，位置不明の反転を明示的に推定する．Decoder の暗黙の対処との差を示す必要がある |
| C3 | 中（低〜中 BER） | 学習なしで導入でき，Encoder の整合性で検出できる可能性がある | 中 | ISEC が受信側の反復的な誤り訂正を提案している．二値潜在でビット単位の判定を行う点に差別化の余地があるが，ISEC の通信路と更新の方式は本文未確認 |
| C4 | 中 | シンドロームは確実な検出の手掛かりとなるが，情報ビットの減少と相殺する | 中〜高 | 学習型の通信路復号（ECCT）と多段階の信頼度（Split DeepJSCC）はあるが，固定長の二値潜在の中に小さな代数的符号を埋め込み，画像の Decoder がシンドロームを直接用いる構成は，調査の範囲では見つからなかった（新規性の証拠ではない） |
| C5 | 不確実 | インデックスの反転は大きな誤差となる | 低 | COVQ，CAVQ，ESC-MVQ と実質的に同じ考え方 |
| C6 | 不確実（クリーン画質は改善の可能性） | 多値化は量子化誤差を減らすが，上位ビットの反転に弱い | 中（C4 との組み合わせで） | Gray 写像とビットの重要度の考え方は既存．学習型の固定長潜在で Gray 写像と BSC を組み合わせた比較は見つからなかった |
| C7 | 低〜中 | B0 はすでにランダムな反転で学習している | 低（敵対的版）〜判断保留（単一ビット版） | IABF の本文（反転するビットの選び方）が未確認 |
| C8 | 不確実 | 局所化が PSNR を悪化させる対立仮説がある | 中 | ビット列の設計による局所化（BitFlat）とは異なる，学習時の正則化 |
| C9 | 中 | K1 の両立に直接作用する | 判断保留 | 蒸留は一般的な技術．クリーン経路を教師とする形の先行例の追加調査が必要 |
| C10 | 中（不一致条件で高） | ADJSCC の SNR 適応と同様の効果が見込める | 低 | 条件付けの考え方は ADJSCC と実質的に同じ．BSC の BER に適用した点のみが異なる |
| C11 | 低〜中 | STE の誤差の軽減 | 低 | 既存技術 |
| C12 | 低（PSNR） | 知覚品質向けであり，計算量が大きい | 低 | 既存技術 |
| C13 | 低〜中 | 1 項と 2 項の間の両立点を探せる | 低 | 目的関数の調整 |
| C14 | 中（ばらつきの低減） | K2 の主因を除く | なし（α ではない） | 共通基盤 |

## 7. 優先順位付きの提案

有効性の見込み，新規性の可能性，B0 との差分の切り分けやすさ，実装難易度から，優先順位を付けた 8 案を提案する．C14（学習率スケジュールの固定など）は全案に先立つ共通基盤として扱う．C1 は新規性を主張しない対照条件として，C2 と C4 の前に行う．

| 順位 | 候補 | 位置づけ | 選定の理由 |
| :-: | :-- | :-- | :-- |
| 1 | C3：再符号化の整合性による反復復号 | 独自性の余地あり | 学習なしで既存の 200 エポックのチェックポイントに適用でき，B0 との差分を完全に切り分けられる．検出の可否が C2 と C4 の設計にも直接役立つ |
| 2 | C2：潜在修復モジュール（$`\alpha_4`$） | 独自性の余地あり | K6 に直接作用し，高 BER での改善が見込まれる．C1 を対照として「明示的な検出」の効果を示せる |
| 3 | C4：パリティの埋め込みとシンドローム | 独自性の余地あり | 新規性の可能性が最も高い．情報ビットを減らす損失が上回るかどうかは不確実であり，C3 の予備実験で検出の難しさを確認してから着手する |
| 4 | C9：クリーン経路を教師とする整合性学習 | 判断保留 | 損失の変更のみで K1 に作用する．C13（$`\lambda`$ の内挿）を対照に置く |
| 5 | C8：誤り局所化正則化（$`\alpha_3`$） | 独自性の余地あり | 新規性の可能性はあるが，効果の向きが不確実である．予備実験で誤差の広がりの実態を測ってから実施を判断する |
| 6 | C10：BER を条件とする Decoder | 既存技術の転用 | 新規性は低いが，K5 の不一致と 1 項の BER 特化を 1 つのモデルで扱える実用的な改良である |
| 7 | C6：Gray 符号による多ビット量子化 | 既存技術の転用（C4 との組み合わせで独自性） | クリーン画質の改善の可能性があり，C4 と組み合わせた不均一誤り保護へ発展できる |
| 8 | C1：Residual Block の増設（$`\alpha_1`$） | 既存技術の追加（対照） | 新規性はないが，C2 と C4 の容量の対照として必須である |

C5（誤り耐性型 VQ），C7（感度正則化），C11，C12，C13 は優先順位の対象外とした．理由は，先行研究との重複が大きいか，PSNR の改善が見込みにくいか，他の候補の対照条件として用いるのが適切なことである．

## 8. 最初に実施すべき予備実験

既存の 200 エポックの B0（`outputs/ex0014_div2k_bfr_cae_ep200/bfr_cae_fixed_xor/`，Train BER 0.05 と 0.10，seed 0〜2）を用いる．学習を伴わない 3 つの予備実験を最初に行うことを提案する．いずれも DIV2K Validation で行い，Kodak は候補の採否が決まった後の最終評価にのみ用いる．各実験は 1〜2 時間程度で実施できると見積もる．

- **P1：再符号化による反転ビットの検出（C3，C2，C4 の前提）**
  - 内容：$`\tilde z`$ と $`\mathrm{bin}(E(D(\tilde z)))`$ の不一致を反転の推定とし，実際の反転マスク $`m`$ に対する適合率と再現率を BER 0.01〜0.10 で測る．確信度 $`|z - 0.5|`$ のしきい値を変えた ROC 曲線も求める．
  - 次に，不一致かつ高確信度のビットを反転して再復号する．$`T = 1`$〜$`3`$ 回の反復で，一致 BER の PSNR が変わるかを測る．
  - 判定：検出の AUC が十分に高く，PSNR が改善すれば C3 を本実験へ進める．AUC が低ければ，Encoder 単独では検出できないことを意味し，C2（専用の検出器）と C4（シンドローム）の必要性の根拠となる．
- **P2：潜在の文脈からの反転の予測可能性（C2 の上限）**
  - 内容：B0 の Encoder を固定する．DIV2K Train の潜在に BSC を適用し，1/8 解像度の小さな畳み込みの検出器のみを学習する．DIV2K Validation で反転ビットの検出の AUC を測る．
  - 判定：検出器の学習のみなので数十分で終わる．C2 を本実装する前に，潜在の文脈がどの程度の情報を持つかを確認できる．
- **P3：単一ビット反転の影響の空間的な広がり（C8 と C6 の前提）**
  - 内容：B0 の Decoder で，1 ビットのみを反転したときの画素の誤差 $`D(\hat z \oplus e_i) - D(\hat z)`$ を，多数の位置 $`i`$ について測る．誤差のエネルギーのうち対応する 8×8 ブロックの外にある割合を求める．チャネルごとの感度の分布も求める．
  - 判定：ブロックの外の割合が小さければ C8 の改善の余地は小さい．チャネルごとの感度に大きな偏りがあれば，C4 と C6 の不均一な保護に根拠を与える．

これらの予備実験には評価用のスクリプトの追加が必要であり，次の order で実施する．あわせて，C14 として学習率スケジュールを固定した B0 の再学習（5 seed）を，本実験の比較の基準として準備することを推奨する．

## 9. 未解決の論点と次に検討すべき候補

- 本文を確認できていない先行研究がある．以下は優先順位の上位の候補の新規性の判断に直接関わるため，本文の確認が必要である．
  - ISEC の通信路の種類と更新の方式（C3）
  - ECCT の入力（シンドロームの使用）（C4）
  - Split DeepJSCC のインタフェースの定義（C4，C6）
  - IABF の反転するビットの選び方（C7）
- C3 は「送信側の Encoder を受信側でも使える」ことを前提とする．この前提は通信の対称な構成では自然だが，受信側の計算量が増える点を評価で示す必要がある．
- C4 は情報ビットを減らすため，比較を 2 bpp の総ビット数で行うか，情報ビット数で行うかを明確にする必要がある．本計画では総ビット数（2 bpp）での比較を主とする．
- C10 は受信側の BER の既知性を仮定する．推定の方法と，推定誤差の影響の評価が未検討である．
- C9 と C8 は，クリーン経路を教師とする JSCC の研究と，学習型の符号化における誤差の空間的な伝搬の研究について追加調査が必要である．
- 次の作業の候補は 2 つである．
  - 予備実験 P1〜P3 の実施（評価用のスクリプトの追加のみ）
  - 学習率スケジュールを固定した B0 の再学習

## 参考文献

- K. Choi et al., "Neural Joint Source-Channel Coding," ICML 2019, https://arxiv.org/abs/1811.07557
- L. Theis et al., "Lossy Image Compression with Compressive Autoencoders," 2017, http://arxiv.org/abs/1703.00395
- Z. Cheng et al., "Learned Image Compression With Discretized Gaussian Mixture Likelihoods and Attention Modules," CVPR 2020, https://doi.org/10.1109/cvpr42600.2020.00796
- S. Wang et al., "ResiComp: Loss-Resilient Image Compression via Dual-Functional Masked Visual Token Modeling," IEEE TCSVT, https://arxiv.org/abs/2502.10812
- C. Lee, X. Hu, and H.-S. Kim, "Deep Joint Source-Channel Coding with Iterative Source Error Correction," AISTATS 2023, https://arxiv.org/abs/2302.09174
- Y. Choukroun and L. Wolf, "Error Correction Code Transformer," 2022, https://arxiv.org/abs/2203.14966
- T.-Y. Tung et al., "Multi-level Reliability Interface for Semantic Communications over Wireless Networks," 2024, https://arxiv.org/abs/2407.05487
- W. Kong and W. Zhang, "Learning-Based Interface for Semantic Communication with Bit Importance Awareness," 2025, https://arxiv.org/abs/2507.12850
- N. Farvardin, "A Study of Vector Quantization for Noisy Channels," IEEE Trans. Inf. Theory, 36(4), 1990, https://doi.org/10.1109/18.53739
- Z. Meng et al., "Channel-Aware Vector Quantization for Robust Semantic Communication on Discrete Channels," 2025, https://arxiv.org/abs/2510.18604
- J. Shin et al., "ESC-MVQ: End-to-End Semantic Communication With Multi-Codebook Vector Quantization," 2025, https://arxiv.org/abs/2504.11709
- Y. Song et al., "Infomax Neural Joint Source-Channel Coding via Adversarial Bit Flip," AAAI 2020, https://arxiv.org/abs/2004.01454
- X. Deng et al., "BitFlat: Error-Localized Bitstream Design for Robust Diffusion Image Compression," 2026, https://arxiv.org/abs/2610.25682
- A. Vaisman, G. Pomerants, and R. Lapid, "On the Robustness of Diffusion-Based Image Compression to Bit-Flip Errors," AIGENS @ CVPR 2026, https://arxiv.org/abs/2604.05743
- K. Ding et al., "Large-Scale Model Enabled Semantic Communication Based on Robust Knowledge Distillation," 2025, https://arxiv.org/abs/2508.02148
- J. Xu et al., "Wireless Image Transmission Using Deep Source Channel Coding With Attention Modules," IEEE TCSVT 2021, https://arxiv.org/abs/2012.00533
- J. Park et al., "Joint Source-Channel Coding for Channel-Adaptive Digital Semantic Communications," 2023, https://arxiv.org/abs/2311.08146
- E. Agustsson et al., "Soft-to-Hard Vector Quantization for End-to-End Learning Compressible Representations," NeurIPS 2017, https://arxiv.org/abs/1704.00648
- G. Toderici et al., "Variable Rate Image Compression with Recurrent Neural Networks," 2015, https://arxiv.org/abs/1511.06085
- S. F. Yilmaz et al., "High Perceptual Quality Wireless Image Delivery with Denoising Diffusion Models," INFOCOM 2024 Workshops, https://arxiv.org/abs/2309.15889
- T. Wu et al., "CDDM: Channel Denoising Diffusion Models for Wireless Semantic Communications," 2023, https://arxiv.org/abs/2309.08895
- "Learning Content-Weighted Deep Image Compression," 2019, https://arxiv.org/abs/1904.00664（検索結果の要約による確認．著者と本文は未確認）
