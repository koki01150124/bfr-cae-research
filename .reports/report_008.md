# report_008：BFR-CAE に追加技術を導入する研究の計画

## 1. 目的と前提

本報告は，既存の BFR-CAE を基盤として追加技術 $`\alpha`$ を導入し，画像の復元性能とビット反転耐性を改善する研究の計画である．対象とする候補は次の 5 つである．

- $`\alpha_1`$：Residual Block
- $`\alpha_2`$：ビット反転感度正則化
- $`\alpha_3`$：誤り局所化正則化
- $`\alpha_4`$：潜在コンテキスト復号
- $`\alpha_5`$：誤り耐性型ベクトル量子化（Vector Quantization，VQ）

各 $`\alpha`$ について，研究仮説，実装方法，変更対象，計算負荷，評価方法を整理する．先行研究を調査して新規性を 3 段階に分類し，効果を切り分けるための実験計画と優先順位を示す．本報告では実装と学習は行っていない．

先行研究の調査では次の情報源を用いた．

- 関連研究マップ（`https://koki01150124.github.io/image-coding-map/`）が読み込むデータ．GitHub リポジトリ `koki01150124/image-coding-map` の `data/nodes/`（44 ノード）と `survey/library.json`（62 文献）である．
- Web 検索
- arXiv の要旨ページ

論文の実在と要旨の内容は，arXiv の要旨ページまたは書誌データベースで確認した．本文の方法の詳細まで確認できていないものは，その旨を 5 章に明記する．先行研究が見つからなかったことは，新規性の根拠としない．

## 2. 既存の BFR-CAE 実装の確認

既存実装（`programs/ex001_div2k_bfr_cae/`，コミット `4daf39e`）を確認した結果を以下に示す．

- **モデル構造（`model.py` の `CAE`）**
  - Encoder：5×5 stride-2 畳み込み 2 段，残差ブロック 3 個（1/4 解像度，128 チャネル，3×3 畳み込み 2 層），5×5 stride-2 畳み込みで潜在へ写像する．最後に GroupNorm(1, $`C`$) と Sigmoid を通す．
  - Decoder：サブピクセル畳み込みで 1/4 解像度へ拡大し，残差ブロック 3 個，サブピクセル畳み込み 2 段で元の解像度に戻す．出力は $`[0, 1]`$ へのクリップで，逆伝播は恒等写像のまま勾配を通す近似（Straight-Through Estimator，STE）とする．
  - 総パラメータ数：3,283,212（Encoder 1,505,280，Decoder 1,777,932）
  - 演算量（256×256 画像 1 枚）：Encoder 約 9.9 GFLOPs，Decoder 約 11.1 GFLOPs
- **二値化**：連続潜在 $`z \in (0, 1)^{C \times H/8 \times W/8}`$ をしきい値 0.5 で $`\hat z \in \{0, 1\}`$ に二値化する．逆伝播は STE である．エントロピー符号化は行わない固定長符号であり，$`C = 128`$ のとき 2 bpp となる．
- **通信路**：二元対称通信路（Binary Symmetric Channel，BSC）で，$`\tilde z = \hat z \oplus m`$，$`m \sim \mathrm{Bernoulli}(p)`$ とする．逆伝播は Abs 型（参照実装）と代数的 XOR 型（$`\partial \tilde z / \partial \hat z = 1 - 2m`$）の 2 方式がある．
- **損失関数**
  - CAE：$`\mathrm{MSE}(x, \hat x)`$
  - 2 項：$`(\mathrm{MSE}(x, \hat x) + \mathrm{MSE}(x, \tilde x)) / 2`$
  - 1 項：$`\mathrm{MSE}(x, \tilde x)`$
  - ここで $`\hat x = D(\hat z)`$，$`\tilde x = D(\tilde z)`$ である．
- **学習と評価の条件**
  - 学習データ：DIV2K Train 800 枚（128×128 パッチ）
  - 学習：Adam（$`10^{-4}`$），ReduceLROnPlateau（factor 0.3，patience 3），勾配クリップ 1.0，バッチ 32
  - 検証：DIV2K Validation 100 枚（検証 BER = 学習 BER，検証マスクの seed 1234）
  - 最終評価：Kodak 24 枚．Test BER は 0.00〜0.10，mask_seed は 0．
- **計算時間（RTX 3090）**：1 run あたり約 15 秒/エポック（単独）である．並列数 3 では 3 run 合計で約 36 秒/エポックとなり，100 エポックの 3 run が約 1 時間で終わる．並列数 6 は RAM 不足で異常終了した．

これまでの実験（order_005〜007）で得られた，計画に関わる結果は次のとおりである．

- 2 項 + XOR と 1 項 + XOR の差は Train BER ごとに符号が入れ替わり，30 組の平均で +0.09 dB にとどまる（200 エポック）．
- 1 項は，Train BER ≥ 0.04 で Test BER = 0 のクリーン画質が平均 0.9 dB 低い．
- 200 エポックでも Validation 損失は改善を続けている（175→200 で平均 1.7%）．
- 学習率が最初に減衰する時期は run ごとに大きく異なり，PSNR との相関は 0.65〜0.88 である．
- 同じ条件の seed 間で，一致 BER の PSNR に 0.1〜0.3 dB の差がある．

## 3. 不明点と比較上の問題

計画の前提に関わる不明点と比較上の問題を以下に示す．

- **$`\alpha_1`$ はすでに部分的に導入されている．** 既存の CAE は Theis et al. の Compressive Autoencoder と同様に，Encoder と Decoder に残差ブロックを 3 個ずつ持つ．したがって $`\alpha_1`$ は「残差ブロックの導入」としては成立しない．「残差ブロックの増設・配置の変更・注意機構付き残差ブロックへの置換」として定義し直す必要がある．
- **$`\alpha_1`$ と $`\alpha_4`$ はモデルの容量を変える．** パラメータ数と演算量が増えるため，改善が技術そのものの効果か容量の増加かを区別できない．同程度にパラメータを増やした対照条件（Decoder の幅または段数を増やした条件）が必要である．
- **$`\alpha_4`$ と既存 Decoder の機能は重なる．** 既存 Decoder は先頭の 3×3 畳み込み以降で近傍の潜在を参照している．このため，BFR-CAE の学習自体が潜在コンテキストを用いた誤りへの対処をすでに暗黙に学んでいる．$`\alpha_4`$ は「Decoder の前段に，反転ビットの推定を明示的な目的とする修復モジュールを置く」と定義し，暗黙の場合との差を検証する必要がある．
- **$`\alpha_5`$ は送信ビット数の数え方を変える．** 二値潜在では 1 ビットが 1 チャネルに対応するが，VQ では $`M`$ 個の部分ベクトルがそれぞれ $`\log_2 K`$ ビットのインデックスとなる．2 bpp に揃えるには，8×8 画素あたり $`M \log_2 K = 128`$ ビットとする（例：$`M = 16`$，$`K = 256`$）．また，インデックスの 1 ビットの反転は任意の別の符号語への置換となるため，二値潜在のビット反転とは誤りの性質が異なる．BSC のビット単位の BER を揃えても，インデックスあたりの誤り率は $`1 - (1 - p)^{\log_2 K}`$ となる点を明記して比較する．
- **基盤とする BFR-CAE の版が未確定である．** 候補は 2 項 + XOR と 1 項 + XOR である．目的は復元性能（クリーン画質）とビット反転耐性の両方の改善である．1 項はクリーン画質を犠牲にして BER に特化することが判明している．このため，本計画では 2 項 + XOR を基盤 B0 とすることを推奨する．
- **ハイパーパラメータの調整予算を揃える必要がある．** $`\alpha_2`$ と $`\alpha_3`$ は正則化の重み $`\lambda`$ を持ち，$`\alpha_5`$ は $`K`$ と $`M`$ を持つ．DIV2K Validation で調整する回数を全 $`\alpha`$ で揃えないと，調整の多い候補が有利になる．
- **run ごとのばらつきが見込まれる改善量と同程度である．** ReduceLROnPlateau による学習率減衰の時期の違いが 0.1〜0.3 dB の差を生んでいる．各 $`\alpha`$ の改善量がこれと同程度である可能性が高い．比較では学習率のスケジュールを固定し（例：固定エポックでのステップ減衰），seed を 5 つ以上とすることを推奨する．
- **学習エポック数の扱い**：200 エポックでも未収束であるため，比較は固定したエポック数での比較となる．どのエポック数で比較するかは計算予算との兼ね合いで決める必要がある．
- **Train BER の扱い**：order_006 では Train BER = Test BER の一致条件を主評価とした．各 $`\alpha`$ の比較では，計算量を抑えるため，代表的な Train BER（0.05 と 0.10）に固定することを推奨する．あわせて，Test BER 0.00〜0.10 のスイープで不一致条件も評価する．

## 4. 各候補の研究仮説と実装方針

### 4.1 $`\alpha_1`$：Residual Block

- 研究仮説：Decoder の表現能力を高めると，反転ビットによる歪みを周辺の情報で補う能力が上がる．その結果，クリーン画質と反転後の画質の両方が改善する．
- 実装方法（推奨案）：次の 2 種類を用意する．比較の主軸は (a) とする．
  - (a) Decoder の残差ブロックを 3 個から 6 個に増やす．
  - (b) 残差ブロックを注意機構付き残差ブロックに置き換える（Cheng et al. の注意モジュールに相当）．
- 変更対象：`model.py` の Decoder（必要に応じて Encoder）
- 計算負荷：(a) では Decoder のパラメータが約 89 万（+27%）増え，演算量もほぼ同じ割合で増える．
- 評価方法：B0 と比較する．Decoder の幅を広げた対照条件（パラメータ数を揃えたもの）と比較して，効果が残差構造によるものか容量によるものかを切り分ける．

### 4.2 $`\alpha_2`$：ビット反転感度正則化

- 研究仮説：BFR-CAE の反転経路は，BER $`p`$ のランダムな反転（$`p = 0.1`$ なら全ビットの約 1 割）の平均的な歪みを学習する．個々のビットの反転に対する復元画像の感度を明示的に抑えると，少数のビット反転に対する頑健性が上がり，低 BER 領域の画質も改善する．
- 実装方法：$`\alpha_2`$ の本体は (a) とし，(b) は先行研究（IABF）との対照に用いる．
  - (a) ランダムな単一ビットの感度：各ミニバッチで潜在の位置 $`i`$ を $`S`$ 個抽出し，正則化項 $`\mathcal L_{\mathrm{sens}} = \frac{1}{S} \sum_{i} \| D(\hat z) - D(\hat z \oplus e_i) \|_2^2`$ を加える．ここで $`e_i`$ は位置 $`i`$ のみが 1 のベクトルである．計算量を抑えるため，同じ空間位置で重ならない複数のビットを同時に反転して，1 回の Decoder の計算でまとめて評価する．
  - (b) 敵対的な感度：$`\partial \mathcal L / \partial \hat z_i \cdot (1 - 2 \hat z_i)`$ が大きい（損失を最も悪化させる）ビットを選んで反転する．
  - 損失は $`\mathcal L = \mathcal L_{\mathrm{B0}} + \lambda \mathcal L_{\mathrm{sens}}`$ とする．
- 変更対象：`train.py` の `loss_func` と `iteration`．モデル構造は変えない．
- 計算負荷：Decoder の追加計算が 1 回増え，学習時間は約 1.3〜1.5 倍となる．推論時の負荷は変わらない．
- 評価方法：B0 と比較する．低 BER（0.01〜0.03）の PSNR と，単一ビット反転による MSE の増加量の分布を併せて評価する．

### 4.3 $`\alpha_3`$：誤り局所化正則化

- 研究仮説：既存の BFR-CAE は固定長の二値潜在を用いるため，エントロピー符号化による誤りの伝搬は起きない．しかし Decoder の受容野を通じて，1 ビットの誤りが周辺の画素へ広がる．反転による画素の誤差を，対応する 8×8 ブロック付近に集中させるように正則化する．これにより，誤りが画像の構造を広く崩すことを防ぎ，SSIM と MS-SSIM を改善できる．対立する仮説もある．Decoder が誤りを周辺へ平均化して目立たなくしている場合，局所化によって PSNR が悪化する可能性がある．
- 実装方法：反転の差分 $`\Delta = D(\tilde z) - D(\hat z)`$ に対し，反転したビットに対応するブロックからの距離に応じた重み $`w(d)`$ で罰則を与える．罰則は $`\mathcal L_{\mathrm{loc}} = \sum_{u} w(d(u)) \Delta(u)^2`$ である．ここで $`u`$ は画素位置，$`d(u)`$ は最も近い反転ブロックからの距離であり，$`w`$ はブロック内で 0，外側で増加する関数とする．重みを正しく計算するため，反転するビットは空間的に疎となるように抽出する．
- 変更対象：`train.py` の損失．モデル構造は変えない．
- 計算負荷：$`\Delta`$ は既存の 2 項の計算から得られる．罰則の計算に疎な反転経路を 1 回追加する場合でも，学習時間の増加は約 1.3 倍に収まる．
- 評価方法：B0 と比較する．評価には，画質の指標に加えて，単一ビット反転による誤差のエネルギーのうちブロック外にある割合（局所化率）を用いる．

### 4.4 $`\alpha_4`$：潜在コンテキスト復号

- 研究仮説：受信した二値潜在 $`\tilde z`$ の空間方向とチャネル方向の相関を用いると，反転したビットを推定・修復できる．修復モジュールを明示的に学習させると，Decoder が暗黙に誤りへ対処する場合よりも高 BER で画質が改善する．
- 実装方法：Decoder の前段に修復ネットワーク $`R`$ を置く．
  - 入力：$`\tilde z`$
  - 出力：各ビットの反転確率 $`q = R(\tilde z) \in (0, 1)`$
  - Decoder への入力：補正した軟判定値 $`z' = \tilde z (1 - q) + (1 - \tilde z) q`$
  - $`R`$ の構成：1/8 解像度で動作する膨張畳み込みの残差ブロック数個．広い文脈が必要なら小規模な Transformer とする．
  - 損失：再構成誤差に，反転マスク $`m`$ に対する二値交差エントロピー $`\mathcal L_{\mathrm{det}} = \mathrm{BCE}(q, m)`$ を加える．
  - 学習率の設計：$`R`$ のみを事前学習してから全体を微調整する案と，最初から同時に学習する案がある．
- 変更対象：`model.py`（修復モジュールの追加）と `train.py`（検出損失の追加）
- 計算負荷：$`R`$ は 1/8 解像度で動作するため，演算量の増加は Decoder の 1〜2 割程度に抑えられる．パラメータ数は数十万増える．
- 評価方法：B0 と比較する．Decoder の容量を同程度増やした対照条件と，$`\mathcal L_{\mathrm{det}}`$ を除いた条件（修復モジュールは置くが明示的な検出を課さない）と比較して，「明示的な検出」の効果を切り分ける．評価には，反転ビットの検出精度（適合率と再現率）も用いる．

### 4.5 $`\alpha_5`$：誤り耐性型 VQ

- 研究仮説：二値化の代わりに積 VQ を用い，インデックスのビット反転がハミング距離の近い（＝似た）符号語へ写るように符号帳とインデックスの割り当てを学習する．これにより，同じ送信ビット数でクリーン画質と反転耐性の両方を改善できる．
- 実装方法
  - 量子化：Encoder の出力を 8×8 画素あたり $`M`$ 個の部分ベクトルに分け，各部分ベクトルを $`K = 2^b`$ 語の符号帳で量子化する（$`M b = 128`$．例：$`M = 16`$，$`b = 8`$）．インデックスを $`b`$ ビットの二値として BSC に通す．
  - 学習：VQ-VAE の符号帳損失とコミットメント損失を用い，学習時にインデックスのビットを反転して受信側の符号語を置き換える．
  - 誤り耐性：インデックスのハミング距離と符号語の距離を揃える正則化を加える．これは通信路最適化 VQ（Channel-Optimized VQ，COVQ）の考え方に相当する．
  - 符号帳の崩壊を防ぐため，未使用の符号語の再初期化などの対策を行う．
- 変更対象：`model.py`（量子化器の置換）と `train.py`（符号帳の損失）．評価コード（`evaluate.py`）は，インデックスのビット列に対して BSC を適用するよう変更する必要がある．
- 計算負荷：符号帳の距離計算が加わる（$`K = 256`$，部分ベクトルの次元が数次元なら小さい）．実装と学習の安定化の工数が最も大きい．
- 評価方法：B0 と同じ送信ビット数（2 bpp）で比較する．インデックス誤り率と，反転による符号語の距離の分布を併せて報告する．

## 5. 先行研究の調査結果

### 5.1 基盤（BFR-CAE と近い枠組み）

| 論文 | 公開年 | URL | 主要な貢献 | 共通点 | 相違点 |
| :-- | :-: | :-- | :-- | :-- | :-- |
| Choi et al., Neural Joint Source-Channel Coding（NECST） | 2018（ICML 2019） | https://arxiv.org/abs/1811.07557 | 固定長の離散潜在に BSC / BEC の雑音を加え，圧縮と誤り訂正を離散 VAE で同時に学習した | 二値潜在を BSC を含めて学習する | 主な対象は小規模画像（MNIST 等）であり，自然画像の高解像度の復元ではない |
| Theis et al., Lossy Image Compression with Compressive Autoencoders | 2017 | http://arxiv.org/abs/1703.00395 | 残差ブロックを持つ畳み込み自己符号化器による画像圧縮 | 既存 CAE の構造の基礎 | 通信路の誤りは扱わない |

### 5.2 $`\alpha_1`$：Residual Block

| 論文 | 公開年 | URL | 主要な貢献 | 共通点 | 相違点 |
| :-- | :-: | :-- | :-- | :-- | :-- |
| He et al., Deep Residual Learning for Image Recognition（ResNet） | 2016（CVPR） | 未確認（本調査では書誌を照会していない） | 残差接続による深いネットワークの学習 | 残差ブロック | 画像認識が対象 |
| Theis et al.（5.1 と同じ） | 2017 | http://arxiv.org/abs/1703.00395 | 残差ブロックを用いた画像圧縮 | 既存 CAE がすでに採用している | 通信路の誤りは扱わない |
| Cheng et al., Learned Image Compression With Discretized Gaussian Mixture Likelihoods and Attention Modules | 2020（CVPR） | https://doi.org/10.1109/cvpr42600.2020.00796 | 注意モジュールと残差ブロックによる学習型画像圧縮 | 注意機構付き残差ブロックの構成 | エントロピー符号化を用い，ビット誤りは扱わない |

### 5.3 $`\alpha_2`$：ビット反転感度正則化

| 論文 | 公開年 | URL | 主要な貢献 | 共通点 | 相違点 |
| :-- | :-: | :-- | :-- | :-- | :-- |
| Song et al., Infomax Neural Joint Source-Channel Coding via Adversarial Bit Flip（IABF） | 2020（AAAI） | https://arxiv.org/abs/2004.01454 | 符号語とデータの相互情報量の最大化と，敵対的なビット反転による復号器の正則化で NECST の頑健性を改善した | ビット反転に対する復号器の正則化 | 反転するビットの具体的な選び方は本文未確認である（要旨では「敵対的な枠組みで復号器の再構成を正則化する」とのみ記載）．小規模画像が中心と考えられる（未確認） |
| Rifai et al., Contractive Auto-Encoders: Explicit Invariance During Feature Extraction | 2011（ICML） | https://mlanthology.org/icml/2011/rifai2011icml-contractive | Encoder の Jacobian の Frobenius ノルムを罰則とし，入力の微小摂動に頑健な表現を学習した | 摂動に対する感度の罰則 | 連続値の Encoder 側の感度であり，離散潜在の Decoder 側の感度ではない |
| Hoffman et al., Robust Learning with Jacobian Regularization | 2019 | https://arxiv.org/abs/1908.02729 | 計算効率の良い Jacobian 正則化で，分類の頑健性を改善した | 感度の正則化 | 分類が対象であり，罰則の具体形は本文未確認 |

### 5.4 $`\alpha_3`$：誤り局所化正則化

| 論文 | 公開年 | URL | 主要な貢献 | 共通点 | 相違点 |
| :-- | :-: | :-- | :-- | :-- | :-- |
| Deng et al., BitFlat: Error-Localized Bitstream Design for Robust Diffusion Image Compression | 2026（arXiv，10 月） | https://arxiv.org/abs/2610.25682 | 拡散型圧縮の符号語選択を固定幅のフィールドを持つ独立な単位に分け，ビット誤りの影響をその単位内に限定した．誤ったフィールドを位置既知の消失として扱う．学習は不要である | ビット誤りの影響の局所化 | ビット列の設計による局所化であり，学習による正則化ではない．対象は拡散型の圧縮である |
| Vaisman et al., On the Robustness of Diffusion-Based Image Compression to Bit-Flip Errors | 2026（AIGENS @ CVPR 2026） | https://arxiv.org/abs/2604.05743 | 逆通信路符号化に基づく拡散型圧縮のビット反転耐性を評価し，頑健な Turbo-DDCM を提案した | ビット反転の伝搬の抑制 | 二次資料によれば，符号語のインデックスを独立に符号化して誤りの伝搬を断つ方式である（本文未確認）．拡散型の圧縮が対象 |

### 5.5 $`\alpha_4`$：潜在コンテキスト復号

| 論文 | 公開年 | URL | 主要な貢献 | 共通点 | 相違点 |
| :-- | :-: | :-- | :-- | :-- | :-- |
| Wang et al., ResiComp: Loss-Resilient Image Compression via Dual-Functional Masked Visual Token Modeling | 2025（IEEE TCSVT 採録） | https://arxiv.org/abs/2502.10812 | 双方向のマスク Transformer で潜在の文脈をモデル化し，エントロピーモデルと潜在の欠損補完を兼用した | 潜在の文脈で破損した潜在を修復する | 通信路はパケット損失（消失）であり，ビット反転（位置不明の誤り）ではない |
| Liu et al., Text-Guided Token Communication for Wireless Image Transmission | 2025（arXiv） | https://arxiv.org/abs/2507.05781 | 画像を離散トークンに変換し，Polar 符号で保護したうえで，テキストで誘導したトークン予測で再構成した | 離散潜在を予測モデルで復元する | 通信路符号を用いる．破損インデックスを修復するかどうかは要旨からは不明（本文未確認） |
| Choi et al.（NECST，5.1 と同じ） | 2018 | https://arxiv.org/abs/1811.07557 | 雑音を含む符号から直接復号する償却型の復号器 | 誤りを含む二値潜在からの復号 | 修復モジュールを明示的に置かない |

### 5.6 $`\alpha_5`$：誤り耐性型 VQ

| 論文 | 公開年 | URL | 主要な貢献 | 共通点 | 相違点 |
| :-- | :-: | :-- | :-- | :-- | :-- |
| Farvardin, A Study of Vector Quantization for Noisy Channels | 1990（IEEE Trans. Inf. Theory 36(4)） | https://doi.org/10.1109/18.53739 | 雑音のある通信路向けの VQ の設計と，焼きなまし法による符号語への二値インデックスの割り当て．BSC で評価した | 通信路誤りを考慮した VQ とインデックス割り当て | 学習型の Encoder / Decoder を用いない古典的な設計 |
| Zeger and Gersho, Pseudo-Gray coding | 1990（未確認） | 未確認 | 二値交換アルゴリズムによる VQ 符号帳のインデックス割り当て（二次資料による記述） | インデックス割り当て | 書誌は未確認 |
| Meng et al., Channel-Aware Vector Quantization for Robust Semantic Communication on Discrete Channels（CAVQ） | 2025（arXiv） | https://arxiv.org/abs/2510.18604 | 離散無記憶通信路の遷移確率を量子化に組み込み，取り違えやすい記号を意味の近い符号語に対応づけた | 通信路を考慮した学習型 VQ の符号帳 | 変調を含む意味通信が対象である．符号帳損失の具体式は本文未確認 |
| Shin et al., ESC-MVQ: End-to-End Semantic Communication With Multi-Codebook Vector Quantization | 2025（arXiv） | https://arxiv.org/abs/2504.11709 | 学習可能なビット反転確率を持つ並列 BSC で通信路をモデル化し，複数の VQ 符号帳と反転確率を同時に学習した | VQ のインデックスを BSC に通して学習する | 変調と電力の適応を含む意味通信が対象 |
| Fu et al., Vector Quantized Semantic Communication System（VQ-DeepSC） | 2023（IEEE WCL） | https://arxiv.org/abs/2209.11519 | 多重スケールの意味特徴を VQ する画像伝送システム | 画像伝送に VQ を用いる | ビット反転への対処は未確認 |
| Naseri et al., Deep Learning-Based Image Compression for Wireless Communications | 2024（arXiv） | https://arxiv.org/abs/2411.10650 | ハイパープライア型の学習型圧縮はビット誤りに弱いのに対し，VQGAN 型は通信路符号なしでも頑健に復元できると報告した | VQ 型の潜在のビット誤り耐性 | Rayleigh フェージング通信路が対象であり，誤り耐性型の符号帳の学習は行わない |
| Park et al., Joint Source-Channel Coding for Channel-Adaptive Digital Semantic Communications | 2023（arXiv） | https://arxiv.org/abs/2311.08146 | 符号化器の出力から復号器の入力までを二元対称消失通信路でモデル化し，その母数を多様な分布から抽出して学習した | 離散通信路を含む共同学習 | 消失を含む通信路と変調の適応が対象 |

## 6. 新規性の分類

| 候補 | 分類 | 根拠 |
| :-- | :-- | :-- |
| $`\alpha_1`$：Residual Block | 既存手法と実質的に同じ | 残差ブロックは ResNet 以降の標準的な構成である．既存 CAE（Theis et al. と同様の構造）もすでに採用している．注意機構付き残差ブロックも Cheng et al. で用いられている．研究上の価値は新規性ではなく，容量の効果を測る基準と，他の $`\alpha`$ の対照条件にある． |
| $`\alpha_2`$：ビット反転感度正則化 | 敵対的な反転は既存手法と実質的に同じ．ランダムな単一ビットの感度は判断保留 | 敵対的なビット反転で復号器を正則化する考え方は IABF が提案している．単一ビットの感度を有限差分で罰する形は，連続値の Jacobian 正則化（Rifai et al.，Hoffman et al.）を離散潜在の Decoder に移した形に近い．IABF の本文（反転ビットの選び方）を確認できていないため，差を判断できない． |
| $`\alpha_3`$：誤り局所化正則化 | 差別化の余地あり | BitFlat と Robust Turbo-DDCM は，ビット列の設計によって誤りの影響を局所化する．固定長の二値潜在の Decoder で，ビット反転による誤差の空間的な広がりを学習時の正則化で制御する研究は，調査の範囲では見つからなかった．ただし，見つからないことは新規性の証拠ではない．誤差の空間的な広がりと受容野に関する文献（例えば誤り隠蔽の分野）の追加調査が必要である． |
| $`\alpha_4`$：潜在コンテキスト復号 | 差別化の余地あり | 潜在の文脈で破損した潜在を修復する考え方は，ResiComp（消失）やトークン予測による復元にある．BSC による位置不明のビット反転について，反転確率を明示的に推定する修復モジュールを二値潜在の画像復元に用いる点には，差別化の余地がある．ただし，NECST や BFR-CAE 自体の Decoder も暗黙に同じ機能を学習しているため，明示的な検出の効果を実験で示す必要がある． |
| $`\alpha_5`$：誤り耐性型 VQ | 既存手法と実質的に同じ | 通信路誤りを考慮した VQ とインデックス割り当ては，COVQ（Farvardin）以来の古典的な技術である．学習型の VQ と BSC の組み合わせも CAVQ と ESC-MVQ が提案している．差別化は「固定長 2 bpp の画像復元で，二値潜在の BFR-CAE と同じ送信ビット数で比較する」という応用と評価の範囲にとどまる． |

## 7. 実験計画

### 7.1 共通の比較条件

- **基盤 B0**：2 項 + XOR（`bfr_cae_fixed_xor`）．補助として CAE（学習 BER = 0）を示す．
- **送信ビット数**：全条件で 2 bpp（8×8 画素あたり 128 ビット）．$`\alpha_5`$ は $`M \log_2 K = 128`$ とする．
- **データ**：学習は DIV2K Train，候補とハイパーパラメータの選定は DIV2K Validation，最終評価は Kodak24．Kodak は選定に用いない．
- **BER**
  - Train BER：0.05 と 0.10 の 2 条件（Validation BER = Train BER）
  - Test BER：0.00〜0.10 を 0.01 刻み（mask_seed 0．既存の評価と同じ反転マスク）
- **評価指標**
  - Kodak の PSNR，SSIM，MS-SSIM，MSE．Test BER = 0 のクリーン画質と，Test BER = Train BER の画質を主指標とする．
  - 補助指標：Test BER のスイープ全体の平均 PSNR，$`\mathrm{MSE}(\hat x, \tilde x)`$，候補ごとの追加指標（4 章）
- **学習**
  - Adam（$`10^{-4}`$），バッチ 32，勾配クリップ 1.0，学習パッチ 128
  - 学習率のスケジュールは固定とする（例：100 エポックのうち 60 と 85 エポックで 0.3 倍）．これにより，ReduceLROnPlateau の減衰時期による run ごとのばらつきを除く．
  - エポック数は 100 とし，上位の候補のみ 200 エポックで再確認する．
- **seed**：選定段階は 1 seed（0），本比較は 5 seed（0〜4）．差は seed を対応づけて算出し，Train BER ごとに 1 項 − 2 項と同様の集計（平均，標準偏差，正の組数）を行う．
- **計算量の報告**：パラメータ数，256×256 画像あたりの FLOPs，学習時間/エポック，Decoder の推論時間を各条件で記録する．
- **効果の切り分け**：$`\alpha`$ は 1 つずつ B0 に加えて評価し，組み合わせは個別の評価の後に行う．$`\alpha_1`$ と $`\alpha_4`$ には容量を揃えた対照条件を置く．

### 7.2 候補ごとの実験

| 段階 | 内容 | run 数（概算） |
| :-- | :-- | :-: |
| 準備 | B0 と CAE を固定スケジュールで再学習（2 Train BER × 5 seed + CAE 5 seed） | 15 |
| 選定（各 $`\alpha`$） | ハイパーパラメータ 3 通り × Train BER 0.10 × seed 0 を DIV2K Validation で比較する．$`\alpha_1`$ は残差ブロック 6 個，9 個，注意付き．$`\alpha_2`$ と $`\alpha_3`$ は $`\lambda`$ の 3 値．$`\alpha_4`$ は $`R`$ の大きさ 2 通りと検出損失なし．$`\alpha_5`$ は $`(M, K)`$ の 3 通り | 5 × 3 = 15 |
| 対照 | 容量を揃えた Decoder（$`\alpha_1`$ と $`\alpha_4`$ 用，2 Train BER × 5 seed） | 10 |
| 本比較（各 $`\alpha`$） | 選定した設定 × 2 Train BER × 5 seed | 5 × 10 = 50 |
| 再確認 | 上位 2 候補と B0 を 200 エポックで（2 Train BER × 3 seed） | 18 |

合計は約 110 run（100 エポック換算で約 120 run 分）である．並列数 3 で 100 エポックの 3 run が約 1 時間とすると，学習は約 40〜50 時間となる．計算負荷の増える $`\alpha_2`$〜$`\alpha_4`$ の増分を含めると，約 50〜60 時間と見積もる．Kodak の評価は 1 チェックポイントあたり約 1 分であり，全体で 2〜3 時間となる．

### 7.3 判定基準

候補の採否は DIV2K Validation で判定する．Kodak は最終評価のみに用いる．採用の目安を次のように定める．

- 一致 BER の PSNR で B0 に対する seed 対応差の平均が +0.2 dB 以上であり，5 seed 中 4 以上で正である．
- Test BER = 0 のクリーン画質の低下が 0.1 dB 以内である．

+0.2 dB は，order_006〜007 で観察した seed 間・run 間のばらつき（0.1〜0.3 dB）を上回る大きさとして定めた．

## 8. 実験の優先順位

| 順位 | 候補 | 実装難易度 | 期待される改善 | 先行研究との重複 | 理由 |
| :-: | :-- | :-- | :-- | :-- | :-- |
| 1 | $`\alpha_1`$ | 低（Decoder の変更のみ） | 中（容量の増加による一様な改善） | 大 | 新規性は無いが，最も安価である．$`\alpha_4`$ の対照条件と，容量の効果の基準を兼ねるため最初に行う． |
| 2 | $`\alpha_4`$ | 中（モジュールと検出損失の追加） | 大（高 BER での改善が見込まれる） | 中 | 差別化の余地があり，期待される改善が大きい．$`\alpha_1`$ の結果と比較して明示的な検出の効果を示す． |
| 3 | $`\alpha_3`$ | 中（損失と重みの設計） | 中（SSIM / MS-SSIM の改善が見込まれるが，PSNR は不確実） | 小〜中 | 差別化の余地が最も大きい．対立仮説があるため，効果は不確実である． |
| 4 | $`\alpha_2`$ | 低〜中（損失の追加） | 小〜中（BFR-CAE がすでにランダムな反転で学習しているため） | 大（IABF） | 実装は容易だが，既存の反転経路との差が小さい可能性が高い．IABF の本文を確認してから実施の可否を決める． |
| 5 | $`\alpha_5`$ | 高（量子化器，評価経路，学習の安定化） | 不確実（インデックス誤りの性質が二値潜在と異なる） | 大（COVQ，CAVQ，ESC-MVQ） | 工数が最も大きく，先行研究との重複も大きい．他の候補の後に，必要性を再検討する． |

## 9. 未解決の論点と次に検討すべき候補

- 基盤 B0 を 2 項 + XOR とするか，1 項 + XOR も対象に含めるかは未確定である．本計画は 2 項 + XOR を推奨するが，1 項の BER 特化との相互作用（例：$`\alpha_4`$ と 1 項の組み合わせ）は別途検討の余地がある．
- 固定の学習率スケジュールの具体形（減衰のエポックと倍率）は，B0 の再学習の前に DIV2K Validation で 1 回確認する必要がある．
- 本文を確認できていない先行研究がある．以下は，新規性の判断の前に本文を確認する必要がある．
  - IABF の反転ビットの選び方
  - CAVQ の符号帳損失
  - Robust Turbo-DDCM の方式
  - Pseudo-Gray coding の書誌
- $`\alpha_3`$ については，誤り隠蔽や，学習型の符号化における誤差の空間的な伝搬に関する文献の追加調査が必要である．
- 次の作業の候補は次のとおりである．
  - 固定スケジュールでの B0 の再学習と，$`\alpha_1`$ の選定段階の実施
  - $`\alpha_4`$ の修復モジュールの小規模な実装と動作確認（Smoke Test）

## 参考文献

- K. Choi et al., "Neural Joint Source-Channel Coding," ICML 2019, https://arxiv.org/abs/1811.07557
- L. Theis et al., "Lossy Image Compression with Compressive Autoencoders," 2017, http://arxiv.org/abs/1703.00395
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016（本調査では書誌を照会していない）
- Z. Cheng et al., "Learned Image Compression With Discretized Gaussian Mixture Likelihoods and Attention Modules," CVPR 2020, https://doi.org/10.1109/cvpr42600.2020.00796
- Y. Song et al., "Infomax Neural Joint Source-Channel Coding via Adversarial Bit Flip," AAAI 2020, https://arxiv.org/abs/2004.01454
- S. Rifai et al., "Contractive Auto-Encoders: Explicit Invariance During Feature Extraction," ICML 2011, https://mlanthology.org/icml/2011/rifai2011icml-contractive
- J. Hoffman et al., "Robust Learning with Jacobian Regularization," 2019, https://arxiv.org/abs/1908.02729
- X. Deng et al., "BitFlat: Error-Localized Bitstream Design for Robust Diffusion Image Compression," 2026, https://arxiv.org/abs/2610.25682
- A. Vaisman et al., "On the Robustness of Diffusion-Based Image Compression to Bit-Flip Errors," AIGENS @ CVPR 2026, https://arxiv.org/abs/2604.05743
- S. Wang et al., "ResiComp: Loss-Resilient Image Compression via Dual-Functional Masked Visual Token Modeling," IEEE TCSVT, https://arxiv.org/abs/2502.10812
- B. Liu et al., "Text-Guided Token Communication for Wireless Image Transmission," 2025, https://arxiv.org/abs/2507.05781
- N. Farvardin, "A Study of Vector Quantization for Noisy Channels," IEEE Trans. Inf. Theory, 36(4), 1990, https://doi.org/10.1109/18.53739
- K. Zeger and A. Gersho, "Pseudo-Gray coding"（書誌未確認）
- Z. Meng et al., "Channel-Aware Vector Quantization for Robust Semantic Communication on Discrete Channels," 2025, https://arxiv.org/abs/2510.18604
- J. Shin et al., "ESC-MVQ: End-to-End Semantic Communication With Multi-Codebook Vector Quantization," 2025, https://arxiv.org/abs/2504.11709
- Fu et al., "Vector Quantized Semantic Communication System," IEEE WCL 2023, https://arxiv.org/abs/2209.11519
- M. Naseri et al., "Deep Learning-Based Image Compression for Wireless Communications: Impacts on Reliability, Throughput, and Latency," 2024, https://arxiv.org/abs/2411.10650
- J. Park et al., "Joint Source-Channel Coding for Channel-Adaptive Digital Semantic Communications," 2023, https://arxiv.org/abs/2311.08146
