# order_006：Train/Test BER一致条件における1項・2項BFR-CAEの比較

## 目的

`report_005.md` の結果を踏まえ，BSCのBackwardを**代数的XOR**に固定し，目的関数の違い（2項 / 1項）が通信路ごとの復元品質に及ぼす影響を調べる．**各Train BERで個別学習し，対応する同一Test BERでの性能を主結果としてプロットする**．既存のBERスイープは補助評価として継続する．

## 実験条件

- 比較手法：`bfr_cae_fixed_xor`（2項：`[MSE(X, X_hat) + MSE(X, X_tilde)] / 2`），`bfr_cae_fixed_flip_xor`（1項：`MSE(X, X_tilde)`）．二値化STEおよび代数的XOR BSCの実装は変更しない．
- Train BER：**0.01〜0.10（0.01刻み，10条件）**．各BERに対し，別々のモデルを学習する．Validation BERもTrain BERと一致させる．
- 主評価：各モデルを**Test BER = Train BER**で評価する．補助評価：各モデルについてTest BER = 0.00〜0.10（0.01刻み）の全スイープ．
- データ：DIV2K公式Train 800枚，公式Validation 100枚，Kodak 24枚（学習終了後のテスト専用）．
- bpp = 2.0，seed = 0，1，2，batch = 32，**100エポック**．Optimizer，Scheduler，前処理，モデル構造，Validationマスクの再現性などはorder_005と同条件にする．
- 各seed・Train BERについて，2項と1項で**同じ初期重み，データの順序・拡張，学習時の反転マスク系列**を使用し，一致を検証する．BERが異なる組合せ間では同じマスク列になる必要はない．

## 既存結果の扱い

- Train BER = 0.10のB・D（order_005，100エポック）は，条件が一致する場合**再学習せずに再利用**する．コード・設定・乱数条件の整合を確認し，既存ファイルを上書きしない．
- Train BER = 0.01〜0.09（0.01刻み）の9条件について，2手法×3seedの**54 run**を新たに実施する．
- 比較基準として，既存CAE（Train BER = 0）の各Test BERにおける指標も図に併記する．ただしCAEはTrain/Test一致型の曲線ではなく，**固定モデルの基準線**と明示する．
- 既存の`order_003`〜`order_005`のコード，チェックポイント，図表，評価結果を破壊・上書きしない．新規出力ディレクトリを使用する．

## 実装・確認・実行

1. 既存コードと`report_005.md`を確認し，追加変更を最小限にしてTrain BERごとの独立したrunと集計を可能にする．既存の実験仕様は変えない．
2. BER設定がTrain・Validation・Testへ正しく適用されること，2手法間で対応する乱数系列が一致すること，1項・2項の損失とXORのForward/Backwardが従来どおりであることをテストする．
3. 少量のSmoke Testで学習・再開・評価・出力先の独立性を確認してから，54 runの本学習を行う．全runの設定，乱数seed，コード状態，学習時間，best epoch，学習率推移を記録する．
4. **100エポック時点を主結果**とし，DIV2K Validation損失で選択したbestモデルを補助結果とする．KodakをScheduler，早期停止，モデル選択やハイパーパラメータ調整に使用しない．
5. Gitのcommit・pushは**ユーザーの明示的指示なしに実行しない**．本学習前にコード状態を記録し，未コミット変更がある場合は学習に使ったコードのスナップショット・ハッシュ・差分を保存する．

## 評価と可視化

- **主図**：横軸を一致BER（Train BER = Test BER），縦軸をKodakの**PSNR，SSIM，MS-SSIM，MSE(X, X_tilde)**とし，2項XOR・1項XORを3seed平均±標準偏差で比較する．CAE基準線を併記する場合は学習BER=0であることを明記する．
- **補助図**：各Train BER別のTest BERスイープ（PSNR等），Train BER×Test BERのPSNRヒートマップ，BER=0のクリーン画質，`MSE(X_hat, X_tilde)`，ΔPSNR，Train/Validation曲線，学習率推移．
- 一致条件における**1項−2項のseed対応差**を数値表にまとめる．BER=0.10では既存のorder_005のB/Dを利用する．全10条件×2手法×3seedの60 runを集計対象とする．
- 特に，1項のPSNRがBER=0より一致BERで高くなる現象が，各Train BERでも再現するか確認する．**ΔPSNRが負でも頑健性向上とは解釈しない**．
- 各runが100エポックでも未収束か，Validation損失，best epoch，学習率から確認する．結果は「100エポック時点の比較」として扱い，収束後の優劣とは断定しない．

## 成果物

- 実行可能な設定・必要な最小限のコード変更・テスト
- 全runのログ，チェックポイント，Kodak評価JSON/CSV，主図・補助図，代表復元画像
- `.reports/report_006.md`：実験条件，実施状況，定量結果，seed間ばらつき，比較上の制約，次の実験候補を記載

**このorderでは，BSC勾配方式の再比較，損失重みの変更，学習エポック数の延長，BER=0.20の追加実験は行わない．**
---

## AIエディタによる解釈（作業開始時に追記）

- 学習コード（`train.py`，`model.py`，`data.py`，`evaluate.py`）は order_005 の状態（コミット `9a18a00`，order_005 のコードスナップショットと SHA-256 が一致）から変更しない．Train BER は既存の探索空間 `train_ber_max` で指定でき，検証 BER も同じ値になるため，学習の追加実装は行わず，設定ファイルとテストと集計・可視化のみを追加する．
- 2 項 XOR は `bfr_cae_fixed_xor`，1 項 XOR は `bfr_cae_fixed_flip_xor` を用いる．学習時の反転マスクの専用乱数生成器のシードは seed のみから決まるため，同一 seed・同一 Train BER の 2 手法で反転マスク系列が一致する．これをエポックごとの入力画素値の総和と反転ビット数で確認する．
- Train BER = 0.01〜0.09 の 54 run は新しい出力先 `outputs/ex0013_div2k_bfr_cae_ber_matched/` に保存する．Train BER = 0.10 は `outputs/ex0012_div2k_bfr_cae_obj_bsc/` の order_005 の B / D をそのまま参照し（コピー・上書きしない），設定の一致を確認した上で集計に含める．
- 主評価は各モデルの Kodak BER スイープ（0.00〜0.10）から Test BER = Train BER の値を取り出したものとし，100 エポックのモデルを主結果，DIV2K Validation 損失に基づく best を補助結果とする．
- CAE の基準線は order_004 の CAE（`outputs/ex0011_div2k_bfr_cae_div2kval/cae/lc128_lr0.0001_ber0.1_bs32/`，100 エポック，学習時の BER は 0）の Kodak 評価を用いる．
- エポック途中のチェックポイント（checkpoint_epochNNN.pth）は保存しない（100 エポックの状態は last_checkpoint.pth に残る）．
