# order_023: ai-dev-kit の規約を Claude Code の skill に変換する

## 指示の履歴
1. 「skillsを作ってみたい」
2. 「skillにするメリットは何ですか？」（質問）
3. 「ai-dev-kitをskillに変換する方法はありますか？また，skillは配布することは可能ですか？」（質問）
4. 「GitHubにai-dev-kitのようにアップロードすることは可能？」（質問）
5. 「薄いラッパーとは何？」（質問）
6. 「薄いラッパーではなく，中身をすべてコピーしてほしい．また，将来的にはskillにまとめるか，ai-dev-kitを使うかどっちがいいですか？」

## 指示の解釈
- ai-dev-kit の規約ファイルのうち，タスクに応じて読み込む追加規約（`machine_learning.md`，`documentation.md`，`environment_construction.md`）を，それぞれ1つの skill に変換する．
- skill の本文は ai-dev-kit の md を参照するだけの薄いラッパーではなく，規約の全文をコピーした自己完結型とする．`src/machine_learning_utils.py` も skill の `scripts/` に同梱する．
- `root_prompt.md` は常に適用する共通規約であるため skill にせず，現行どおり CLAUDE.md から読み込む．
- 保存先はプロジェクト専用の `.claude/skills/` とする（保存先の指定は無かったため，以前に推奨した (a) を採用）．
- コピー時に変更するのは，`@.ai/ai-dev-kit/...` を指す参照を skill 間の参照・同梱ファイルへの参照に置き換える箇所と，frontmatter（name，description）の追加のみとし，規約の内容は変更しない．
- ai-dev-kit（サブモジュール），CLAUDE.md，root_prompt.md は変更しない．commit・push は行わない．
- 「skill にまとめるか ai-dev-kit を使うか」はチャットで回答する．

## 作業内容
1. `.claude/skills/machine-learning/`（SKILL.md，scripts/machine_learning_utils.py）
2. `.claude/skills/documentation/`（SKILL.md）
3. `.claude/skills/environment-construction/`（SKILL.md）
4. frontmatter の形式と参照の置換を確認する．

## 実施の記録
- コピー元: ai-dev-kit コミット 55572dd（2026-10-27）
- 作成した skill（`.claude/skills/`）:
  - `machine-learning/SKILL.md`（276 行）と `scripts/machine_learning_utils.py`（元ファイルと同一）
  - `documentation/SKILL.md`（309 行）
  - `environment-construction/SKILL.md`（119 行）
- 元ファイルとの差分は，`@.ai/ai-dev-kit/...` への参照の置き換え（machine-learning で 4 か所，environment-construction で 1 か所）と，frontmatter および冒頭の出典注記だけである．
- skill-creator の quick_validate で 3 つとも valid を確認した．
- commit は未実施である（ユーザーの判断に委ねる）．
