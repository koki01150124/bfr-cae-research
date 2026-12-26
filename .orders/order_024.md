# order_024: ai-dev-kit の作業手順を skill「order-workflow」に変換する

## 指示の履歴
1. 「ai-dev-kitの別のskillを作って」
2. 候補（A: order-workflow，B: project-setup，C: tex-paper，D: slides）を提示した後，「order-workflowを作って」

## 指示の解釈
- `root_prompt.md` のうち，作業の始めと終わりの手順に関する節を skill `order-workflow` に変換する．対象は「作業の必須手順」（Remote Control を含む），「進捗の報告」，「Orderファイルの自動生成」，「AIエージェント（`.ai/ai-agent/`）との連携」の 4 節である．README.md の「基本原則」の表も，ディレクトリの役割の説明として加える．
- order_023 と同じく，中身はすべてコピーし（薄いラッパーにしない），規約の内容は変更しない．変更するのは frontmatter（name，description）と冒頭の出典注記，`@` 参照の置き換えのみとする．
- このプロジェクト独自の運用（計画書を承認後「開始」で実行する，指示の履歴を記録する等）は ai-dev-kit に無いため加えない．
- 保存先は `.claude/skills/order-workflow/` とする．`root_prompt.md`，CLAUDE.md，ai-dev-kit は変更しない．commit は行わない．

## 実施の記録
- 作成: `.claude/skills/order-workflow/SKILL.md`（85 行）．
- 本文は README.md の「基本原則」（137〜145 行）と root_prompt.md の 19〜66 行，84〜100 行のコピーである．
- 元ファイルとの差分は，`@` 参照の置き換え 3 か所（documentation.md → `documentation` skill，tex-kit と pptx-kit の README は `@` を外しただけ）と，frontmatter・冒頭の注記だけである．
- 冒頭の注記には，本文中の「本ファイル」が root_prompt.md を指すことを明記した．
- quick_validate で valid を確認した．commit は未実施である．
