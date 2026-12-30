# order_034：ai-dev-kit をコピーした skill の削除

## 指示の履歴
1. （2026-12-31）Skillsについて話したい → B（今の 4 つの skill を整理する）
2. （2026-12-31）はい，4つのskillを削除してcommitとpushして

## 決定事項
- 研究室で共通の規約は ai-dev-kit，本プロジェクトの規約は `CLAUDE.md`，特定の作業だけの規約は skill に置く．
- 削除の理由：4 つの skill は ai-dev-kit のほぼコピーであり，同じ規約を 2 回読むことになる．また，ai-dev-kit の更新（未取得の 5 件）が反映されない．

## 実施の記録
- `.claude/skills/` の `documentation`，`environment-construction`，`machine-learning`，`order-workflow` を削除し，`document.md` の説明を直した．ai-dev-kit は変更していない．本 Order の Report は作らない（欠番）．

## 今後の候補（未実施）
- 実験（order_028，order_030）の終了後に ai-dev-kit を更新する．
- スライド用の図の書式をまとめた skill を作る．
