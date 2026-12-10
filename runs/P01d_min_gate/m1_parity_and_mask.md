Q n=50 max_abs=0.03260493278503418 Spearman=0.9999999999999999 Kendall=1.0 flips_at_sample_p99=0 OFF-ON=0.512750062942505,0.5114458656311038


L n=50 max_abs=0.0013308525085449219 Spearman=0.9999999999999999 Kendall=1.0 flips_at_sample_p99=0 OFF-ON=-0.31123806953430133,-0.3112913036346434


C0–C4 共 50 个逐 token 前向对照，最大绝对误差 0。完整输入、正文起点、标签与 logits 索引见 school 的 runs/P01d/audit/mask.jsonl。

LAPD 的 50 条对照采用排序、样本 P99 翻转数及 OFF − ON100 方向核验，保留上列连续分数差值。执行单的 1e-4 容差用于 C0–C4 逐 token 掩码核验。
