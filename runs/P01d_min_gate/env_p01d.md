# P01d

已批准执行

Mac 执行单 SHA-256 701a011fbeb6fb1dc793d717949aac1a0583421b4854223f59206d6504883ad3

P01 metrics.json SHA-256 45bc767bd9bf47c0d05bea00157ea42ab430af67efc179559d954f880dc37e01

Python 3.10.12 (main, Dec  2 2026, 15:13:05) [GCC 11.4.0]

HF_HOME = /data/zhongxu/thinking-detection-paper/hf_cache
MODELSCOPE_CACHE = /data/zhongxu/thinking-detection-paper/ms_cache
PIP_CACHE_DIR = /data/zhongxu/thinking-detection-paper/pip_cache
TMPDIR = /data/zhongxu/thinking-detection-paper/tmp

D4 原加载 FP16；原 deploy.py 默认 tokenizer BOS，截至 1025 token。D3 max_token_observed=512。S2 config dtype=float32, labels={'0': 'LABEL_0'}。

## RAID 冻结划分与标题去重敏感性分析

原划分用于复刻。四个集合的 qid 两两互斥。原 RAID 校准集与人写测试集有 6 个完全相同的 (domain, title)，原划分的标题互斥检查未通过。

敏感性分析保留全部 3897 条校准文本，仅从 999 条人写测试文本中排除上述 6 条（news 5，books 1），余 993 条。已重新断言这两个集合的 (domain, title) 交集为零。W300 等窗口另外按原资格筛选。阈值与 AI 共同题沿用同一规则。实测误报、区间、以人写测试为对照的 AUROC 和低误报平均 TPR 分开计算。标题排除清单见 raid_title_exclusions.csv，M1 网格见 raid_title_sensitivity.csv。

SmolLM3-3B  revision a07cc9a04f16550a088caea529712d1d335b0ac1，Apache-2.0。

SmolLM3-3B-Base  revision d78a42f79198603e614095753484a04c10c2b940，Apache-2.0。

SmolLM3 推理模式的偏好对齐数据含 Qwen3-32B 和 Qwen3-0.6B 生成的合成偏好对。两模型家族之间存在后训练数据谱系联系。[Hugging Face 训练说明](https://huggingface.co/blog/smollm3)

## M5 运行环境

AdaLoc: /home/zhongxu/.conda/envs/zx/bin/python torch=2.6.0+cu124 transformers=4.57.6

GigaCheck: /home/zhongxu/.conda/envs/zx/bin/python torch=2.6.0+cu124 transformers=4.57.6

DAMASHA-RMC: /home/zhongxu/.conda/envs/zx/bin/python torch=2.6.0+cu124 transformers=4.57.6

## P01 原始输入与加载口径

统一长表 373,332 行。RAID 的 source_id 按原始 train.csv 的 id 查回；HC3 采用冻结的去分词题目 SHA-256 标识。已逐条复核两库各 300 题、5 个条件合计 3,000 条生成前缀 token ID。AI 行的 template_hash 为原始模板和 enable_thinking 参数组合的 SHA-256，人写行无生成模板。

P01 D4 两个 Llama tokenizer 的默认 BOS 均为 128000。对 Hello 编码，默认得到 [128000, 9906]，关闭特殊标记得到 [9906]。

## SmolLM3 矩阵列与单模型掩码复核

SmolLM3 列覆盖两库、两个生成模型和三个原生上下文；人写集按上下文各计一次。逐格对照冻结样本与 W150 资格，共 34,113 条记录，LAPD 与配对 Fast-DetectGPT 共 68,226 个有限分数。

C0–C4 共 10 题、50 个逐 token 前向对照。最大绝对误差 0，正文起点、标签与 logits 索引均已核对。
