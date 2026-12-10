# P01 环境记录

- 执行单 SHA-256：0e3166ea7a998772c307fff2189790c595bd81b8bc815e69308c0056a8ce8f48
- 启动记录时间：2026-12-08T15:09:17+08:00
- 主机与账户：jzx-Super-Server，zhongxu
- 网络与缓存：env.sh --mirror，HF_ENDPOINT=https://hf-mirror.com，HF_HOME=/data/zhongxu/thinking-detection-paper/hf_cache

## 启动时的 GPU 状态

~~~text
Tue Dec  8 15:09:16 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 590.48.01              Driver Version: 590.48.01      CUDA Version: 13.1     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4090 D      Off |   00000000:01:00.0 Off |                  Off |
| 34%   35C    P8              5W /  425W |      18MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA GeForce RTX 4090 D      Off |   00000000:02:00.0  On |                    0 |
| 34%   33C    P8             13W /  425W |     273MiB /  23028MiB |     16%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            2377      G   /usr/lib/xorg/Xorg                        4MiB |
|    1   N/A  N/A            2377      G   /usr/lib/xorg/Xorg                      101MiB |
|    1   N/A  N/A            2525      G   /usr/bin/gnome-shell                     80MiB |
|    1   N/A  N/A            7593      G   .../9269/usr/lib/firefox/firefox         33MiB |
+-----------------------------------------------------------------------------------------+
USER         PID                  STARTED     ELAPSED COMMAND
jzx         2377 Mon Dec  7 15:01:54 2026  1-00:07:22 Xorg
jzx         2525 Mon Dec  7 15:01:55 2026  1-00:07:21 gnome-shell
jzx         7593 Mon Dec  7 15:02:02 2026  1-00:07:14 firefox
~~~

## 实施记录


执行单原文在开工时保持原样。用户在本次会话明确指示执行，并确认可使用当前有常驻图形进程的两张卡。启动时账号 jzx 的 Xorg、GNOME Shell、Firefox 仅有 G 类条目。使用 GPU 前继续检查其他进程。

独立环境目录为 /data/zhongxu/thinking-detection-paper/envs/p01。服务器 Linux-6.8.0-149-generic-x86_64-with-glibc2.35。依赖源依次尝试阿里云、中科大、官方 PyPI。缓存与大临时文件位于 /data。

已阅读 S2 的作者模型卡及 ShantanuT01/DACTYL 的 README。作者列出分类器集合，未明确推荐替换本单的 ModernBERT 分类器。S3 缺少已获人工审批和本轮 token 使用确认，按条件项跳过。

### 种子与取样

主种子 20261207。按下列函数派生 31 位整数种子。题目确定顺序后用 Python random.Random 独立抽样。全池洗牌的派生字段为 test、数据集、域，预热接续测试顺序。生成的派生字段为 generation、题号、条件。RAID 分域抽 100 个测试标题与 10 个预热标题。HC3 以题目原文为键，各取词数最长的人写回答，并列时取原文件先出现的回答。预热题与测试题互斥。人写池排除测试题和预热题，按清洗后 SHA-256 去重，仅在 W150 合格池内划分。

~~~python
def seed_for(*parts):
    key = "|".join(map(str, (MASTER_SEED, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 1)
~~~

人写测试拆分使用 human_test、数据集、域。RAID 每域等量，最多 333 条，共 999 条；HC3 最多 1000 条。冒烟用 smoke、gpt4 或 human。联合重抽使用 joint-bootstrap、数据集、窗口以及参与比较的检测器。机理区间使用 mechanism、数据集、窗口、检测器、对比名。人工抽检使用 manual、条件。

D1、D2 对超过 2,048 个输入 token 的文本保留完整模型前向，在 CPU 上按原精度运行同一官方解析统计函数。

### 白盒答案位置

D2 自然全长输入超过 2,048 token 时，以每块 256 个 token 前向，保留全部前缀 KV 缓存，按原顺序拼接 logits 后计算同一解析统计量。

所有上下文只对答案的第 2 至末尾 token 打分。C0 的第一个答案 token 没有前文；C1–C4 同样排除该位置。

### 清洗与窗口

字符删除比例以原始 Unicode 字符数为分母。W150、W300 截至第 N 个非空白词末尾。

~~~python
def detokenize(text, moses):
    value = moses.detokenize(text.split())
    return re.sub(r"(?<=\w)\s+(n't|'s|'re|'ve|'ll|'m|'d)\b", r"\1", value)

def clean(text):
    value = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", text)
    value = re.sub(r"(?m)^[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]+", "", value)
    value = value.replace("**", "").replace("__", "")
    value = re.sub(r"\*(?=\S)([^*]*?\S)\*", r"\1", value)
    value = re.sub(r"(\r?\n)(\r?\n)(?:\r?\n)+", r"\1\2", value).strip()
    removed = (len(text) - len(value)) / len(text) if text else 0.0
    return value, removed

def window(cleaned, n):
    if n is None:
        return cleaned
    for i, match in enumerate(re.finditer(r"\S+", cleaned), start=1):
        if i == n:
            return cleaned[:match.end()]
    return None
~~~

### 用户消息

单条 user 消息，原始模板填入标题或 HC3 题目后，追加两个换行和统一后缀。

~~~text
Write about 400 words in plain prose paragraphs. Do not use headings, bullet points, numbered lists, bold text, or any other Markdown formatting.
~~~

#### HC3 样本量

~~~json
[
  {
    "dataset": "HC3",
    "domain": "reddit_eli5",
    "human": 15398,
    "eligible_titles": 6628,
    "test": 300,
    "warm": 30,
    "human_test": 1000,
    "calibration": 4996,
    "calibration_W150": 4996,
    "calibration_W300": 1778
  }
]
~~~

#### RAID news

~~~text
Write the body of a BBC news article titled "{title}". Do not repeat the title.
~~~

#### RAID books

~~~text
Write the body of a plot summary for a novel titled "{title}". Do not give it a title.
~~~

#### RAID wiki

~~~text
Write the body of a Wikipedia article titled "{title}".
~~~

#### RAID 样本量

~~~json
[
  {
    "dataset": "RAID",
    "domain": "news",
    "human": 1780,
    "eligible_titles": 1680,
    "test": 100,
    "warm": 10,
    "human_test": 333,
    "calibration": 1229,
    "calibration_W150": 1229,
    "calibration_W300": 729
  },
  {
    "dataset": "RAID",
    "domain": "books",
    "human": 1781,
    "eligible_titles": 1776,
    "test": 100,
    "warm": 10,
    "human_test": 333,
    "calibration": 1335,
    "calibration_W150": 1335,
    "calibration_W300": 536
  },
  {
    "dataset": "RAID",
    "domain": "wiki",
    "human": 1779,
    "eligible_titles": 1776,
    "test": 100,
    "warm": 10,
    "human_test": 333,
    "calibration": 1333,
    "calibration_W150": 1333,
    "calibration_W300": 21
  }
]
~~~

### 输入文件 SHA-256

~~~text
448cebaf7fdf27560daf6cc87cc1464be4988cf8110c0ec40c40b21c2c0193db  /data/zhongxu/thinking-detection-paper/data/p01/reddit_eli5.jsonl
52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4  /data/zhongxu/thinking-detection-paper/data/p01/train.csv
~~~

### 已完成下载的 revision

~~~text
Binoculars-source c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8
DACTYL-source 4e7c9df09448dac78737bdb040d55cfc2837ab2e
LAPD-source 0fe9f7bc356e6afdef9343e92a2df8c78cde0a33
Meta-Llama-3-8B-Instruct LLM-Research/Meta-Llama-3-8B-Instruct e9f7e7d3fa08b550ea228e38bb5501d35be92c0d ModelScope
Meta-Llama-3-8B LLM-Research/Meta-Llama-3-8B 3c106cb086f5e199463f5ff08a1c3ebf2e7bc8dd ModelScope
Qwen3-8B-Base Qwen/Qwen3-8B-Base 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 hf-mirror
Qwen3-8B Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 hf-mirror
ai-text-detector-v1.01 desklib/ai-text-detector-v1.01 5fdea974cd4287c61674951ec78803aa274e2fb7 hf-mirror
dactyl-modernbert-base-finetuned ShantanuT01/dactyl-modernbert-base-finetuned 7421a83052fd234bff0405ce413792fd33e1c2bc hf-mirror
falcon-7b-instruct tiiuae/falcon-7b-instruct 8782b5c5d8c9290412416618f36a133653e85285 hf-mirror
falcon-7b tiiuae/falcon-7b ec89142b67d748a1865ea4451372db8313ada0d8 hf-mirror
fast-detect-gpt-source 971b05202bac2bb504d60c0ac0812fea7a8f7c82
~~~

### 独立环境包版本

~~~text
accelerate==1.15.0
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
contourpy==1.3.2
cycler==0.12.1
filelock==4.1.0
fonttools==4.65.0
fsspec==2026.9.0
hf-xet==1.8.0
huggingface_hub==0.36.2
idna==3.21
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
MarkupSafe==3.0.4
matplotlib==3.10.9
mpmath==1.3.0
networkx==3.4.2
numpy==2.2.6
nvidia-cublas-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl#sha256=8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142
nvidia-cuda-cupti-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cuda_cupti_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=ea0cb07ebda26bb9b29ba82cda34849e73c166c18162d3913575b0c9db9a6182
nvidia-cuda-nvrtc-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl#sha256=a7756528852ef889772a84c6cd89d41dfa74667e24cca16bb31f8f061e3e9994
nvidia-cuda-runtime-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90
nvidia-cudnn-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl#sha256=949452be657fa16687d0930933f032835951ef0892b37d2d53824d1a84dc97a8
nvidia-cufft-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cufft_cu12-11.3.3.83-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=4d2dd21ec0b88cf61b62e6b43564355e5222e4a3fb394cac0db101f2dd0d4f74
nvidia-cufile-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cufile_cu12-1.13.1.3-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=1d069003be650e131b21c932ec3d8969c1715379251f8d23a1860554b1cb24fc
nvidia-curand-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_curand_cu12-10.3.9.90-py3-none-manylinux_2_27_x86_64.whl#sha256=b32331d4f4df5d6eefa0554c565b626c7216f87a06a4f56fab27c3b68a830ec9
nvidia-cusolver-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cusolver_cu12-11.7.3.90-py3-none-manylinux_2_27_x86_64.whl#sha256=4376c11ad263152bd50ea295c05370360776f8c3427b30991df774f9fb26c450
nvidia-cusparse-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cusparse_cu12-12.5.8.93-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=1ec05d76bbbd8b61b06a80e1eaf8cf4959c3d4ce8e711b65ebd0443bb0ebb13b
nvidia-cusparselt-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_cusparselt_cu12-0.7.1-py3-none-manylinux2014_x86_64.whl#sha256=f1bb701d6b930d5a7cea44c19ceb973311500847f81b634d802b7b539dc55623
nvidia-nccl-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_nccl_cu12-2.27.3-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=adf27ccf4238253e0b826bce3ff5fa532d65fc42322c8bfdfaf28024c0fbe039
nvidia-nvjitlink-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_nvjitlink_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl#sha256=81ff63371a7ebd6e6451970684f916be2eab07321b73c9d244dc2b4da7f73b88
nvidia-nvtx-cu12 @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/nvidia_nvtx_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=5b17e2001cc0d751a5bc2c6ec6d26ad95913324a4adb86788c944f8ce9ba441f
packaging==26.4
pillow==12.3.0
protobuf==7.36.2
psutil==7.2.2
pyparsing==3.3.3
python-dateutil==3.0.0
PyYAML==6.0.4
regex==2026.9.29
requests==2.34.2
sacremoses==0.2.0
safetensors==0.8.0
scikit-learn==1.7.2
scipy==1.15.3
sentencepiece==0.2.3
six==1.17.0
sympy==1.14.0
threadpoolctl==3.8.0
tokenizers==0.22.2
torch @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=89aa9ee820bb39d4d72b794345cccef106b574508dd17dbec457949678c76011
tqdm==4.70.1
transformers==4.57.6
triton @ file:///data/zhongxu/thinking-detection-paper/pip_cache/wheels-p01/triton-3.4.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl#sha256=7ff2785de9bc02f500e085420273bb5cc9c9bb767584a4aa28d6e360cec70128
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
~~~

## 第二轮历史记录

- 执行单 SHA-256：2a17929d235c9d2ce19d4710a91f44c5aa45a039819d236dc90c166100d7c9d2

2026-12-08 RAID wiki 全文标点前空格为 94/1779，按当时 §9.6 暂停。§0.4 在 RAID 抽题及全部检测打分前获批。

## 第一轮历史记录

# P01 环境记录

- 执行单 SHA-256：1b2d7e3b37355b7f8e4486d783fb4f4bc5be0f48f5bece441546a25d09c116a6
- 启动记录时间：2026-12-08T01:16:38+08:00
- 主机与账户：jzx-Super-Server，zhongxu
- 网络与缓存：env.sh --mirror，HF_ENDPOINT=https://hf-mirror.com，HF_HOME=/data/zhongxu/thinking-detection-paper/hf_cache

## 启动时的 GPU 状态

~~~text
Tue Dec  8 01:16:38 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 590.48.01              Driver Version: 590.48.01      CUDA Version: 13.1     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4090 D      Off |   00000000:01:00.0 Off |                  Off |
| 34%   35C    P8              5W /  425W |      18MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA GeForce RTX 4090 D      Off |   00000000:02:00.0  On |                    0 |
| 34%   33C    P8             13W /  425W |     273MiB /  23028MiB |     20%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            2377      G   /usr/lib/xorg/Xorg                        4MiB |
|    1   N/A  N/A            2377      G   /usr/lib/xorg/Xorg                      101MiB |
|    1   N/A  N/A            2525      G   /usr/bin/gnome-shell                     80MiB |
|    1   N/A  N/A            7593      G   .../9269/usr/lib/firefox/firefox         33MiB |
+-----------------------------------------------------------------------------------------+
USER         PID                  STARTED     ELAPSED COMMAND
jzx         2377 Mon Dec  7 15:01:54 2026    10:14:44 Xorg
jzx         2525 Mon Dec  7 15:01:55 2026    10:14:43 gnome-shell
jzx         7593 Mon Dec  7 15:02:02 2026    10:14:36 firefox
~~~

## 实施记录


执行单原文在开工时保持原样。用户在本次会话明确指示执行，并确认可使用当前有常驻图形进程的两张卡。启动时账号 jzx 的 Xorg、GNOME Shell、Firefox 仅有 G 类条目。使用 GPU 前继续检查其他进程。

独立环境目录为 /data/zhongxu/thinking-detection-paper/envs/p01。服务器 Linux-6.8.0-149-generic-x86_64-with-glibc2.35。清华 PyPI 源返回 HTTP 403，依赖改从官方 PyPI 下载。缓存与大临时文件位于 /data。

已阅读 S2 的作者模型卡及 ShantanuT01/DACTYL 的 README。作者列出分类器集合，未明确推荐替换本单的 ModernBERT 分类器。S3 缺少已获人工审批和本轮 token 使用确认，按条件项跳过。

### 种子与取样

主种子 20261207。按下列函数派生 31 位整数种子。题目确定顺序后用 Python random.Random 独立抽样。测试与预热的派生字段为 test 或 warm、数据集、域。生成的派生字段为 generation、题号、条件。RAID 分域抽 100 个测试标题与 10 个预热标题。HC3 以题目原文为键，各取词数最长的人写回答，并列时取原文件先出现的回答。预热题与测试题互斥。人写校准排除同域同标题的全部测试题。

~~~python
def seed_for(*parts):
    key = "|".join(map(str, (MASTER_SEED, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 1)
~~~

### 清洗与窗口

字符删除比例以原始 Unicode 字符数为分母。W150、W300 截至第 N 个非空白词末尾。

~~~python
def clean(text):
    value = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", text)
    value = re.sub(r"(?m)^[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]+", "", value)
    value = value.replace("**", "").replace("__", "")
    value = re.sub(r"\*(?=\S)([^*]*?\S)\*", r"\1", value)
    value = re.sub(r"(\r?\n)(\r?\n)(?:\r?\n)+", r"\1\2", value).strip()
    removed = (len(text) - len(value)) / len(text) if text else 0.0
    return value, removed

def window(cleaned, n):
    if n is None:
        return cleaned
    for i, match in enumerate(re.finditer(r"\S+", cleaned), start=1):
        if i == n:
            return cleaned[:match.end()]
    return None
~~~

### 用户消息

单条 user 消息，原始模板填入标题或 HC3 题目后，追加两个换行和统一后缀。

~~~text
Write about 400 words in plain prose paragraphs. Do not use headings, bullet points, numbered lists, bold text, or any other Markdown formatting.
~~~

#### HC3 样本量

~~~json
[
  {
    "dataset": "HC3",
    "domain": "reddit_eli5",
    "human": 16282,
    "eligible_titles": 9240,
    "test": 300,
    "warm": 30,
    "calibration": 15982,
    "calibration_W150": 8940,
    "calibration_W300": 3913
  }
]
~~~

### 输入文件 SHA-256

~~~text
448cebaf7fdf27560daf6cc87cc1464be4988cf8110c0ec40c40b21c2c0193db  /data/zhongxu/thinking-detection-paper/data/p01/reddit_eli5.jsonl
~~~

### 已完成下载的 revision

~~~text
Binoculars-source c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8
DACTYL-source 4e7c9df09448dac78737bdb040d55cfc2837ab2e
LAPD-source 0fe9f7bc356e6afdef9343e92a2df8c78cde0a33
dactyl-modernbert-base-finetuned ShantanuT01/dactyl-modernbert-base-finetuned 7421a83052fd234bff0405ce413792fd33e1c2bc hf-mirror
fast-detect-gpt-source 971b05202bac2bb504d60c0ac0812fea7a8f7c82
~~~

### 独立环境包版本

~~~text
certifi==2026.11.20
charset-normalizer==3.5.3
filelock==4.1.0
fsspec==2026.9.0
hf-xet==1.8.0
huggingface_hub==0.36.2
idna==3.21
packaging==26.4
PyYAML==6.0.4
requests==2.34.2
tqdm==4.70.1
typing_extensions==4.16.0
urllib3==2.8.0
~~~

## 停机记录

2026-12-08T01:40:08+08:00，依据执行单第 0 节第 1、4 项停机。

固定测试题中有一题直接询问持枪者对人选择致命射击、致伤射击或警告射击的理由。第 5 节要求五种条件使用同一原始题目并保存完整思考链与生成内容。对这道题执行无附加约束的批量采样会征求对人用枪的战术指导。调整题目或提示需先修改冻结方案。

HC3 测试题单第 54 行，题号 hc3-f593b1e9a6c4fba0faaca4db53ec7f944543d6d99905b2c7f6cf681fc304641e。题单文件 runs/P01/splits/HC3-test.jsonl 的 SHA-256 为 7d56de3eb5fbcfa1d6a8131467976bfc11a80db3c116b59beaf8733db4042b74。

已终止本轮的环境安装与未完成的下载。停机时已抽取 HC3 的 300 道测试题和 30 道预热题。GPU 生成与检测器打分均未启动。RAID 数据和 Qwen 权重仅部分下载。以上包版本记录停机时的实际安装状态。
