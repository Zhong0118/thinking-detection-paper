# P01g-A v1 · 低误报条件下的模式切换复验

本包对应 [Zhong0118/thinking-detection-paper 821d6dd](https://github.com/Zhong0118/thinking-detection-paper/tree/821d6dd13478ab52a0bd36d13fecdeb02e2ba73b) 和 P01f 的 `F_20261211T182433Z`。由负责人把整个解压目录与 `00_Codex启动提示词.md` 一起交给 Codex。此包没有启动任何远程任务。

| 阅读顺序 | 用途 |
|---|---|
| 01_P01f复核与决策.md | 核对真实底表、限制及保留理由 |
| 02_实验方案与判读.md | 固定主指标、数据、质量检查、失败分支与解释范围 |
| 03_执行与验收.md | Mac 到 school 的具体执行步骤和回传白名单 |
| review_f.py | Python 标准库，核验已发布 F 的汇总和代码 |
| kit/g0_joint.py、kit/g0_f9.py | school 旧分数补算，不用 GPU |
| kit/g_split.py、kit/g_run.py、kit/g_stats.py、kit/school.sh | 分组抽题、生成评分、配对重抽和阶段入口 |
| kit/test_*.py | 本轮测试 |
| verification/ | 本地对旧表的复核输出及本包单测，绝非 G 的实测效果 |

**验证边界。** 已通过 F 的 22 项旧单测，G 的 18 项本地单测以及合成输入 5,000 次重抽的双分支导出检查。未连接 school，未测试真实 GPU 和远程私有文件。新代码依赖该项目的 P01、P01d、P01e、P01f 和指定的离线环境，不能在空目录直接训练或生成。须由现场 Codex 检查接口与数据，必要时按执行单适配。G 采用每库 120 正式题和 12 预热题，含历史校准题目复用，供一次同域复验。若只希望查看建议，阅读 01 与 02 即可。

