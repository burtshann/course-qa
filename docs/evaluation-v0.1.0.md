# CourseQA v0.1.0 · 本机推理评估

[返回项目主页](../README.md) · [题目和目标行](../evaluation/zh40.json) · [逐题审计表](../evaluation/results/v0.1.0/audit.csv) · [汇总数据](../evaluation/results/v0.1.0/summary.json)

## 实验条件

Windows 10 x64，Intel Core i7-12700F，16 GB 内存，Python 3.12.16。llama.cpp b13368（`7b923e60a`）以 CPU 模式运行，8 个计算线程，单槽，批大小 512，禁用上下文滚动。生成温度 0，种子 137，关闭思考。权重及引擎的校验值见 [runtime.py](../courseqa/runtime.py) 和 [prepare_cpu.py](../courseqa/prepare_cpu.py)。

| 模型 | 上下文 | 启动 | 进程峰值工作集 |
| --- | ---: | ---: | ---: |
| [Qwen3-Embedding-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/tree/370f27d7550e0def9b39c1f16d3fbaa13aa67728) | 512 | 0.663 秒 | 597.82 MiB |
| [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b) | 1,536 | 2.155 秒 | 4,464.51 MiB |

首轮对照分两阶段单独启动模型。启动耗时从创建进程到服务就绪及身份验证通过，不含文件校验。内存采用 Windows `PeakWorkingSetSize`，不含 Python 和浏览器，不能相加视为整机同时峰值。首次建索引约 3.22 秒，复读和校验约 28 毫秒。演示入口会让两个进程同时驻留，并串行请求。

## 读懂结果

[题集哈希](../evaluation/results/v0.1.0/frozen.txt) 在首轮前固定。题目与既有测试无逐字重复，均围绕同一课程，词表也按课程术语设计。每题轮换三路检索顺序。生成只读取候选和问题，标准答案与目标行仅用于评分。

| 指标 | BM25 | 向量 | 混合 |
| --- | ---: | ---: | ---: |
| 首位命中 | 22/22 | 19/22 | 21/22 |
| Recall@5 | 22/22 | 22/22 | 22/22 |
| 正例回答 | 18/22 | 19/22 | 20/22 |
| 引用真实 | 20/20 | 21/21 | 22/22 |
| 完整支持 | 18/20 | 18/21 | 19/22 |
| 无依据题误放 | 0/8 | 0/8 | 0/8 |
| 近似干扰题误放 | 2/10 | 2/10 | 2/10 |
| 检索 P50 / P95（毫秒） | 0.037 / 0.081 | 103.52 / 135.95 | 107.10 / 133.16 |
| 单题 P50 / P95（秒） | 4.34 / 8.58 | 4.24 / 8.41 | 4.55 / 8.02 |

- 每道正例标一个文件及目标行。BM25 ≥ 1.0、余弦 ≥ 0.30，混合采用等权 RRF、k=60。过滤后前五段中任一段覆盖目标行即算命中。
- 引用真实性检查候选归属、文件路径、行范围和逐字原文。内容支持由 AI 助手逐条对照题意、解释和引文另行评定，[复核表](../evaluation/results/v0.1.0/review.json) 绑定该轮回答哈希。没有把运行时模型自己的复核结论当成评分。
- 合计延迟按题相加检索、生成及复核耗时，包含拒答，不计启动、索引、浏览器或演示页面的 HTTP 开销。P95 取 40 项中按耗时升序排列的第 38 项。每路只有 40 题，不能据此判断哪一路在其他课程上更好。

## 已知问题与回放

首轮 N01 只解释浅拷贝，N10 只给出除法结果，均未回答整个问题。A09 两路把赋值方向写反，计为歧义。A04 的余数答错，被复核拦下。A16 的正确短答“假”也曾被误拒。

演示版要求比较对象同时有依据，对同一行多个独立请求采取保守拒答。复用首轮候选及回答后，三路分别保留 18、19、20 道正例，错误放行均为 0/18。16 条英文解释触发了实际翻译和再次复核。规则参考了同题错误，因而这些数字只能说明回归情况。[回放明细](../evaluation/results/v0.1.0/post-review.json) 与 [三题 HTTP 验证](../evaluation/results/v0.1.0/demo-http.json) 单独提供。最终演示版未用另一批 40 道新题做独立验收。

## 复现

按 [README](../README.md) 安装依赖，在仓库根目录用 PowerShell 执行。要复算已存结果，只需 Python 环境，无需下载模型。下面将原始记录复制到新目录，避免覆盖版本内的结果。

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = ".\run-score-$(Get-Date -Format yyyyMMdd-HHmmss)"
Copy-Item -LiteralPath .\evaluation\results\v0.1.0 -Destination $out -Recurse
& $py -m evaluation.zh_score --out $out
```

如需重新推理，请先准备模型、退出演示，再用新目录运行。以下命令依次执行首轮策略、补充回放、评分和真实 HTTP 验证。

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = ".\run-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m evaluation.zh_run both --home .\models --out $out
& $py -m evaluation.post_review --home .\models --out $out
& $py -m evaluation.zh_score --out $out
& $py -m evaluation.live_cpu --home .\models --out $out
```

单独用最终演示逻辑从头生成全部 120 组回答时，用以下命令代替上一段，无需重复回放。

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = ".\demo-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m evaluation.zh_run both --demo --home .\models --out $out
& $py -m evaluation.zh_score --out $out
```

[检索记录](../evaluation/results/v0.1.0/retrieval.json) 和 [生成记录](../evaluation/results/v0.1.0/generation.json) 保留首轮时的代码哈希。之后增加了完整性检查和版本信息。新运行的 `full_support` 默认为空。复核每条实际放行的解释后，按示例填写新目录的 `review.json`，将 `answers_sha256` 设为本轮 `answers.jsonl` 的 SHA-256 小写值，再运行计分器。不可直接沿用旧评分。
