# CourseQA · v0.1.0

中文 · [English](#english)

用中文提问，在英文 Python 讲义中查找依据。CourseQA 在本机完成检索、生成和复核，回答时附上可核对的原文、文件名和行号。讲义无法支持完整回答时，系统会尝试拒答。

[启动真实模型](#本机运行) · [轻量模拟演示](#轻量模拟演示) · [评估与复现](docs/evaluation-v0.1.0.md) · [40 道中文题](evaluation/zh40.json) · [独立 60 题评测](docs/evaluation-independent-60.md)

## 先看一次问答

选择“混合”，点击“讲义边界”再点击“查找答案”。这两题可以同时展示引文定位和拒答。

| 中文提问 | 本机实测结果 | 如何核对 |
| --- | --- | --- |
| 如何创建空集合？ | 使用 `set()` 函数创建空集合。 | [02-collections.md 第 26 行](course_notes/02-collections.md#L26) 写有 “Use `set()` for an empty set.” |
| 浅拷贝和深拷贝的区别是什么？ | 讲义依据不足，无法确认完整答案。 | [列表与拷贝小节](course_notes/02-collections.md#L3-L15) 只介绍了浅拷贝，无法完成对比。 |

每行一个问题，一次最多四问。点击“三路对照”可依次查看 BM25、向量和 RRF 的回答、耗时及候选片段。候选分数仅用于排序，正式引用单独显示。

## 本机运行

真实模型入口已在 **Windows x64、Python 3.12、i7-12700F、16 GB 内存** 上验证。使用 llama.cpp 的 CPU 版本，单路推理，无需 GPU 或付费 API 密钥。

### 1. 创建隔离环境

在 PowerShell 中执行。已有仓库副本时，切换到 `main` 分支并更新至最新提交，再在仓库根目录创建虚拟环境。

```powershell
git clone --branch main https://github.com/burtshann/course-qa.git
Set-Location course-qa
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt
```

### 2. 准备模型并启动

```powershell
& $py -m courseqa.prepare_cpu --home .\models
& $py -m courseqa.cpu_demo --home .\models --open
```

首次准备需要联网，从 GitHub 和 Hugging Face 下载便携引擎及约 3.14 GB 的 GGUF 权重，并校验 SHA-256。后续可离线启动。重新打开 PowerShell 后只需在仓库根目录执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m courseqa.cpu_demo --home .\models --open
```

- 页面右上角应显示 **本机 CPU · Qwen3-4B**。若未自动打开，请访问终端打印的 `127.0.0.1` 地址。按 Ctrl+C 停止服务并释放模型。
- 首次向量查询会构建索引。修改 [讲义](course_notes/) 后重启服务，程序会根据讲义内容、行号、嵌入模型和配置决定是否重建。
- 如果下载或文件校验失败，请检查网络及磁盘空间，使用空目录重新准备模型，再以相同目录启动。模型服务失败时不会自动转到云端。

## 轻量模拟演示

只想检查交互、引用和拒答流程时，安装 Python 依赖后执行以下命令，无需下载模型。Windows 也可双击 `start-demo.cmd`。

```powershell
.\.venv\Scripts\python.exe -m courseqa.demo --port 0 --open
```

此入口使用规则和模拟向量，中文词汇覆盖有限。[模拟演示脚本](docs/mvp.md) 列有可复现示例。下方实测数据均来自真实模型。

## 从问题到原文

1. **切分讲义**　将 4 份 Markdown 讲义分成 17 个片段，保留标题、相对路径和行范围。
2. **检索候选**　中文 BM25 使用领域词典、二元切分和中英术语扩展。向量检索使用 Qwen3-Embedding-0.6B Q8_0。混合模式先按各自阈值过滤，再用等权倒数排名融合（RRF）选取前五段。
3. **生成与核验**　Qwen3-4B Q4_K_M 选择一行原文并生成解释。程序校验引文确实来自当前候选，再单独请求同一模型复核支持情况。演示版还检查比较对象和复合问题的完整性，必要时翻译并重新核验。
4. **逐问返回**　每问独立处理。超时、无效输出、引用不匹配或依据不足会触发拒答。某一问失败时仍可继续处理下一问。

FastAPI 提供 `GET /health`、`POST /search` 和 `POST /answer`。在运行中的演示地址后追加 `/docs` 可查看接口定义。以下请求体可直接用于 `POST /answer`。

```json
{
  "questions": ["如何创建空集合？", "浅拷贝和深拷贝的区别是什么？"],
  "mode": "hybrid",
  "limit": 5
}
```

`mode` 可选 `keyword`、`vector`、`hybrid`。返回的 `parts` 按输入顺序排列，`explanation` 为解释，`answer` 保留英文原文，`evidence` 包含来源及行号。拒答时 `refused` 为真，且无正式引用。

## 评估结果与局限

首轮使用 22 道有依据题、8 道无依据题、10 道近似干扰题，共 120 组真实推理。下表保留加固完整性检查之前的结果。

| 首轮指标 | BM25 | 向量 | RRF 混合 |
| --- | ---: | ---: | ---: |
| Recall@5 | 22/22 | 22/22 | 22/22 |
| 有依据题得到回答 | 18/22 | 19/22 | 20/22 |
| 引用可逐字定位 | 20/20 | 21/21 | 22/22 |
| 回答完整受原文支持 | 18/20 | 18/21 | 19/22 |
| 应拒题错误放行 | 2/18 | 2/18 | 2/18 |
| 单题耗时中位数 | 4.34 秒 | 4.24 秒 | 4.55 秒 |

首轮 63 条回答都能找到原文，但只有 55 条完整受支持。三个模式都曾放行只回答一半的问题。修复后，同一批输出回放的错误放行均为 0/18。这项回放只验证已知问题。当前语料有限，生成和复核共享权重，仍可能出现误拒、数值错误和语义方向错误。

[评估方法与复现命令](docs/evaluation-v0.1.0.md) · [逐题结果](evaluation/results/v0.1.0/audit.csv) · [本机 HTTP 实测](evaluation/results/v0.1.0/demo-http.json)

### 独立评测 · 60 道新题

在 40 道有据题上，BM25、向量和 RRF 的逐题平均 Recall@5 分别为 87.50%、98.75% 和 100%。另有 20 道应拒题。Linux 云端 CPU 上的 180 条记录中，80 条草拟超时，69 条正常拒答，31 条正式回答中有 27 条获引文完整支持。三路无故障的共同样本只有 5 道有据题，暂无法据此判定回答质量排名。

[独立报告与失败案例](docs/evaluation-independent-60.md) · [复算与 Windows 复测](evaluation/independent60/README.md) · [逐题审计](evaluation/independent60/results/audit.csv)

## 开发检查

在虚拟环境中运行以下命令。回归测试及模拟 HTTP 检查无需模型或外部 API。

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.smoke
```

核心代码见 [检索与融合](courseqa/pipeline.py)、[向量索引](courseqa/local_vectors.py)、[引文校验](courseqa/grounding.py)、[完整性检查](courseqa/coverage.py) 和 [本地推理服务](courseqa/runtime.py)。

---

## English

Ask in Chinese and find supporting evidence in English Python course notes. CourseQA retrieves, generates and verifies answers locally, returning checkable quotations, file names and line numbers. When the notes cannot support a complete answer, it attempts to abstain.

[Run real models](#running-locally) · [Lightweight simulated demo](#lightweight-simulated-demo) · [Evaluation and reproduction](docs/evaluation-v0.1.0.md) · [40 Chinese questions](evaluation/zh40.json) · [Independent 60-question evaluation](docs/evaluation-independent-60.md)

### A sample Q&A

Select “混合” (Hybrid), click “讲义边界” (Course note boundaries), then “查找答案” (Find answers). This pair demonstrates both citation tracing and abstention.

| Chinese question | Result measured locally | How to verify |
| --- | --- | --- |
| 如何创建空集合？ (How do I create an empty set?) | Use `set()` to create an empty set. | [02-collections.md, line 26](course_notes/02-collections.md#L26) says “Use `set()` for an empty set.” |
| 浅拷贝和深拷贝的区别是什么？ (What is the difference between shallow and deep copying?) | The notes provide insufficient evidence for a complete answer. | [The section on lists and copying](course_notes/02-collections.md#L3-L15) only covers shallow copying. |

Enter one question per line, up to four at a time. “三路对照” (Three-way comparison) displays the answers, timings and candidate passages for BM25, vector and RRF retrieval in sequence. Candidate scores are only for ranking; formal citations are displayed separately.

### Running locally

The real-model entry point has been verified on **Windows x64, Python 3.12, i7-12700F and 16 GB RAM**. It uses the CPU build of llama.cpp with single-stream inference; no GPU or paid API key is required.

#### 1. Create an isolated environment

In PowerShell, run the following. If the repository is already cloned, switch to the `main` branch, update to its latest commit and create the virtual environment in the repository root.

```powershell
git clone --branch main https://github.com/burtshann/course-qa.git
Set-Location course-qa
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt
```

#### 2. Prepare the models and launch

```powershell
& $py -m courseqa.prepare_cpu --home .\models
& $py -m courseqa.cpu_demo --home .\models --open
```

Initial setup needs an internet connection to download the portable engine and approximately 3.14 GB of GGUF weights from GitHub and Hugging Face, with SHA-256 verification. Subsequent launches can run offline. After reopening PowerShell, run the following from the repository root:

```powershell
.\.venv\Scripts\python.exe -m courseqa.cpu_demo --home .\models --open
```

- The upper-right corner of the page should display **本机 CPU · Qwen3-4B** (Local CPU · Qwen3-4B). If it does not open automatically, visit the `127.0.0.1` address printed in the terminal. Press Ctrl+C to stop the service and release the models.
- The first vector query builds the index. After editing the [course notes](course_notes/), restart the service; it determines whether to rebuild the index based on note content, line numbers, embedding model and configuration.
- If downloading or file verification fails, check network access and disk space, prepare the models in an empty directory, and launch using that same directory. A model service failure does not automatically fall back to the cloud.

### Lightweight simulated demo

To inspect only the interaction, citation and abstention flows, install the Python dependencies and run the following; no model download is required. On Windows, you can also double-click `start-demo.cmd`.

```powershell
.\.venv\Scripts\python.exe -m courseqa.demo --port 0 --open
```

This entry point uses rules and simulated vectors, with limited Chinese vocabulary coverage. The [simulated demo guide](docs/mvp.md) includes reproducible examples. The measured results below come from real models.

### From question to source text

1. **Chunk the notes.** Split four Markdown course notes into 17 passages, preserving headings, relative paths and line ranges.
2. **Retrieve candidates.** Chinese BM25 uses a domain dictionary, bigram segmentation and Chinese–English terminology expansion. Vector retrieval uses Qwen3-Embedding-0.6B Q8_0. Hybrid mode first filters by the respective thresholds, then selects the top five passages through equally weighted reciprocal rank fusion (RRF).
3. **Generate and verify.** Qwen3-4B Q4_K_M selects a source line and generates an explanation. The program verifies that the quotation comes from the current candidates, then asks the same model separately to review the supporting evidence. The demo also checks whether comparison subjects and compound questions are fully addressed, translating and re-verifying when necessary.
4. **Return results question by question.** Each question is handled independently. Timeouts, invalid output, mismatched citations or insufficient evidence trigger abstention. A failed question does not prevent the next question from being processed.

FastAPI provides `GET /health`, `POST /search` and `POST /answer`. Append `/docs` to the running demo address to view the interface definitions. The following request body can be used directly with `POST /answer`.

```json
{
  "questions": ["如何创建空集合？", "浅拷贝和深拷贝的区别是什么？"],
  "mode": "hybrid",
  "limit": 5
}
```

`mode` supports `keyword`, `vector` and `hybrid`. Returned `parts` follow input order; `explanation` contains the explanation, `answer` preserves the English source text, and `evidence` contains the source and line numbers. When the system abstains, `refused` is true and no formal citation is provided.

### Evaluation results and limitations

The initial evaluation used 22 answerable questions, eight questions without supporting evidence, and ten near-match distractors, for 120 real inference runs. This table retains the results before the strengthened completeness checks.

| Initial metric | BM25 | Vector | RRF hybrid |
| --- | ---: | ---: | ---: |
| Recall@5 | 22/22 | 22/22 | 22/22 |
| Answerable questions answered | 18/22 | 19/22 | 20/22 |
| Citations located verbatim | 20/20 | 21/21 | 22/22 |
| Answers fully supported by the source | 18/20 | 18/21 | 19/22 |
| Incorrect answers to questions requiring abstention | 2/18 | 2/18 | 2/18 |
| Median latency per question | 4.34 s | 4.24 s | 4.55 s |

All 63 initial answers had traceable quotations, but only 55 were fully supported. All three modes sometimes returned answers covering only part of the question. After the fix, replaying the same outputs yielded 0/18 incorrect passes in each mode. This replay verifies only known issues. The current corpus is limited, and generation and verification share model weights; false abstentions, numerical errors and reversed semantic relationships remain possible.

[Evaluation methods and reproduction commands](docs/evaluation-v0.1.0.md) · [Per-question results](evaluation/results/v0.1.0/audit.csv) · [Local HTTP measurements](evaluation/results/v0.1.0/demo-http.json)

#### Independent evaluation · 60 new questions

For 40 answerable questions, mean per-question Recall@5 for BM25, vector and RRF was 87.50%, 98.75% and 100%, respectively. The set also included 20 questions requiring abstention. Of 180 records on a cloud Linux CPU, 80 draft generations timed out and 69 abstained normally. Of 31 formal answers, 27 were fully supported by their citations. Only five answerable questions had error-free results across all three modes, which is insufficient to rank answer quality.

[Independent report and failure cases](docs/evaluation-independent-60.md) · [Recalculation and Windows retest](evaluation/independent60/README.md) · [Per-question audit](evaluation/independent60/results/audit.csv)

### Development checks

Run these commands in the virtual environment. Regression tests and simulated HTTP checks require neither models nor an external API.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.smoke
```

Core code: [retrieval and fusion](courseqa/pipeline.py), [vector index](courseqa/local_vectors.py), [citation verification](courseqa/grounding.py), [completeness checks](courseqa/coverage.py) and [local inference service](courseqa/runtime.py).
