# CourseQA 独立 60 题评测

[评测报告](../../docs/evaluation-independent-60.md) · [冻结清单](lock.json) · [参考答案和证据](gold.json) · [逐题结果](results/audit.csv) · [原始推理记录](results/answers.jsonl)

在包含本目录的检出副本中，从仓库根目录执行命令。基线为 `b97a51f`，与 v0.1.0 文件树相同。基线提交本身不含本目录。推理脚本会核对基线讲义、业务代码和冻结输入的 SHA-256。本次归档没有更改原始模型请求、题集或评分结论。

## 只复算已存结果

推荐使用 Python 3.12 和项目虚拟环境。已按仓库 README 安装依赖时可直接运行最后两条命令。在 PowerShell 中将 python 替换为 `.\.venv\Scripts\python.exe`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python evaluation/independent60/bench.py check
python evaluation/independent60/validate.py
```

不下载模型。验证器用 Git 读取冻结前的基线文件树核对历史题目，因此完整查重需要本地含 `b97a51f` 的 Git 历史。它还检查全部 60 条 BM25 排名、模型记录与复核哈希、补充接口的顺序和状态，在临时目录分别复算两端各 180 条，并与归档的 audit.csv、summary.json、paired.json 逐字节比较。BM25 候选数量、标识和顺序必须完全一致。仅重算分数可有至多两个相邻浮点步长的舍入差异，非有限值直接失败。归档中保留原始 bench.py 和 batch.py 的散列，validate.py 已适配仓库内查重。

## 持续集成中的离线复算

测试工作流先在当前代码上运行单元测试，再从本地完整 Git 历史创建一个临时检出，固定到 `b97a51f`。以这个基线目录为工作目录，执行当前 PR 的 `evaluation/independent60/validate.py`。验证器从脚本目录读取冻结题集和两端原始记录，从工作目录加载历史业务代码与讲义。这一步无需下载模型或重新推理，也不改动当前工作树。

若当前业务代码已改变，请用同样的方式复算。在包含基线历史的临时检出根目录，运行 `python -B <评测分支的绝对路径>/evaluation/independent60/validate.py`。直接在已改动业务代码的目录运行校验仍会报告源码漂移。

## Windows 本机复测

先关闭演示服务，使用原项目的 Windows x64 虚拟环境和已校验的本地模型目录。在包含本评测目录的仓库根目录运行以下命令。模型也可通过 `--home` 指向其他已有目录。

```powershell
.\.venv\Scripts\python.exe .\evaluation\independent60\rerun.py --home .\models
```

脚本依次运行三路检索、最终 DemoReader、生成待复核表。输出为新的 `run-independent60-日期-时间` 目录及同名 ZIP，包含运行环境概要、锁定清单、候选、回答、生成元数据与待填表。ZIP 不含模型、缓存、服务器日志或密钥。尚未做语义评分时，请保留空白评级。脚本不会发送任何文件。若没有模型，可按[项目安装步骤](../../README.md#本机运行)先准备。[Windows 原版复测与两端对照](../../docs/evaluation-independent-60.md#windows)已归档在 [windows](windows/)，可与 [Linux 记录](results/) 分开复算。

## Linux x86-64 重新推理

使用官方 [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) Ubuntu CPU 包。prepare 下载并校验发行包及项目指定的两份 GGUF，约 3.2 GB。请使用新的模型目录或已校验的可信目录。推理仅连接本机。首次运行之后可跳过 prepare。

```bash
python evaluation/independent60/bench.py prepare --home models
python evaluation/independent60/bench.py retrieve --home models --out run-60
OMP_WAIT_POLICY=PASSIVE python evaluation/independent60/bench.py generate --home models --out run-60
python evaluation/independent60/score.py run-60 --form
```

每次推理请用新目录。生成阶段让 OpenMP 等待线程休眠，线程数仍为 8。只测检索可在 retrieve 后直接运行 score.py。没有模型时可执行 `python evaluation/independent60/bench.py bm25 --out run-bm` 和 `python evaluation/independent60/score.py run-bm`，未测项为 null。精确的 Linux 依赖快照见 [environment.txt](environment.txt)。

## 评分与离线查看

对新运行填完 review.json 后再执行以下命令，将 run-60 换成本轮目录。要查看归档，先将本目录下的 results 整个复制到新的 run-60，归档已经带有复核表。

```bash
python evaluation/independent60/paired.py run-60
python evaluation/independent60/viewer.py run-60
```

paired.py 先复算主表，再输出各路剔除故障和三路均无故障的配对统计。viewer.py 生成可离线筛选的 compare.html，勾号指包含目标行的候选段。若只生成新运行的 review.json，请使用 score.py 的 --form 参数。rerun.py 已自动完成此步。

## 输入与复核方式

- `queries.json` 只有 ID 和问题。`gold.json` 包含参考答案、拒答依据、全部必要来源、行号和原文。`rubric.json` 在推理前定下主口径。`novelty.json` 存放每题与 76 条历史样例记录的最高字符相似度和最近问题，计算用 NFKC、casefold、去标点空白和下划线后的 SequenceMatcher。英文集和边界集共享一道旧题。相似度仅作筛查。
- `bench.py` 仅把问题及项目检索出的原始片段交给最终 DemoReader。启动前对锁定文件做字节校验。两阶段与仓库 zh_run 的最终演示路径一致。每个模式各自请求查询向量或计算词法排名。检索时间含查询嵌入，生成时间含草拟、核验、翻译及再核验。计时用单调时钟，逐题相加后再取分位数。未计启动、建索引、前端和外层 HTTP。
- `score.py --form` 将同题、同解释、同引文位置和内容的正式回答合并，隐藏模式，每张卡保留题目、标准和证据。复核人对照 gold 填 `correct` 与 `supported` 为 JSON 布尔值，并在 `note` 写理由。前者要求全部要点均正确，无相反、遗漏、含混或臆造。后者要求前者成立且单条引文能支持整题答案。应拒题被放行时两项均为 false。不得沿用不同运行的标签。拒答和运行故障由程序分开判定。
- 评分器验证检索顺序、样本覆盖、索引指纹、生成记录与复核哈希，并对照讲义逐字验证引文。每条指标的 n、d 和 rate 分别为分子、分母、比率，空分母为 null。`first_any` 表示首段覆盖至少一个目标。`recall5_all` 是整题全覆盖，`recall5_macro` 是各题目标段召回比例的均值，`recall5_micro` 按全部目标段计。不同问法可以共享同一讲义段，避免把 45 个目标误读为 45 个不同片段。
- 审计表的 `outcome` 表示最后一步的可观察结果。草拟输出 0 与格式无效归为同一类，复核否决与程序完整性否决分开。运行故障不算正确拒答。完整原始调用保存在 answers.jsonl。若要研究失败机制，应同时核对候选、原文和调用链。

## 补充接口检查

```bash
OMP_WAIT_POLICY=PASSIVE python evaluation/independent60/batch.py --home models --out run-batch
```

两个模型同时驻留。脚本通过 FastAPI TestClient 调用原有 CPU 演示应用的 POST /answer，使用 O01、Z01，每种模式各请求一次，核对响应顺序。保留完整响应和总耗时，含首次向量索引构建。[该记录](batch/batch.json)单独保存，不把重复题纳入 60 题得分。Windows 请省略 OpenMP 变量前缀。
