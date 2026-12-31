# CourseQA 本机候选版 · 逐问核对

## 同一输入中的连续追问

短路求值之后追问“这时表达式返回的是原来的对象吗”，可选阅读器会沿用上一问的表达式，并在对应段落中核对返回值与对象身份。附近的列表复制或别名说明不能证明逻辑表达式的返回对象。若下一问明确给出另一条逻辑表达式，会重新从共享候选中寻找它自己的依据。

当前版本仍可能误把浅复制当作展平列表的方法，或给循环的 `else` 引用条件分支段落。请同时核对回答和逐问引文。此功能用于评审和试用，默认入口保持原样。

先问函数返回变量、再问形参默认值时，第二问可省略函数名，但必须能在上次引用的同一个代码块内找到唯一的函数和对应形参。参数不匹配或有多种解释时拒答。

对于短路表达式右侧求值的必要条件，只从同一句中读取表达式、求值目标、`only if` 以及左操作数对应的真值要求。若问题明确给出相反真值，可以排除右侧求值。不会从这条必要条件推导充分性或返回值。支持的语法有限，结果仍需模型复核。

询问方法复制哪一层、单次添加几项或接着追问返回值时，核对讲义同一句中的调用写法和明确说明。不会把一次调用的结论推广到多次调用，也不会在不同方法之间借用返回值。

核验签名默认值时，模型同时看到原始问题、完整代码块和用函数名、形参名、字面量组成的断言。形参名和字面量来自同一处函数定义。界面仍只显示所问的值，引文保持原文。复核否决时仍整题拒答。

继续追问同一示例时优先沿用上个子问的确切代码块。函数签名的默认值、分支内赋值以及函数末尾的返回变量分别定位。只从明确的单一身份判断和直接赋值中提取常量或空容器，保留原文供模型核验。多重赋值、条件不匹配、需要执行代码或无法定位时拒答。

“什么时候计算右侧”和“整个表达式返回什么”要求不同的依据。对返回值、对象身份与余数符号分别核对引文，不能仅凭附近出现过相关词放行。规则仅覆盖有限的中英文问法，仍有漏检和误拒风险。

同一输入的子问全部通过才会展示结果。数组不同元素、不同请求和不同用户之间不传递上下文。默认 `/answer`、`/` 与检索接口保持原行为。

## 本地复核增强版

可选入口对每条回答进行证据检查。原 `/answer`、讲义、检索和模型参数均保持原样。下文的两步回放复现历史候选版的评测方式。评估完整路由时应直接调用 `/answer/evidence`，包括最终语境检查。

- 指向同一示例的明确续问只使用上个子问选中的段落。短路表达式和空花括号等需要对应的讲义原句。对象身份和省略参数的行为需要额外证据。模式覆盖有限，不构成普遍的语义证明。
- [结构化提取](../courseqa/evidence_facts.py)只处理有限的代码和讲义写明的枚举。对短代码读取简单参数默认值、位置、直接返回的名字和字面量项数。对行内示例读取指定表达式写明的结果，不执行代码或推算未展示的输出。无法唯一定位时拒答。
- 结构化结果从候选直接提取，保留完整原文和位置，并须通过原本的 Qwen 复核。模型否决时拒答。仅这些由结构直接得到的值允许使用引文里没有逐字出现的数量。此路径省去模型草拟，计时和调用次数应分开比较。其他问题沿用原本的生成、核验和翻译流程。

基于 PR #8 合并时的评测基线。采用新增入口，原版脚本、讲义、题集、检索和模型参数保持原样。原 60 题已用于分析与调整，只作回归，另留未见题做独立验收。

## 启动

在候选仓库根目录运行。使用项目已安装依赖的 Python 和包含 `bin\llama-server.exe` 与两份原始 GGUF 的工作目录。该目录会写入本次日志和索引，不要把只读模型源目录直接用作运行目录。下面的 PowerShell 示例假定当前目录为仓库根目录，开发环境在 .venv 中，已按 README 准备 models 文件夹。

```powershell
$work = (Get-Location).Path
$venv = Join-Path $work '.venv\Scripts\python.exe'
$models = Join-Path $env:TEMP ('courseqa-preview-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $models -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath "$work\models\bin" -Destination $models -Recurse
Get-ChildItem -LiteralPath "$work\models" -Filter '*.gguf' | Copy-Item -Destination $models
& $venv -B -m courseqa.evidence_demo --home $models
```

打开终端给出的 `http://127.0.0.1:端口/evidence`。同一进程的 `/` 和 `/answer` 仍使用原版。Ctrl+C 停止，运行时无需外部生成服务。使用其他设备时参考根目录 README 准备 Windows x64 模型目录。

## 接口

新入口 `POST /answer/evidence` 复用原有请求契约。每个数组元素检索一次。把一个输入切分成若干子问时，它们共享本次候选，全部通过才能显示回答。遇到故障或依据不足时，整条输入拒答，数组中的后续输入继续处理。

```json
{"questions":["字符串可以原地修改吗？列表可以修改吗？","文件打开示例中的文件名是什么？"],"mode":"hybrid","limit":5}
```

- `parts` 与请求顺序一致。`claims` 中每项独立保留子问、解释、候选 ID 和逐字引文。`citations` 按首次引用顺序去重，`answer` 由去重后的引文以换行连接。需要显示准确来源时请使用 `claims[].evidence`，只有唯一引用时才提供顶层 `evidence`。
- 多条 `claims` 共用同一行时会保留每条对应关系。完整代码块不含围栏标记，保留内部缩进与连续行号。代码只作为模型输入，不执行。网页用 `textContent` 展示内容。
- 拒答不包含正式答案、子问草稿、引文或解释。`candidates` 是检索诊断材料。模型故障与检索故障分别标为 `model_error` 和 `retrieval_error`。

## 实现边界

1. [拆问与检查](../courseqa/evidence_checks.py) 处理问号、分号、换行、部分追加要求和显式平行问法。最多 4 个子问。引号和反引号内的分隔符尽量保留。没有通用语义解析或跨轮指代推断。
2. [阅读器](../courseqa/evidence_reader.py) 对每个子问分别草拟和复核，翻译后再核验。数字、特殊方法、范围方向、特定关系与残留选项号另做检查。仅当抄录的英文句子在候选正文中逐字唯一时允许重新定位。按标识符和代码意图选择至多两个完整代码块，每块上限 480 UTF-8 字节。不保证所有代码问题都能触发，也可能因截断或过长而拒答。
3. [最终语境检查](../courseqa/evidence_scope.py) 只会把有冲突的复合回答改为拒答，不生成内容。它检查不同主题的错配和未引入新主题时指向另一段的“同一示例”。关键词覆盖有限，模型自评仍可能误判。
4. 原始模型、8 线程、单槽、每次请求 60 秒、种子 137、温度 0、检索阈值均沿用原版。拆问会增加调用次数，单题总耗时可能超过一次请求的时限。未调整默认检索模式。

## 复查与复跑

以下路径变量请指向新目录，避免复写归档。回归两步分开运行，先记录真实模型调用，再对其结果执行与新接口相同的确定性语境检查。只有第一步需要真实模型。接口复核单独使用 TestClient 和两个真实模型。

```powershell
$run = Join-Path $env:TEMP ('courseqa-run-' + [guid]::NewGuid())
& $venv -B -m pytest -q -p no:cacheprovider --basetemp "$run-tests"
& $venv -B -m evaluation.smoke
& $venv -B -m evaluation.evidence_validate
& $venv -B -m evaluation.evidence_run --home $models --out $run
& $venv -B -m evaluation.evidence_score $run "$run-review.json"
& $venv -B -m evaluation.evidence_http --home $models --out "$run-http"
```

新生成的复核表需要逐项核对。`correct` 要求答全且没有错误附加断言，`supported_by_claims` 还要求每个子问的引文单独支持相应解释，`note` 写理由。应拒却放行时两项均为 false。不要照搬其他运行的标签。`$baseline` 指向上轮 Windows 基线目录，含原始记录、复核表和 audit.csv。

```powershell
& $venv -B -m evaluation.evidence_compare $baseline $run "$run-review.json" "$run-comparison"
```

`raw` 保留最终语境检查前的评分，`final` 是加入该检查后的结果，`paired.csv` 按题号和路线列出三者。`responses.json` 含实际过滤决定和对应脚本哈希。`single_support` 保留 PR 的唯一引用标准，`joint_support` 允许多条引文逐问对应。耗时是实测检索及回答耗时，未把事后的语境过滤计入。基线归档使用 `evaluation/independent60/validate.py` 复算。补充工具 `evaluation.evidence_validate` 单独检查 60 道 BM25 的候选及顺序，仅允许分数有两个浮点间距以内的舍入偏差。
