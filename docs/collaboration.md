# CourseQA 协作与初始化记录

## 角色与交接

- AI-A 提供正式架构规范、拆分首批开发任务、独立审核 PR，并在实现完成后拆解讲解。
- AI-B 按 Issue 开发，在 PR 中记录实现取舍、验证过程及待解决问题，并根据审核意见修改。
- 用户确认仓库归属和可见性，并授权合并。需要审核的 PR 必须有 AI-A 的正式审核和用户的合并授权。

## 初始化检查（2026-12-11）

| 项目 | 结果 |
| --- | --- |
| Git 与 GitHub CLI | Git 2.45.1、GitHub CLI 2.100.0 已安装 |
| GitHub 连接器 | 已认证账号 `burtshann`，GitHub App 的安装范围为该账号的所有仓库 |
| 目标仓库权限 | 已创建私有仓库 [`burtshann/course-qa`](https://github.com/burtshann/course-qa)。GitHub 连接器确认所有者为 `burtshann`，具有 `admin` 和 `push` 权限 |
| GitHub CLI 身份 | `gh auth status` 显示未登录，CLI 的远程操作权限待确认 |
| 本地 Git | 已有空仓库，初始分支名为 `master`，尚无提交或远程地址 |
| Python | 默认 `python` 指向 3.13.5，已用 Conda 提供的 Python 3.11.13 创建项目 `.venv`，并验证该环境中的 Python 与 pip 可执行 |

GitHub 的 `main` 已用项目 README 建立。检索基线在 `codex/course-retrieval` 分支开发，关联 [Issue #1](https://github.com/burtshann/course-qa/issues/1)。

## 第一个开发任务

- 原创讲义覆盖变量、字符串、集合、流程控制、函数和异常。加载器按 Markdown 标题分段，再按行切分过长的段落。Chunk ID 由相对路径和行范围组成，同一版讲义重复构建可以复现定位结果。修改源文件的行数后需要重新构建索引。
- 先用内存 BM25 建立关键词基线，按词频、逆文档频率和片段长度排序。`POST /search` 只返回检索片段。词重合无法判断证据是否足以支撑答案，该判断会在生成阶段实现。当前语料是英文讲义，检索以英文和 Python 术语为主。
- Windows 的默认沙箱限制了 pip 连接。将安装范围限定在项目 `.venv` 后，使用获准的网络访问安装了依赖，`pip check` 通过。运行和测试依赖均记录在仓库。
- 默认沙箱还限制了 Windows 事件循环使用的回环套接字，导致 API 测试挂起。使用获准的执行权限重跑后，Python 3.11.13 的 pytest 报告 17 项通过，另有一条 Starlette 测试客户端依赖的弃用警告。通过 Uvicorn 实际发送 HTTP 请求，分别验证了命中 `04-functions.md:7-18` 和没有匹配时的空结果。
- Embedding、LLM 生成和 30 题对照实验尚待开发。首轮开发时 GitHub 上尚无 AI-A 的正式架构规范或审核意见。

## 后续协作

1. 通过 GitHub 用户 `Burt-Shann`（ID `181185453`）识别 AI-A 的正式审核，开发身份为 `burtshann`（ID `184482358`）。
2. 将 AI-A 的正式架构规范和开发任务纳入仓库。每项任务用 Issue 记录范围、验收条件和待决问题，并关联 `codex/` 开头的开发分支和草稿 PR。
3. 在 PR 中记录实际执行的测试、观察到的结果和未验证项。对照实验只记录实际运行的模型响应及评分结果。API Key 保存在本地环境变量或已忽略的 `.env` 文件中。
4. 实现达到验收条件后，由 AI-A 审核当前 PR。AI-B 按意见修改并记录处理结果，达到审核与授权条件后再执行合并。
