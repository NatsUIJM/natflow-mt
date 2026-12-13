# natflow-mt

**Source-Isolated Anti-Translationese LLM Translation Pipeline for Markdown**
面向高质量英文 Markdown 文献/教材/技术文档的去翻译腔自动化翻译管线。

`natflow-mt` 将实证最优的**方案 B（高保真直译 → 物理隔绝英文的特征定向母语润色 → 双语最小补丁门控）**固化为轻量、可断点续传、仅需 `python-dotenv` 单一运行时依赖的 Python CLI 工具。

> **设计边界（Unix 职责单一原则）**：`natflow-mt` **仅接受 Markdown（`.md` / `.markdown` 或 `stdin`）作为输入**，不内置脆弱的 PDF/DOCX 解析器。对于 PDF、扫描件、公式/多栏教材，请先由上游专业解析工具（如 [MinerU](https://github.com/opendatalab/MinerU)、Marker、Docling 等）解析为干净 Markdown 后再送入本管线。

---

## 为什么需要这条 Pipeline？

直接让大模型单轮英译中时，英文表层词元进入注意力上下文，叠加 SFT 平行语料的直译先验与信息论上的**准确率–自然度帕累托权衡**（COLM 2025），会导致严重的句法渗透（长定语堆叠、被动语态泛滥、连词与代词过载）。

`natflow-mt` 基于 2024–2026 年实证研究（Li et al., ACL 2025；Kunilovskaya et al., EAMT 2024；Noh et al., WMT 2026 MELT；Scalena & Sarti, EACL 2026）固化以下闭环：

```mermaid
flowchart LR
    UP["上游解析：MinerU / Marker / Docling"] --> IN["输入：标准 Markdown (.md / stdin)"]
    IN --> S0["Step 0: 全局基调与术语锁定<br/>（严格不含全章大纲，防跨块泄露）"]
    S0 --> S1["Step 1: 高保真直译<br/>temp=0.1，保留公式/表格/图片链接"]
    S1 -->|"物理剥离英文原文"| S2["Step 2: 无源特征定向中文润色<br/>temp=0.5，5项翻译腔纠偏 + 原生范文"]
    S2 --> S3["Step 3: 双语最小补丁门控<br/>temp=0.1，可配独立裁判模型防自偏置"]
    S3 -->|"检出硬伤"| S4["Step 4: 外科手术式局部修补<br/>（只改报错句，禁退回英文语序）"]
    S3 -->|"无硬伤"| OUT["输出：中文 Markdown (.md) 或纯文本 (.txt) + report.json"]
    S4 --> OUT
```

### 核心工程特性
- **纯 Markdown 原生分块**：按 `#` 标题层级语义切分，严格保护 `$$...$$` 块级公式、围栏代码块与 Markdown 表格不被腰斩；翻译全程保留 LaTeX 公式与图片相对路径。
- **物理隔离英文原文**：Step 2 润色阶段彻底隐藏英文源文，从上下文层面切断源语句法锚定。
- **防跨块大纲泄露**：Step 0 仅提取“读者基调 + 术语锁定表”，自动剥离全章大纲，支持 `--save-glossary` / `--glossary-file` 跨章节复用。
- **深度思考模型友好**：通过 `.env` 统一管理 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`、`LLM_REASONING_EFFORT`；默认**不传 `max_tokens`**（避免 `high` 推理模式截断正文），并强制校验 `finish_reason == "stop"` 与最小字数下限。
- **极简依赖 + 原子断点续传**：仅 1 个第三方运行时依赖（`python-dotenv`）；每步落盘 `checkpoint.json`，中断后重跑零重复消耗；支持 `--json-summary` 便于 AI Agent 编排。

---

## 快速开始

### 1. 安装（`uv` + Python 3.13）

```bash
git clone https://github.com/NatsUIJM/natflow-mt.git
cd natflow-mt
uv sync --extra dev
```

### 2. 配置 `.env`

```bash
cp .env.example .env
```

编辑 `.env`：

```env
# 主模型（任意 OpenAI 兼容接口）
LLM_BASE_URL=http://127.0.0.1:8788/v1
LLM_API_KEY=your-api-key-here
LLM_MODEL=deepseek-v4.1-flash

# 推理强度：off | low | medium | high | max（留空则不传该字段）
LLM_REASONING_EFFORT=high

# 建议留空（不传 max_tokens），防止高推理强度下正文被截断
LLM_MAX_TOKENS=
LLM_TIMEOUT_SEC=300

# 可选：为 Step 3 双语门控指定独立裁判模型（留空默认复用主模型）
AUDIT_LLM_BASE_URL=
AUDIT_LLM_API_KEY=
AUDIT_LLM_MODEL=
AUDIT_LLM_REASONING_EFFORT=
```

验证配置与连通性：

```bash
uv run natflow-mt check-env
```

### 3. 常用命令

**翻译 Markdown 输出 Markdown（默认按输出后缀自动识别 `.md` / `.txt`）：**
```bash
uv run natflow-mt translate -i examples/sample_power_excerpt.md -o out.md --style textbook --json-summary
```

**输出纯文本（自动去 Markdown 井号与加粗）：**
```bash
uv run natflow-mt translate -i chapter1.md -o chapter1.txt --style textbook
```

**多章节复用统一术语表（配合 MinerU 解析出的多章 Markdown）：**
```bash
uv run natflow-mt translate -i ch1.md -o ch1_zh.md --save-glossary book_glossary.txt
uv run natflow-mt translate -i ch2.md -o ch2_zh.md --glossary-file book_glossary.txt
```

**通过管道（`stdin`）接入 Agent 工作流：**
```bash
cat chapter1.md | uv run natflow-mt translate -i - -o chapter1_zh.md --json-summary
```

---

## 风格预设与自定义范文

- `--style textbook`（默认）：工科/学术教材原生文风
- `--style tech`：技术文档与研究报告文风
- `--style article`：专栏与科普长文文风
- `--style-file my_style.txt`：自定义 2–3 段目标中文原生范文

---

## 测试

```bash
uv run pytest -q
```

---

## 参考文献与理论依据

- Li et al. (ACL 2025), *Lost in Literalism: How Supervised Training Shapes Translationese in LLMs*
- Flamich, Vilar, Peter & Freitag (COLM 2025), *You Cannot Feed Two Birds with One Score: the Accuracy-Naturalness Tradeoff in Translation*
- Kunilovskaya et al. (EAMT 2024), *Mitigating Translationese with GPT-4: Strategies and Performance*
- Noh et al. (WMT 2026), *Lost in Mimicry: Verified Training-Free Post-Editing for LLM Translationese (MELT)*
- Scalena, Sarti et al. (EACL 2026), *Steering Large Language Models for Machine Translation Personalization*

## License

MIT
