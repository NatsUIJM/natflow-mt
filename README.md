# natflow-mt

**Source-Isolated Anti-Translationese LLM Translation Pipeline**
面向高质量英文→中文专业文献/教材/技术文档的去翻译腔自动化翻译管线。

`natflow-mt` 将实证最优的**方案 B（高保真直译 → 物理隔绝英文的特征定向母语润色 → 双语最小补丁门控）**固化为可断点续传、零冗余依赖、对 AI Agent 与命令行均高度友好的 Python CLI 工具。

---

## 为什么需要这条 Pipeline？

直接让大模型单轮英译中时，英文表层词元进入注意力上下文，叠加 SFT 平行语料的直译先验与信息论上的**准确率–自然度帕累托权衡**（COLM 2025），会导致严重的句法渗透（长定语堆叠、被动语态泛滥、连词与代词过载）。

`natflow-mt` 基于 2024–2026 年实证研究（Li et al., ACL 2025；Kunilovskaya et al., EAMT 2024；Noh et al., WMT 2026 MELT；Scalena & Sarti, EACL 2026）固化以下核心机制：

```mermaid
flowchart LR
    IN["输入：TXT / MD / PDF(页码或章节) / JSON分块 / Stdin"] --> S0["Step 0: 全局基调与术语锁定<br/>（严格不含全章大纲，防跨块泄露）"]
    S0 --> S1["Step 1: 高保真直译<br/>temp=0.1，100% 信息/数值/公式保真"]
    S1 -->|"物理剥离英文原文"| S2["Step 2: 无源特征定向中文润色<br/>temp=0.5，5项翻译腔纠偏 + 原生范文"]
    S2 --> S3["Step 3: 双语最小补丁门控<br/>temp=0.1，可配独立裁判模型防自偏置"]
    S3 -->|"检出硬伤"| S4["Step 4: 外科手术式局部修补<br/>（只改报错句，禁退回英文语序）"]
    S3 -->|"无硬伤"| OUT["输出：纯净文本 / Markdown + report.json"]
    S4 --> OUT
```

### 核心工程特性
- **物理隔离英文原文**：Step 2 润色阶段彻底隐藏英文源文，从上下文层面切断源语句法锚定。
- **防跨块大纲泄露**：Step 0 仅提取“读者基调 + 术语锁定表”，自动剥离全章大纲，支持 `--save-glossary` / `--glossary-file` 跨章节复用。
- **深度思考模型友好**：通过 `.env` 统一管理 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`、`LLM_REASONING_EFFORT`；默认**不传 `max_tokens`**（避免 `high` 推理模式截断正文），并强制校验 `finish_reason == "stop"` 与最小字数下限。
- **全格式 Agent 友好输入**：原生支持 `.txt` / `.md` / `.pdf`（按 `--chapter` 自动读目录或 `--pages A-B`）/ `.json` 自定义分块清单 / `stdin`，支持 `--json-summary` 机器可读汇总输出。
- **原子断点续传**：每步落盘 `checkpoint.json`，中断后重跑自动从断点恢复，零重复消耗。

---

## 快速开始

### 1. 环境准备（`uv` + Python 3.13）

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
# 主模型（任意 OpenAI 兼容接口，如 WorkBuddy 反向代理、OpenAI、DeepSeek、OpenRouter 等）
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

**翻译纯文本 / Markdown：**
```bash
uv run natflow-mt translate -i examples/sample_power_excerpt.txt -o out.txt --style textbook --json-summary
```

**查看 PDF 目录并翻译指定章节或页码：**
```bash
uv run natflow-mt inspect-pdf /path/to/book.pdf
uv run natflow-mt translate -i /path/to/book.pdf --chapter 1 -o ch1.txt --save-glossary book_glossary.txt
# 后续章节复用同一术语表，跳过 Step 0：
uv run natflow-mt translate -i /path/to/book.pdf --chapter 2 -o ch2.txt --glossary-file book_glossary.txt
```

**Agent 编排模式（传入精确清洗后的 JSON 分块清单）：**
```bash
uv run natflow-mt translate -i examples/sample_chunks.json -o out.txt --work-dir ./runs/demo --json-summary
```

---

## 风格预设与自定义范文

- `--style textbook`（默认）：工科/学术教材原生文风
- `--style tech`：技术文档与研究报告文风
- `--style article`：专栏与科普长文文风
- `--style-file my_style.txt`：自定义 2–3 段目标中文原生范文（Few-shot 锚定效果显著优于抽象形容词提示）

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
