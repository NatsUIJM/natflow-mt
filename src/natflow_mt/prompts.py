"""Optimized Scheme B prompts for Markdown input: Step 0 (Glossary+Tone ONLY) -> Literal -> Source-Isolated Polish -> Gate -> Patch."""

from __future__ import annotations

STYLE_PRESETS: dict[str, str] = {
    "textbook": """样文1（中文工科教材原生文风参考）：
电网频率是衡量电力系统有功功率平衡的核心指标。正常运行时，全网发电总出力与负荷总需求（含网损）时刻相等，系统维持在额定频率附近运行。一旦某台大型机组突发故障跳闸，发电出力瞬间出现缺口，转子动能随之释放，系统频率迅速跌落。为遏制频差扩大，各机组调速器自动增加原动机进汽或进水，通过一次调频稳住频率，再由调度中心下发指令完成二次调频，将频率拉回额定值。

样文2（中文工科教材原生文风参考）：
随着风电、光伏等新能源大规模并网，电力系统的运行特性发生深刻变化。一方面，风光出力受气象条件支配，随机性与波动性突出，传统“源随荷动”的平衡模式难以为继；另一方面，大量机组经电力电子变流器接入电网，削弱了系统惯量，使电网抵御频率和电压扰动的裕度收窄。因此，如何统筹利用广域风光互补特性、灵活储能与需求侧响应，已成为现代电力系统规划与运行的关键课题。""",
    "tech": """样文1（中文技术文档/研报原生文风参考）：
高并发场景下，连接池配置直接决定系统吞吐上限。连接数过少，请求在队列中积压，尾延迟迅速拉高；连接数过多，线程上下文切换与锁竞争加剧，反而拖垮数据库。工程实践中，应先通过压测定位拐点，再结合超时熔断与退避重试策略，把异常流量隔离在局部。

样文2（中文技术文档/研报原生文风参考）：
相比全量微调，推理期激活引导不改动模型权重，只需在中间层注入低维方向向量即可调整生成风格。这种方法部署成本低、切换灵活，但前提是目标风格在表征空间中近似线性可分；面对跨领域复杂约束时，仍需配合外部规则校验兜底。""",
    "article": """样文1（中文专栏/科普文章原生文风参考）：
很多人以为机器翻译读起来别扭，是因为模型没读懂原文。其实恰恰相反，大模型往往太忠实于原文的字面结构了。英文习惯把主干放在前面、定语和从句层层往后挂；中文却讲究先铺背景、再落结论，靠短句与意合推进。把英语语序原封不动搬进汉语，字字都对，连起来却总隔着一层塑料膜。

样文2（中文专栏/科普文章原生文风参考）：
好文章很少靠堆砌连接词维持逻辑。把“然而”“此外”“值得注意的是”统统删掉，如果上下两句依然严丝合缝，说明论证本身站得住；如果一删就散架，该改的往往不是连词，而是句子内部的语序和重心。""",
}


def get_style_exemplars(preset: str = "textbook", custom_text: str | None = None) -> str:
    if custom_text and custom_text.strip():
        return custom_text.strip()
    if preset not in STYLE_PRESETS:
        raise ValueError(f"Unknown style preset {preset!r}. Choose from: {', '.join(STYLE_PRESETS)}")
    return STYLE_PRESETS[preset]


def build_step0_prompt(sample_text: str, *, style_name: str = "textbook") -> str:
    """Extract ONLY audience/tone and locked bilingual glossary (NO chapter outline to avoid leakage)."""
    return f"""你是一名资深中英科技文献总编辑。请快速通读下面的英文 Markdown 原文，输出一份简洁的中文翻译规范（纯文本，控制在 600 字以内），**只包含以下两部分**（严禁写章节内容摘要或大纲）：

一、目标读者与行文基调
说明适配的中文读者群体与文体基调（参考预设：{style_name}），要求准确、克制、清晰、符合中文母语专业阅读习惯。

二、核心术语中英对照锁定表
列出原文中全部关键专业术语、缩写及专有名词的标准中文译名（格式：`英文术语—标准中文译名`），确保全文分块翻译时术语高度一致。

英文 Markdown 原文：
{sample_text}"""


def build_step1_literal_prompt(
    source_text: str,
    glossary: str,
    *,
    prev_tail: str = "",
    is_continuation: bool = False,
    plain_text: bool = False,
) -> str:
    tail_block = (
        f"\n上一段译文末尾（仅用于指代与术语衔接，切勿重复输出）：\n{prev_tail}\n"
        if prev_tail
        else ""
    )
    cont_rule = (
        "- 本片段承接前文，严禁自行编造“（第2部分）”等分块小标题，直接衔接正文段落。\n"
        if is_continuation
        else "- 严格保留原文实际出现的标题层级、图表与习题编号，不要增删标题。\n"
    )
    fmt_rule = (
        "- 输出纯净文本（去除 Markdown 标题井号与加粗符号，保留清晰的公式、表格对齐与图注）。"
        if plain_text
        else (
            "- 严格保留原有 Markdown 结构：标题层级（#）、行内与块级 LaTeX 公式（$...$ / $$...$$）原样不改、"
            "Markdown 表格结构完整、代码块原样保留、图片与链接 URL 原样不改（仅翻译图片说明/链接文字）。"
        )
    )
    return f"""你是一名严谨的专业翻译员。请将下方英文 Markdown 原文忠实地直译为中文。

要求：
1. 信息 100% 保真，一字不漏：完整保留全部事实、限定词（如“低于/通常/大约/可能/并非全部”）、数值、单位、公式及编号、表格数据、图注与标签、章节与习题编号。
2. 严格遵守下方术语锁定表。
3. 本阶段以忠实为第一原则，哪怕略显生硬也不要删减细节或自由发挥。
{cont_rule}{fmt_rule}
4. 直接输出译文正文，不要输出任何前言、注释或解释。

读者基调与术语表：
{glossary}
{tail_block}
英文 Markdown 原文：
{source_text}"""


def build_step2_polish_prompt(
    literal_zh: str,
    glossary: str,
    style_exemplars: str,
    *,
    plain_text: bool = False,
) -> str:
    """Source-isolated feature-guided native polish (NO English source text passed!)."""
    fmt_rule = (
        "- 输出纯文本（严禁使用 #、**、``` 等 Markdown 符号），保持清晰空行与表格/公式对齐。"
        if plain_text
        else (
            "- 严格保留全部 Markdown 语法元素：标题层级、LaTeX 公式（$...$ / $$...$$）、表格列结构、"
            "代码块、图片路径与链接 URL 一律不得破坏或删改。"
        )
    )
    return f"""你是一位资深中文文字编辑。下面是一份英文文献的中文直译初稿（已刻意隐藏英文原文，请你完全站在中文母语读者视角审改）。请将其润色为自然流畅、专业凝练的原生中文。

请重点执行以下 5 项英译中翻译腔定向纠偏：
1. 拆长定语：把“……的……的 + 名词”这类冗长前置修饰拆解为中文流水短句或动宾结构。
2. 被动改主动/无主句：把生硬的“被……”“由……所……”改为符合中文习惯的主动句、无主句或“可/需/通过……”句式。
3. 消除抽象名词化万能动词：将“进行分析/做出贡献/提供支持/实现提升/产生影响”等改写为精准动词。
4. 精简多余代词与显性连词：删去直译残留的满屏“它/它们/其/这”，自然省去生硬的“然而/此外/因此/值得注意的是”。
5. 按中文语序重组：将后置条件、原因或目的调整为中文惯用的“先背景条件、后核心结论”顺序。

风格参考样文（仅模仿其节奏与质感，切勿照搬内容）：
{style_exemplars}

红线要求：
- 严禁删减或弱化任何事实、数值、单位、边界限定词（如“低于”与“以下”、“无法”与“难以”）、公式及编号、表格数据、图注/标签或习题编号。
- 严格遵守术语锁定表，不得擅自替换专有名词或更改原文机构名。
{fmt_rule}
- 直接输出润色后的完整中文正文，不要附带任何说明或修改总结。

读者基调与术语表：
{glossary}

中文直译初稿：
{literal_zh}"""


def build_step3_gate_prompt(
    source_text: str,
    literal_zh: str,
    polished_zh: str,
    glossary: str,
) -> str:
    return f"""你是一名严苛的双语质量门控审校员。请对照【英文原文】与【直译初稿】，检查【润色稿】在去翻译腔过程中是否意外引入以下 4 类硬错误：
1. 信息删漏：丢失了原文/直译稿中的关键事实、数值、单位、LaTeX 公式、表格项、图片链接、图注/标签、习题小题或重要限定词。
2. 语义偏移：因果反转、物理/技术概念不准、边界或语气强度改变（例如“低于”误作“以下”、“无法”弱化为“难以”）。
3. 擅自脑补：增加了原文没有的论断，或擅自改动原文专有名词。
4. 术语漂移：违背术语锁定表约定。

重要禁令：
- 只要核心语义与细节准确，**严禁**因句式拆合、删去多余连词/代词或被动改主动而报错。
- 不要重写全文！仅输出标准 JSON 数组，每项格式：
  {{"type": "信息删漏|语义偏移|擅自脑补|术语漂移", "source_basis": "原文依据", "current_zh": "润色稿问题句", "minimal_patch": "最小修补建议（保持润色稿流畅中文风格，禁止退回英文句法）"}}
- 如全部通过校验，只返回 []。

读者基调与术语表：
{glossary}

【英文原文】：
{source_text}

【直译初稿】：
{literal_zh}

【润色稿】：
{polished_zh}"""


def build_step4_patch_prompt(
    polished_zh: str,
    issues_json: str,
    *,
    plain_text: bool = False,
) -> str:
    fmt_rule = (
        "- 保持纯文本格式（严禁 Markdown 符号 #、**、```）。"
        if plain_text
        else "- 保持原有 Markdown 标题、LaTeX 公式、表格、代码块与图片链接完好无损。"
    )
    return f"""你是一位资深中文文字编辑。请严格按【门控修补清单】对【润色稿】做最小外科手术式修改。

要求：
1. 仅修改清单中指出的问题处，保留其余句子的自然中文流畅度，严禁退回直译腔。
2. {fmt_rule}
3. 直接输出修补后的完整本节正文，不要加任何解释或前言。

【门控修补清单】：
{issues_json}

【润色稿】：
{polished_zh}"""
