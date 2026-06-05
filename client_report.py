"""
client_report.py — Robin v5.2 客户报告生成模块

功能：
  1. 安全过滤：排除已知临床安全失败的药物
  2. 新颖性评分：基于药名+疾病的 PubMed 命中数判断
  3. 客户报告：生成可直接交付的中文执行摘要

设计原则：
  - 完全与疾病无关，适用于任意疾病的重定位结果
  - 不依赖外部 API key（仅用 LiteLLM 和 PubMed E-utilities）
"""

import logging
import re
import time
from pathlib import Path
from typing import Optional

import litellm
import requests

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# 1. 安全过滤
# ─────────────────────────────────────────────────────────────

# 已知因安全原因终止临床试验的药物（通用，跨疾病适用）
KNOWN_SAFETY_FAILURES: dict[str, str] = {
    "mcc950":            "Phase II 因肝毒性终止（类风湿关节炎）",
    "crid3":             "Phase II 因肝毒性终止（类风湿关节炎）",
    "cp-456773":         "Phase II 因肝毒性终止（类风湿关节炎）",
    "bardoxolone":       "BEACON 试验因心血管事件终止（慢性肾病）",
    "cddo-me":           "BEACON 试验因心血管事件终止（慢性肾病）",
    "rta 402":           "BEACON 试验因心血管事件终止（慢性肾病）",
    "rta402":            "BEACON 试验因心血管事件终止（慢性肾病）",
    "aducanumab":        "FDA 争议性批准，疗效存疑",
    "verubecestat":      "Phase III 因无效+认知下降终止",
    "semagacestat":      "Phase III 因认知恶化终止",
    "iniparib":          "Phase III 未能重现 Phase II 结果",
}


def safety_filter(
    candidates: list[dict],
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """
    过滤已知安全失败的药物。

    Returns:
        (safe_candidates, excluded_candidates)
    """
    safe, excluded = [], []
    for h in candidates:
        name = (h.get("candidate_name") or h.get("name", "")).lower()
        fail_reason = None
        for keyword, reason in KNOWN_SAFETY_FAILURES.items():
            if keyword in name:
                fail_reason = reason
                break
        if fail_reason:
            if verbose:
                print(f"  [安全过滤] ⚠️  排除 {h.get('candidate_name', h.get('name'))}: {fail_reason}")
            h["excluded_reason"] = fail_reason
            excluded.append(h)
        else:
            safe.append(h)
    return safe, excluded


# ─────────────────────────────────────────────────────────────
# 2. PubMed 新颖性评分
# ─────────────────────────────────────────────────────────────

# 疾病别名映射(用于 PubMed OR 查询,避免 exact-phrase 漏检)
# v5.3.1 修复: 原版只用 disease_name 全称做 exact match,导致 Fenofibrate × AMD
# 这种实际有大量文献的组合被误报"零文献,极高新颖"。
# 解决方案: 用同义词 OR 查询匹配更多文献。
#
# 维护说明: 新接入一个疾病时,在这里加一行别名即可。键用 lowercase。
_DISEASE_ALIASES: dict[str, list[str]] = {
    # ─── 视网膜 / 眼科 ───
    "dry age-related macular degeneration": [
        "dry AMD", "AMD", "age-related macular degeneration",
        "geographic atrophy", "nonexudative AMD", "atrophic AMD",
        "macular degeneration",
    ],
    "wet age-related macular degeneration": [
        "wet AMD", "neovascular AMD", "exudative AMD",
        "choroidal neovascularization", "CNV",
    ],
    "diabetic retinopathy": [
        "diabetic retinopathy", "DR", "diabetic macular edema", "DME",
    ],
    "retinitis pigmentosa": ["retinitis pigmentosa", "RP"],
    "glaucoma": ["glaucoma", "primary open-angle glaucoma", "POAG", "intraocular pressure"],

    # ─── 神经退行性 ───
    "alzheimer's disease": [
        "Alzheimer", "Alzheimer disease", "AD",
        "Alzheimer's", "dementia of Alzheimer type",
    ],
    "parkinson's disease": [
        "Parkinson", "Parkinson disease", "PD", "Parkinson's",
        "parkinsonism",
    ],
    "huntington's disease": ["Huntington", "Huntington disease", "HD"],
    "amyotrophic lateral sclerosis": ["ALS", "amyotrophic lateral sclerosis", "motor neuron disease"],
    "multiple sclerosis": ["MS", "multiple sclerosis", "demyelinating disease"],

    # ─── 代谢 / 心血管 ───
    "type 2 diabetes": [
        "T2D", "T2DM", "type 2 diabetes mellitus", "NIDDM",
        "type II diabetes", "non-insulin-dependent diabetes",
    ],
    "type 1 diabetes": ["T1D", "T1DM", "type 1 diabetes mellitus", "IDDM"],
    "obesity": ["obesity", "obese"],
    "non-alcoholic fatty liver disease": [
        "NAFLD", "NASH", "non-alcoholic steatohepatitis",
        "metabolic dysfunction-associated steatotic liver disease", "MASLD",
    ],
    "heart failure": ["heart failure", "HF", "HFrEF", "HFpEF", "cardiac failure"],
    "atherosclerosis": ["atherosclerosis", "atherosclerotic", "coronary artery disease", "CAD"],
    "hypertension": ["hypertension", "high blood pressure", "hypertensive"],
    "chronic kidney disease": ["CKD", "chronic kidney disease", "chronic renal failure", "ESRD"],

    # ─── 呼吸 ───
    "idiopathic pulmonary fibrosis": ["IPF", "idiopathic pulmonary fibrosis", "pulmonary fibrosis"],
    "chronic obstructive pulmonary disease": ["COPD", "chronic obstructive pulmonary disease", "emphysema"],
    "asthma": ["asthma", "asthmatic"],

    # ─── 自身免疫 / 炎症 ───
    "rheumatoid arthritis": ["rheumatoid arthritis", "RA"],
    "systemic lupus erythematosus": ["SLE", "lupus", "systemic lupus erythematosus"],
    "psoriasis": ["psoriasis", "psoriatic"],
    "inflammatory bowel disease": [
        "IBD", "inflammatory bowel disease", "Crohn", "Crohn's disease",
        "ulcerative colitis", "UC",
    ],

    # ─── 肿瘤(通用) ───
    "breast cancer": ["breast cancer", "breast carcinoma", "mammary carcinoma"],
    "lung cancer": ["lung cancer", "lung carcinoma", "NSCLC", "non-small cell lung cancer", "SCLC"],
    "colorectal cancer": ["colorectal cancer", "CRC", "colon cancer", "rectal cancer"],
    "pancreatic cancer": ["pancreatic cancer", "pancreatic ductal adenocarcinoma", "PDAC"],
    "glioblastoma": ["glioblastoma", "GBM", "glioma"],
}


def _build_disease_query(disease_name: str) -> str:
    """
    生成 PubMed OR 查询字符串,匹配多个疾病别名。
    如果疾病不在 _DISEASE_ALIASES 字典里,fallback 到原 disease_name 单查询。

    Returns:
        例如 ("dry AMD"[tiab] OR "AMD"[tiab] OR "age-related macular degeneration"[tiab])
    """
    aliases = _DISEASE_ALIASES.get(disease_name.lower().strip(), [])

    # 确保原始名字也在查询里(防止字典缺别名时漏)
    if disease_name not in aliases:
        aliases = [disease_name] + aliases

    # 去重保序
    seen = set()
    unique_aliases = []
    for a in aliases:
        key = a.lower()
        if key not in seen:
            seen.add(key)
            unique_aliases.append(a)

    # 构造 OR 查询: ("alias1"[tiab] OR "alias2"[tiab] ...)
    # [tiab] = title/abstract field, 比全文搜更精确
    parts = [f'"{a}"[tiab]' for a in unique_aliases]
    return "(" + " OR ".join(parts) + ")"


def pubmed_hit_count(drug_name: str, disease_name: str) -> int:
    """
    查询 PubMed 上 drug_name + disease_name 的文献数量。
    返回 -1 表示查询失败。

    v5.3.1 修复:
      - disease_name 改为 OR 查询多个别名(避免 exact-phrase 漏检)
      - 用 [tiab] field 限制在标题/摘要,过滤掉只在 reference 里提到的论文
      - 同时降低对长疾病名(如 "dry age-related macular degeneration")的命中率歧视
    """
    # 提取药物核心名称(去掉括号内容)
    core_name = re.sub(r'\(.*?\)', '', drug_name).strip().split()[0]

    # 用别名 OR 查询构造疾病部分
    disease_q = _build_disease_query(disease_name)
    query = f'"{core_name}"[tiab] AND {disease_q}'

    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "rettype": "count",
        "retmode": "json",
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        count = int(resp.json()["esearchresult"]["count"])
        logger.debug(f"PubMed novelty: {core_name} × {disease_name} → {count} hits")
        return count
    except Exception as e:
        logger.warning(f"PubMed 查询失败 ({drug_name}): {e}")
        return -1


def novelty_label(hit_count: int) -> tuple[str, str]:
    """
    将 PubMed 命中数转换为新颖性标签和说明。
    Returns: (label, explanation)
    """
    if hit_count < 0:
        return "未知", "PubMed 查询失败"
    elif hit_count == 0:
        return "极高 ⭐⭐⭐⭐⭐", f"PubMed 零文献，该组合从未被正式研究"
    elif hit_count <= 3:
        return "高 ⭐⭐⭐⭐", f"PubMed 仅 {hit_count} 篇相关文献，研究空间大"
    elif hit_count <= 15:
        return "中 ⭐⭐⭐", f"PubMed 约 {hit_count} 篇，有基础但未深入"
    elif hit_count <= 50:
        return "低 ⭐⭐", f"PubMed 达 {hit_count} 篇，该方向已被较多研究"
    else:
        return "极低 ⭐", f"PubMed 超过 {hit_count} 篇，该方向已是领域热点"


# ─────────────────────────────────────────────────────────────
# 3. 客户报告生成
# ─────────────────────────────────────────────────────────────

_REPORT_SYSTEM = """\
你是一位专业的生物医药咨询顾问，擅长将复杂的药物重定位研究转化为
清晰、可执行的商业报告。你的报告面向没有深厚科学背景的制药高管或投资人。
要求：
- 中文输出
- 语言简洁、专业但不晦涩
- 每个候选药物的描述聚焦在"为什么值得关注"和"下一步怎么做"
- 避免堆砌术语，用类比帮助理解
- 不超过 800 字
"""

_REPORT_USER = """\
疾病：{disease_name}
AI 系统采用的核心策略：{assay_strategy}

以下是经过安全过滤、新颖性评估后的 Top 候选药物：

{candidates_block}

请生成一份客户报告，包含以下结构：

【执行摘要】（3 句以内）
简述：这是什么疾病、AI 用了什么策略找药、找到了什么。

【核心候选药物】
对每个候选药物写一个清晰段落，包含：
① 药物名称 + 目前批准用于什么疾病
② 为什么它可能对 {disease_name} 有效（用简单比喻）
③ 新颖性说明（此前有无人研究过这个组合）
④ 建议的下一步验证实验（1 句话）

【优先推荐】
从上述候选中选出最值得立即推进的 1 个，说明理由（2-3 句）。

【重要说明】
一句话说明这些结果的局限性和下一步验证的必要性。
"""


def _format_candidates_block(
    candidates: list[dict],
    disease_name: str,
    query_pubmed: bool = True,
) -> str:
    """将候选列表格式化为报告用文本块，可选查询 PubMed 新颖性。"""
    lines = []
    for i, h in enumerate(candidates[:3], 1):
        name = h.get("candidate_name") or h.get("name", f"候选 {i}")
        score = h.get("strength_score", 0)
        round_tag = h.get("round", "R1")
        content_snippet = h.get("content", "")[:400]

        # PubMed 新颖性
        if query_pubmed:
            hits = pubmed_hit_count(name, disease_name)
            time.sleep(0.5)  # 礼貌性延迟
            n_label, n_explain = novelty_label(hits)
        else:
            n_label, n_explain = "未查询", ""

        lines.append(
            f"{'─'*50}\n"
            f"#{i} {name}\n"
            f"   排名分数: {score:.4f} | 来源轮次: {round_tag}\n"
            f"   新颖性: {n_label} — {n_explain}\n"
            f"   内容摘要: {content_snippet}...\n"
        )
    return "\n".join(lines)


def generate_client_report(
    config,
    results: dict,
    output_path: Path,
    query_pubmed: bool = True,
) -> str:
    """
    主入口：生成完整客户报告。

    Args:
        config: RobinConfiguration
        results: multi_round_discovery() 的返回值
        output_path: 输出目录
        query_pubmed: 是否查询 PubMed 新颖性（需要网络）

    Returns:
        报告文本（同时保存到 output_path/client_report.md）
    """
    print("\n" + "="*60)
    print("📋 生成客户报告...")
    print("="*60)

    # 获取合并排名
    merged = results.get("merged_ranking", results.get("round1", []))

    # 安全过滤
    print("\n[报告] 安全过滤检查...")
    safe_candidates, excluded = safety_filter(merged, verbose=True)

    if not safe_candidates:
        print("  [警告] 所有候选均被安全过滤，回退到原始列表")
        safe_candidates = merged

    top3 = safe_candidates[:3]

    # 获取 assay 策略
    assay_strategy = results.get("assay_strategy", "未指定")
    if not assay_strategy and results.get("candidate_goal"):
        assay_strategy = results["candidate_goal"][:120]

    # 格式化候选块
    print(f"\n[报告] 评估 {len(top3)} 个候选药物的新颖性...")
    candidates_block = _format_candidates_block(
        top3, config.disease_name, query_pubmed=query_pubmed
    )

    # 生成报告
    print("\n[报告] 调用 LLM 生成客户报告...")
    user_msg = _REPORT_USER.format(
        disease_name=config.disease_name,
        assay_strategy=assay_strategy,
        candidates_block=candidates_block,
    )

    try:
        response = litellm.completion(
            model=config.llm_name,
            messages=[
                {"role": "system", "content": _REPORT_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            api_key=config.deepseek_api_key,
            temperature=0,
            max_tokens=2048,
        )
        report_text = response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        report_text = f"报告生成失败: {e}\n\n原始候选：\n{candidates_block}"

    # 拼接完整报告（含新颖性数据）
    full_report = f"""# Robin v5 药物重定位报告
**疾病**: {config.disease_name}
**生成时间**: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}

---

{report_text}

---

## 附录：候选药物详情

{candidates_block}
"""

    if excluded:
        full_report += "\n## 安全过滤排除的候选\n"
        for h in excluded:
            name = h.get("candidate_name") or h.get("name", "unknown")
            reason = h.get("excluded_reason", "")
            full_report += f"- **{name}**: {reason}\n"

    # 保存
    report_path = output_path / "client_report.md"
    report_path.write_text(full_report, encoding="utf-8")
    print(f"\n✅ 客户报告已保存: {report_path}")

    return full_report


# ─────────────────────────────────────────────────────────────
# 4. 文献检索驱动的实验验证方案生成
# ─────────────────────────────────────────────────────────────

_PROTOCOL_SEARCH_TEMPLATES = [
    '"{drug}" AND ("protocol" OR "method" OR "procedure") AND ("{disease}" OR "cell")',
    '"{drug}" AND ("in vitro" OR "cell culture") AND "concentration"',
    '"{drug}" AND ("IC50" OR "dose" OR "treatment") AND ("RPE" OR "{disease}")',
]

_PROTOCOL_SYSTEM = """\
你是一位严谨的实验生物学家，专门设计细胞药理学实验方案。
你的任务是基于提供的已发表文献，为指定药物生成结构化的体外实验验证方案。

严格要求：
1. 优先使用文献中明确报道的数值（浓度、时间、终点），并注明来源
2. 对于文献中未覆盖的参数，明确标注「⚠️ 推断值，建议预实验验证」
3. 不捏造文献引用——如果没有找到直接证据，诚实说明
4. 区分「高置信度（文献直接支持）」和「中置信度（类似研究推断）」和「低置信度（专家推断）」
"""

_PROTOCOL_USER = """\
目标疾病：{disease_name}
候选药物：{drug_name}
药物机制：{mechanism_snippet}
推荐检测策略：{assay_strategy}

以下是从 PubMed/PMC 检索到的相关文献摘要和方法学片段：
{literature_context}

请生成一份结构化的体外实验验证方案，格式如下：

## 验证实验方案：{drug_name}

### 科学依据（1-2句）
[说明为何这个药对{disease_name}有理论依据，引用文献]

### 推荐细胞模型
| 选项 | 理由 | 置信度 |
|------|------|--------|
| [细胞系1] | [理由] | [高/中/低] |

### 实验参数
| 参数 | 推荐值 | 置信度 | 文献依据 |
|------|--------|--------|---------|
| 处理浓度 | [值] | [高/中/低] | [文献#或「推断」] |
| 处理时间 | [值] | [高/中/低] | [文献#或「推断」] |
| 细胞密度 | [值] | [高/中/低] | [文献#或「推断」] |
| 应激条件 | [值] | [高/中/低] | [文献#或「推断」] |

### 核心检测终点
（按重要性排序，注明检测方法和文献支持情况）

### 对照组设置
| 对照类型 | 试剂/处理 | 浓度 | 置信度 |
|---------|---------|------|--------|

### 阳性判断标准
[定义何为「阳性结果」，如果文献有具体数值则引用]

### ⚠️ 需专家确认的参数
[列出所有置信度低或文献覆盖不足的参数]

### 建议后续实验
[如果体外结果阳性，建议的下一步实验]

### 参考文献
[仅列出实际用于生成上述方案的文献，格式：序号. 标题. 期刊. 年份]
"""


def _search_protocol_papers(
    drug_name: str,
    disease_name: str,
    n_results: int = 5,
) -> list[dict]:
    """
    在 PubMed 搜索与实验方案相关的文献，返回 PMID + 摘要。
    对所有疾病通用，通过动态替换 drug_name 和 disease_name 实现泛化。
    """
    core_drug = re.sub(r'\(.*?\)', '', drug_name).strip().split()[0]
    papers = []
    seen_pmids = set()

    for template in _PROTOCOL_SEARCH_TEMPLATES[:2]:
        query = template.format(drug=core_drug, disease=disease_name[:30])
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        try:
            resp = requests.get(url, params={
                "db": "pubmed", "term": query,
                "retmax": n_results, "retmode": "json",
                "sort": "relevance",
            }, timeout=10)
            resp.raise_for_status()
            pmids = resp.json()["esearchresult"].get("idlist", [])
        except Exception as e:
            logger.warning(f"PubMed 搜索失败 ({core_drug}): {e}")
            continue

        if not pmids:
            continue

        # 批量获取摘要
        try:
            fetch_resp = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(pmids),
                        "rettype": "abstract", "retmode": "text"},
                timeout=15,
            )
            fetch_resp.raise_for_status()
            abstracts_raw = fetch_resp.text
        except Exception as e:
            logger.warning(f"摘要获取失败: {e}")
            continue

        # 简单切割各篇摘要
        blocks = re.split(r'\n\d+\.\s+', abstracts_raw)
        for i, pmid in enumerate(pmids):
            if pmid in seen_pmids:
                continue
            seen_pmids.add(pmid)
            text = blocks[i + 1].strip() if i + 1 < len(blocks) else ""
            if len(text) > 100:
                papers.append({"pmid": pmid, "text": text[:1200]})
            if len(papers) >= n_results:
                break

        time.sleep(0.4)
        if len(papers) >= n_results:
            break

    return papers


def _fetch_pmc_methods(pmcid: str) -> str:
    """
    尝试从 PMC 获取方法学章节（纯文本）。
    使用 NCBI BioC REST API。失败时返回空字符串。
    """
    url = f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        methods_text = []
        for doc in data.get("documents", []):
            for passage in doc.get("passages", []):
                section = passage.get("infons", {}).get("section_type", "")
                if section.upper() in ("METHODS", "MATERIALS", "METHODS AND MATERIALS",
                                       "MATERIALS AND METHODS", "EXPERIMENTAL PROCEDURES"):
                    methods_text.append(passage.get("text", ""))
        return "\n".join(methods_text)[:2000]
    except Exception:
        return ""


def _build_literature_context(papers: list[dict]) -> tuple[str, list[str]]:
    """
    将文献列表格式化为 LLM 上下文，同时返回引用列表。
    """
    if not papers:
        return "未找到直接相关的实验方案文献。请谨慎对待以下方案中的推断性参数。", []

    context_parts = []
    references = []
    for i, p in enumerate(papers, 1):
        ref_id = f"[{i}]"
        context_parts.append(f"{ref_id} PMID:{p['pmid']}\n{p['text'][:800]}")
        references.append(f"{i}. PMID:{p['pmid']} (摘要)")
    return "\n\n".join(context_parts), references


def generate_validation_protocols(
    config,
    candidates: list[dict],
    assay_strategy: str,
    output_path: Path,
    n_candidates: int = 3,
) -> str:
    """
    为 Top N 候选药物生成文献驱动的实验验证方案。

    核心特性：
    - 每个步骤标注置信度（高/中/低）和文献来源
    - 低置信度参数明确标注「⚠️ 需预实验验证」
    - 对所有疾病通用（通过动态检索实现泛化）
    - 网络失败时优雅降级到 LLM 推断，并在输出中说明

    Args:
        config: RobinConfiguration
        candidates: 候选药物列表（来自 safety_filter 后的结果）
        assay_strategy: Stage 1 选定的实验策略（来自 results）
        output_path: 输出目录
        n_candidates: 生成方案的候选数量（默认 3）

    Returns:
        全部验证方案的 Markdown 文本
    """
    print("\n" + "="*60)
    print("🔬 生成实验验证方案（文献检索驱动）...")
    print("="*60)

    all_protocols = []
    protocols_dir = output_path / "validation_protocols"
    protocols_dir.mkdir(exist_ok=True)

    for h in candidates[:n_candidates]:
        drug_name = h.get("candidate_name") or h.get("name", "unknown")
        mechanism_snippet = h.get("content", "")[:300]
        round_tag = h.get("round", "R1")

        print(f"\n  [{round_tag}] {drug_name}")
        print(f"  → 检索相关实验文献...")

        # Step 1: PubMed 检索
        papers = _search_protocol_papers(drug_name, config.disease_name, n_results=5)
        print(f"  → 找到 {len(papers)} 篇相关文献")

        # Step 2: 尝试获取 PMC 方法学章节（取第一篇有 PMC 链接的）
        # 说明：部分 PMID 有对应 PMCID，此处简化处理
        lit_context, references = _build_literature_context(papers)

        # Step 3: LLM 生成方案
        print(f"  → 合成验证方案...")
        user_msg = _PROTOCOL_USER.format(
            disease_name=config.disease_name,
            drug_name=drug_name,
            mechanism_snippet=mechanism_snippet,
            assay_strategy=assay_strategy or "功能性细胞实验",
            literature_context=lit_context,
        )

        try:
            response = litellm.completion(
                model=config.llm_name,
                messages=[
                    {"role": "system", "content": _PROTOCOL_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                api_key=config.deepseek_api_key,
                temperature=0,
                max_tokens=3000,
            )
            protocol_text = response.choices[0].message.content.strip()
        except Exception as e:
            protocol_text = (
                f"## 验证实验方案：{drug_name}\n\n"
                f"⚠️ LLM 生成失败: {e}\n\n"
                f"文献参考：\n" + "\n".join(references)
            )

        # 在方案末尾补充数据来源说明
        if len(papers) == 0:
            protocol_text += (
                "\n\n> **数据来源说明**：未能检索到直接相关的实验方案文献，"
                "以上参数均为基于药物机制的专家推断，**必须经过预实验验证后再正式使用**。"
            )
        else:
            protocol_text += (
                f"\n\n> **数据来源说明**：方案基于 {len(papers)} 篇已发表文献综合生成。"
                "「高置信度」参数直接来自文献报道，「低置信度」参数为推断值，"
                "建议在正式实验前进行预实验确认。"
            )

        all_protocols.append(protocol_text)

        # 保存单独文件
        safe_name = re.sub(r'[^\w\-]', '_', drug_name)[:40]
        proto_file = protocols_dir / f"protocol_{safe_name}.md"
        proto_file.write_text(protocol_text, encoding="utf-8")
        print(f"  ✅ 已保存: validation_protocols/protocol_{safe_name}.md")

    combined = "\n\n---\n\n".join(all_protocols)

    # 保存合并文件
    combined_file = output_path / "validation_protocols_all.md"
    combined_file.write_text(
        f"# 实验验证方案汇总\n"
        f"**疾病**: {config.disease_name}\n"
        f"**生成说明**: 方案基于 PubMed 文献检索合成，置信度标注见各方案。\n\n"
        f"---\n\n{combined}",
        encoding="utf-8",
    )
    print(f"\n✅ 全部验证方案已保存: validation_protocols_all.md")

    return combined
