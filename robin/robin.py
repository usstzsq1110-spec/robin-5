"""
robin.py v5.1 — 集成 Robin 原版排名逻辑

关键改进（直接参考 Robin 源码）：
  1. choix.ilsr_pairwise() 排名（来自 robin/assays.py + candidates.py）
  2. uniformly_random_pairs() 比较对采样
  3. JSON 结构化排名输出
  4. <CANDIDATE START/END> 格式化候选生成
  5. Robin 原版 5 维度候选排名标准
  6. temperature=0 确保 LLM 一致性
"""

import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import litellm

from .config import RobinConfiguration
from .disease_registry import DiseaseRegistry
from .drug_registry import (
    get_known_drugs_for_disease,
    get_target_centric_queries,
    build_novelty_report,
)
from .literature import crow_literature_review, falcon_deep_review
from .open_targets import get_disease_knowledge_context, verify_citation_crossref
from .prompts import (
    ASSAY_RANKING_SYSTEM_PROMPT,
    ASSAY_RANKING_PROMPT_FORMAT,
    CANDIDATE_RANKING_SYSTEM_PROMPT,
    CANDIDATE_RANKING_PROMPT_FORMAT,
    DATA_INTERPRETATION_CONTENT_MESSAGE,
    DATA_INTERPRETATION_SYSTEM_MESSAGE,
    FOLLOWUP_CONTENT_MESSAGE,
    FOLLOWUP_SYSTEM_MESSAGE,
    parse_candidate_blocks,
    parse_assay_proposals_json,
)
from .ranking import run_pairwise_comparisons, uniformly_random_pairs


# ─────────────────────────────────────────────────────────
# LLM 调用（temperature=0 确保一致性）
# ─────────────────────────────────────────────────────────

def _llm_call(
    prompt: str,
    config: RobinConfiguration,
    system: str = "",
    temperature: float = 0,
) -> str:
    """
    统一 LLM 调用。temperature=0 确保输出一致性（Robin 原版策略）。
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        response = litellm.completion(
            model=config.llm_name,
            messages=messages,
            api_key=config.deepseek_api_key,
            temperature=temperature,
            max_tokens=config.llm_config.get("max_tokens", 4096),
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM 调用失败: {e}]"


# ─────────────────────────────────────────────────────────
# 疾病上下文初始化
# ─────────────────────────────────────────────────────────

def initialize_disease_context(config: RobinConfiguration) -> dict:
    """初始化疾病上下文（EFO、OT 知识图谱、动态黑名单、靶点查询）"""
    disease = config.disease_name
    print(f"\n{'─'*60}")
    print(f"[v5.1 初始化] 疾病：{disease}")

    disease_type = DiseaseRegistry.detect_type(disease)
    print(f"  [疾病类型] {disease_type}")

    efo_id = DiseaseRegistry.get_efo_id(disease)
    print(f"  [EFO ID] {efo_id or '未找到'}")

    known_drugs = []
    if config.enable_dynamic_blacklist and efo_id:
        known_drugs = get_known_drugs_for_disease(efo_id, min_phase=2)
        config.known_candidates = known_drugs

    ot_context = ""
    if config.enable_open_targets and efo_id:
        ot_context = get_disease_knowledge_context(efo_id)

    assay_context = ""
    if config.enable_disease_aware_assay:
        assay_context = DiseaseRegistry.get_assay_prompt_context(disease)

    target_queries = []
    if config.enable_target_centric_search and efo_id:
        target_queries = get_target_centric_queries(efo_id, disease)

    print(f"{'─'*60}")
    return {
        "disease_type": disease_type,
        "efo_id": efo_id,
        "known_drugs": known_drugs,
        "ot_context": ot_context,
        "assay_context": assay_context,
        "target_queries": target_queries,
    }


# ─────────────────────────────────────────────────────────
# 查询生成
# ─────────────────────────────────────────────────────────

def _generate_queries(
    topic: str, context: str,
    config: RobinConfiguration,
    cross_domain: bool = False,
    disease_context: str = "",
) -> list[str]:
    """
    生成文献检索查询。
    v5.2：使用 Robin 原版 ASSAY_LITERATURE_USER_MESSAGE 格式
    - 30+ 词的详细查询
    - <> 分隔符（Robin 原版）
    - 覆盖生物医学、临床、生化文献
    """
    if not cross_domain:
        # Robin 原版 ASSAY_LITERATURE_USER_MESSAGE 风格
        prompt = (
            f"Return a list of {config.num_queries} queries (separated by <>) that would be useful "
            f"in doing research to develop detailed, mechanistic cell culture assays that "
            f"would be used to evaluate drugs to treat {config.disease_name}. \n"
            f"Topic: {topic}\n"
            f"Context: {context}\n"
            f"{f'Disease context: {disease_context}' if disease_context else ''}\n"
            f"These queries will be given to a 20-person scientific team to research in depth, "
            f"so they should be able to capture broadly relevant information (30+ words) and "
            f"search relevant literature across biomedical, clinical, and biochemical literature. \n"
            f"In formatting, don't number the queries, just output a string with "
            f"{config.num_queries} queries separated by <>."
        )
    else:
        prompt = (
            f"You are a drug repurposing expert. Generate {config.num_queries} "
            f"cross-domain literature queries (30+ words each, separated by <>) based on:\n"
            f"Mechanism: {topic}\n\n"
            f"Rules:\n"
            f"1. Queries must go BEYOND the target disease domain\n"
            f"2. Focus on the drug's biological effects, not disease name\n"
            f"3. Search for approved drugs in OTHER indications\n\n"
            f"Output only {config.num_queries} queries separated by <>, no other text."
        )

    result = _llm_call(prompt, config, temperature=0)
    # Robin 原版使用 <> 分隔符解析
    queries = [q.strip() for q in result.split("<>") if q.strip() and len(q.strip()) > 10]
    if not queries:
        queries = [q.strip() for q in result.split("\n") if q.strip() and len(q.strip()) > 10]
    return queries[:config.num_queries]


# ─────────────────────────────────────────────────────────
# 实验方案假设生成（参考 Robin assays.py Step 3-4）
# ─────────────────────────────────────────────────────────

def _generate_assay_hypotheses(
    disease: str,
    literature_summary: str,
    config: RobinConfiguration,
    existing: list[dict] = None,
    ot_context: str = "",
    disease_context: str = "",
    cross_domain_summary: str = "",
) -> list[dict]:
    """
    生成所有实验方案假设。
    v5.2 修正：使用 Robin 原版的 JSON array 格式（ASSAY_PROPOSAL_SYSTEM_MESSAGE）
    不再用错误的 <|> 格式。
    """
    existing = existing or []

    # Step 1：使用 Robin 原版提示词生成查询（已在调用方完成）

    # Step 3：使用 Robin 原版 JSON array 格式生成简要假设列表
    diversity_note = ""
    if existing:
        covered = [h.get("strategy", h["name"]) for h in existing]
        diversity_note = (
            f"\nAlready proposed (must be different): {', '.join(covered[:4])}"
        )


    # [v5.3] Assay 多样性约束：强制跨类别，防止所有assay同质化
    assay_diversity_constraint = (
        "\n\n**CRITICAL DIVERSITY REQUIREMENT**:\n"
        f"Generate {config.num_assays} assays covering at least 3 DIFFERENT "
        "biological mechanism categories. "
        "Inflammatory pathways (NLRP3, TNF-alpha, NF-kB) may appear in AT MOST 1 assay.\n"
        "Required categories:\n"
        "  A) Cellular clearance / autophagy / lysosomal / phagocytosis\n"
        "  B) Oxidative stress / mitochondrial / metabolic dysfunction\n"
        "  C) Structural / cytoskeletal / receptor / intercellular signaling\n"
        "Prioritize assays measuring DIRECT CELLULAR FUNCTION over inflammatory markers.\n"
    )
    # Robin 原版 ASSAY_PROPOSAL_SYSTEM_MESSAGE（JSON array 格式）
    proposal_system = config.prompts.assay_proposal_system_message.format(
        num_assays=config.num_assays
    )

    # Robin 原版 ASSAY_PROPOSAL_USER_MESSAGE
    proposal_user = config.prompts.assay_proposal_user_message.format(
        num_assays=config.num_assays,
        disease_name=disease,
        assay_lit_review_output=(
            literature_summary[:2500]
            + (f"\nCross-domain insights: {cross_domain_summary[:500]}" if cross_domain_summary else "")
            + (f"\n{ot_context[:300]}" if ot_context else "")
            + diversity_note
            + assay_diversity_constraint
        ),
    )

    ideas_raw = _llm_call(proposal_user, config, system=proposal_system, temperature=0)

    # 使用 Robin 原版 json.loads() 解析 JSON array（修正之前的 <|> 错误）
    assay_ideas = parse_assay_proposals_json(ideas_raw)

    if not assay_ideas:
        # fallback：尝试按行解析
        print("  [警告] JSON 解析失败，尝试按行解析...")
        assay_ideas = []
        for line in ideas_raw.split("\n"):
            line = line.strip()
            if line and len(line) > 20 and not line.startswith("[") and not line.startswith("{"):
                assay_ideas.append({
                    "strategy_name": line[:100],
                    "reasoning": ""
                })

    # Step 4: Generate detailed reports (Robin ASSAY_HYPOTHESIS_SYSTEM_PROMPT + FORMAT)
    # v5.2: Use Robin's actual prompts + JSON field names (strategy_name, not strategy)
    hypotheses = []
    assay_system_prompt = config.prompts.assay_hypothesis_system_prompt.format(
        disease_name=disease
    )
    assay_format = config.prompts.assay_hypothesis_format.format(disease_name=disease)

    for i, idea in enumerate(assay_ideas[:config.num_assays]):
        print(f"  Generating hypothesis {i+1}/{min(len(assay_ideas), config.num_assays)}...")
        # JSON array format uses strategy_name (Robin original), fallback to strategy
        strategy = idea.get("strategy_name", idea.get("strategy", f"Assay {i+1}"))
        reasoning = idea.get("reasoning", "")

        user_prompt = (
            f"Strategy: {strategy}\n"
            f"Reasoning: {reasoning}\n\n"
            f"{assay_format}\n\n"
            f"Additional context:\n{literature_summary[:1000]}"
        )

        content_text = _llm_call(user_prompt, config, system=assay_system_prompt, temperature=0)

        if config.enable_critique_refine:
            content_text = _critique_and_refine(content_text, "assay", config)

        name = f"assay_hypothesis_{i+1}"
        hypotheses.append({
            "name": name,
            "content": content_text,
            "strategy": strategy,
            "index": i,
        })
    return hypotheses


# ─────────────────────────────────────────────────────────
# 治疗候选生成（参考 Robin candidates.py）
# ─────────────────────────────────────────────────────────

def _is_drug_name(name: str) -> bool:
    """
    判断提取的字符串是否像药名而非描述句。
    拒绝包含 'for AMD', 'based on', 'ability to' 等描述性词汇的字符串。
    """
    if not name or len(name) < 3:
        return False
    low = name.lower()
    bad = [
        r"\bfor\s+\w+", r"\bbased on\b", r"\bability to\b",
        r"\btreatment of\b", r"\bthat\b", r"\bwhich\b",
        r"\bby activat", r"\bin\s+\w+ cells\b", r"\bto treat\b",
        r"\bpotential\b", r"\bcandidate\b",
    ]
    return not any(re.search(p, low) for p in bad)


# 常见靶点/通路关键词,这些不应作为候选名出现 (v5.3 新增)
_TARGET_KEYWORDS = {
    "TRPML1", "TRPML2", "TRPML3", "TFEB", "TFE3", "MTOR", "AMPK",
    "NLRP3", "ROCK", "ROCK1", "ROCK2", "GSK3", "GSK-3β", "GSK-3B", "ULK1",
    "BECLIN1", "BECN1", "PPARA", "PPARΑ", "PPARG", "PPARΓ", "NRF2", "KEAP1",
    "C3", "C5", "CFH", "CFB", "CFD", "MAC",
    "P53", "TP53", "MYC", "EGFR", "VEGF", "VEGFR", "TLR4", "HIF1A", "HIF-1Α",
}


def _extract_name_from_content(content: str) -> str:
    """
    [BUG-1 修复 + v5.3 增强] 从生成内容中提取药物名称。
    用于 fallback 模式下 candidate_name 字段缺失的情况。
    按优先级尝试多个正则模式,并验证提取结果是否真的像药名。

    v5.3 改进:
      - 识别"药名(靶点)"格式时优先取药名
      - 如果首词是靶点名,尝试从内容里搜索真实化合物名
      - 剥离尾部"available from Sigma..."包裹
      - 长度超过 60 字符时只取括号前部分
    """
    patterns = [
        # **Candidate: DrugName** 或 **Drug: DrugName**
        r'\*\*(?:Candidate|Drug|Compound):\s*([^*\n]{3,80})\*\*',
        # Overview of Therapeutic Candidate: DrugName
        r'(?:Overview of\s+)?Therapeutic Candidate[:\s]+([^\n]{3,80})',
        # Candidate: DrugName(行首)
        r'^(?:Candidate|Drug|Compound):\s*([A-Z][^\n]{2,60})$',
        # DrugName is a / DrugName — 等常见格式
        r'^([A-Z][A-Za-z0-9\-\s]{2,40}(?:\s*\([^)]{2,40}\))?)\s*(?:is\s+a|—|-)',
    ]
    for pattern in patterns:
        m = re.search(pattern, content, re.IGNORECASE | re.MULTILINE)
        if not m:
            continue

        name = m.group(1).strip().rstrip('.,;:')

        # 清理目录号 / 厂商名
        name = re.sub(
            r'\s*[\(\[,]\s*(?:commercially\s+available|Sigma[-\s]?Aldrich|'
            r'Tocris|MedChemExpress|Cayman|Selleck|MedChem|'
            r'(?:Catalog|cat)\.?\s*No\.?|CAS\s*no\.?).*',
            '', name, flags=re.IGNORECASE
        ).strip()

        # v5.3 新增: 剥离尾部"available from ..."包裹
        name = re.sub(
            r'\s*,?\s*available\s+from\s+.+?(?:\.|$)',
            '', name, flags=re.IGNORECASE
        ).strip().rstrip('.,;:')

        # v5.3 新增: 如果名字主体是靶点名,尝试从内容里找真实化合物
        first_word = re.split(r'[\s\(]', name, 1)[0].upper().strip('()')
        if first_word in _TARGET_KEYWORDS:
            # 搜索"靶点 agonist/inhibitor/etc XXX" 或 "靶点 (XXX)" 格式
            drug_after_target = re.search(
                rf'\b{re.escape(first_word)}\b\s*'
                r'(?:agonist|inhibitor|activator|antagonist|modulator)?\s*'
                r'[\(\s]([A-Z][A-Za-z0-9\-]{2,30})',
                content
            )
            if drug_after_target:
                real_drug = drug_after_target.group(1).rstrip(')')
                if (_is_drug_name(real_drug)
                        and real_drug.upper() not in _TARGET_KEYWORDS):
                    return real_drug
            # 找不到就跳过这个 pattern,继续下一个
            continue

        # v5.3 新增: 如果名字过长,只取括号前部分
        if len(name) > 60:
            name = re.split(r'\s+\(', name, 1)[0].strip()

        if _is_drug_name(name):
            return name
    return ""


def _generate_candidate_hypotheses(
    disease: str,
    goal: str,
    literature_summary: str,
    config: RobinConfiguration,
    existing: list[dict] = None,
    ot_context: str = "",
    cross_domain_summary: str = "",
    cross_round_mechanisms: list[str] = None,
    known_drugs: list[str] = None,
    ctx: dict = None,
) -> list[dict]:
    """
    生成治疗候选假设。
    参考 Robin candidates.py Step 3：使用 <CANDIDATE START/END> 格式。

    v5.2 修复：
      [BUG-1] fallback 模式现在调用 _extract_name_from_content 提取 candidate_name
      [BUG-2a] within_round_note 使用真实药物名，而非占位符
    """
    existing = existing or []
    cross_round_mechanisms = cross_round_mechanisms or []
    known_drugs = known_drugs or []
    ctx = ctx or {}

    # 构建黑名单约束
    blacklist_note = ""
    if known_drugs and config.enable_novelty_filter:
        blacklist_str = ", ".join(known_drugs[:15])
        blacklist_note = (
            f"\n\n**IMPORTANT - Already known or tested candidates (DO NOT propose these):**\n"
            f"{blacklist_str}\n"
            f"Propose candidates from OTHER disease areas that have NEVER been formally "
            f"tested for {disease}.\n"
        )

    # 跨轮次多样性约束
    cross_round_note = ""
    if cross_round_mechanisms and config.enable_cross_round_diversity:
        mechanisms_str = "; ".join(cross_round_mechanisms[:5])
        cross_round_note = (
            f"\n\n**Cross-round diversity constraint:**\n"
            f"The following mechanisms were already explored in Round 1: {mechanisms_str}\n"
            f"Round 2 candidates MUST target different biological pathways.\n"
        )

    # [BUG-2a 修复 + v5.3] 同轮次多样性: 使用真实药物名而非占位符
    # 注意: covered 在外层定义,供 within_round_note 和 fallback 路径共用
    covered = []
    if existing:
        covered = [h.get("candidate_name") or h["name"] for h in existing]
        covered = [c for c in covered if c]

    within_round_note = ""
    if covered and config.enable_diversity_constraint:
        covered_str = ", ".join(covered)
        within_round_note = (
            f"\nDrugs already proposed in this round (DO NOT repeat): {covered_str}. "
            f"Propose candidates with entirely different mechanisms.\n"
        )

    system_msg = config.prompts.candidate_generation_system_message.format(
        disease_name=disease,
        num_candidates=config.num_candidates,
    ) + blacklist_note + cross_round_note

    ot_section = f"\nRelevant genetic targets from Open Targets:\n{ot_context[:400]}\n" if ot_context else ""

    user_msg = (
        f"Generate exactly **{config.num_candidates}** distinct and scientifically rigorous "
        f"proposals for therapeutic candidates to treat {disease}.\n"
        f"Research goal: {goal}\n"
        f"{ot_section}"
        f"{within_round_note}"
        f"Here is some relevant background information:\n{literature_summary[:2000]}\n"
        f"{f'Cross-domain insights: {cross_domain_summary[:800]}' if cross_domain_summary else ''}\n"
    )

    # Step 3：批量生成候选
    llm_raw = _llm_call(user_msg, config, system=system_msg, temperature=0)

    # 解析 <CANDIDATE START/END> 格式（Robin 原版）
    parsed_candidates = parse_candidate_blocks(llm_raw)

    # Step 4：为每个候选生成详细报告（参考 CANDIDATE_REPORT_FORMAT）
    hypotheses = []
    report_format = config.prompts.candidate_report_format.format(disease_name=disease)

    # [BUG-1 修复 + v5.3] fallback 模式: 解析失败时维护增量黑名单 + 在线去重
    if not parsed_candidates:
        print("  [警告] 批量解析失败，切换到逐个生成模式...")
        # 增量黑名单:已生成候选名,每次循环动态扩展
        incremental_covered = list(covered)

        for i in range(config.num_candidates):
            # 每轮迭代构造动态约束(已生成的候选 + 跨轮黑名单 + R1 机制)
            dynamic_within = ""
            if incremental_covered:
                dynamic_within = (
                    f"\nDrugs already proposed in this round (DO NOT repeat): "
                    f"{', '.join(incremental_covered)}. "
                    f"Propose a candidate with an entirely different mechanism.\n"
                )

            # 完整 system_msg(与批量路径一致),并强调输出格式
            fallback_system = (
                system_msg
                + dynamic_within
                + "\nIMPORTANT: Propose ONE specific drug candidate. "
                  "The drug name (a specific molecule, NOT a target/pathway name) "
                  "MUST appear as the first line in the format `CANDIDATE: <drug name>`."
            )

            content = _llm_call(
                f"Generate candidate #{i+1} of {config.num_candidates} for {disease}.\n"
                f"Goal: {goal}\n"
                f"Literature: {literature_summary[:1000]}\n"
                f"{report_format}",
                config,
                system=fallback_system,
                temperature=0.3,  # 提高 temperature 避免每次收敛到同一答案
            )

            if config.enable_critique_refine:
                content = _critique_and_refine(content, "candidate", config)

            extracted_name = _extract_name_from_content(content)

            # 在线去重: 如果新提取的名字与已有名字重复,加强约束重生成一次
            if (extracted_name
                    and extracted_name.lower()
                    in {n.lower() for n in incremental_covered}):
                print(f"    [去重] 检测到重复 {extracted_name},重新生成...")
                content = _llm_call(
                    f"Generate a candidate #{i+1} for {disease} that is NOT one of: "
                    f"{', '.join(incremental_covered)}.\n"
                    f"Goal: {goal}\nLiterature: {literature_summary[:1000]}\n"
                    f"{report_format}",
                    config,
                    system=fallback_system,
                    temperature=0.5,
                )
                if config.enable_critique_refine:
                    content = _critique_and_refine(content, "candidate", config)
                extracted_name = _extract_name_from_content(content)

            if extracted_name:
                incremental_covered.append(extracted_name)

            hypotheses.append({
                "name": f"therapeutic_candidate_{i+1}",
                "content": content,
                "candidate_name": extracted_name or f"Candidate_{i+1}",
                "index": i,
            })
        return hypotheses

    for i, parsed in enumerate(parsed_candidates[:config.num_candidates]):
        print(f"  生成候选 {i+1}/{min(len(parsed_candidates), config.num_candidates)} 详细报告...")

        candidate_name = parsed.get("CANDIDATE", f"Candidate {i+1}")
        hypothesis_text = parsed.get("HYPOTHESIS", "")
        reasoning_text = parsed.get("REASONING", "")

        # 生成完整详细报告（Falcon 格式）
        detail_prompt = (
            f"Evaluate this therapeutic candidate for {disease}:\n\n"
            f"Candidate: {candidate_name}\n"
            f"Hypothesis: {hypothesis_text}\n"
            f"Initial Reasoning: {reasoning_text}\n\n"
            f"{report_format}\n\n"
            f"Relevant literature:\n{literature_summary[:800]}"
        )

        full_report = _llm_call(detail_prompt, config, temperature=0)

        # 合并结构化内容
        content = (
            f"**Candidate: {candidate_name}**\n\n"
            f"**Hypothesis:** {hypothesis_text}\n\n"
            f"**Initial Reasoning:** {reasoning_text}\n\n"
            f"**Detailed Evaluation:**\n{full_report}"
        )

        # Critique-Refine
        if config.enable_critique_refine:
            content = _critique_and_refine(content, "candidate", config)

        # 引用验证
        if config.enable_citation_verify:
            titles = re.findall(r'"([^"]{20,120})"', content)[:2]
            if titles:
                verify_lines = ["\n\n---\n📋 Citation Verification:"]
                for title in titles:
                    result = verify_citation_crossref(title)
                    status = "✅ Verified" if result.get("verified") else "⚠️ Unverified"
                    doi = f" | DOI: {result.get('doi', '')}" if result.get("doi") else ""
                    verify_lines.append(f"  {status}: {title[:60]}...{doi}")
                    time.sleep(0.3)
                content += "\n".join(verify_lines)

        hypotheses.append({
            "name": f"therapeutic_candidate_{i+1}",
            "content": content,
            "candidate_name": candidate_name,
            "index": i,
        })

    return hypotheses


def _critique_and_refine(hypothesis: str, hypothesis_type: str, config: RobinConfiguration) -> str:
    """Critique-Refine 循环（v4 改进保留）"""
    if not config.enable_critique_refine:
        return hypothesis

    print("    [Critique-Refine] 执行...")
    focus = ("1.Mechanism logic 2.Evidence gaps 3.Clinical translation barriers"
             if hypothesis_type == "candidate"
             else "1.Model validity 2.Endpoint reliability 3.Reproducibility risks")

    critique = _llm_call(
        f"Identify 3 key weaknesses ({focus}):\n\n{hypothesis[:1000]}\n\nOutput only 3 weaknesses:",
        config, temperature=0
    )
    if "[LLM 调用失败" in critique:
        return hypothesis

    refined = _llm_call(
        f"Improve this hypothesis based on the critique. Keep strengths, fix weaknesses. "
        f"Output the complete improved version:\n\nOriginal:\n{hypothesis[:1200]}\n\nCritique:\n{critique}",
        config, temperature=0
    )
    if "[LLM 调用失败" in refined or len(refined) < 200:
        return hypothesis

    print("    [Critique-Refine] 完成")
    return refined


def _extract_core_mechanism(candidate_content: str, config: RobinConfiguration) -> str:
    result = _llm_call(
        f"Extract the core biological mechanism keywords from this report "
        f"(English, 5-15 words, no disease name):\n{candidate_content[:800]}\n\nOutput only keywords:",
        config, temperature=0
    ).strip()
    lines = [l.strip() for l in result.split("\n") if l.strip()]
    return lines[0] if lines else "cellular dysfunction oxidative stress"


def _save_ranking_csv(comparisons: list[dict], filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["hypothesis_a", "hypothesis_b", "winner", "analysis", "reasoning"]
        )
        writer.writeheader()
        for c in comparisons:
            writer.writerow({
                "hypothesis_a": c.get("hypothesis_a", ""),
                "hypothesis_b": c.get("hypothesis_b", ""),
                "winner": c.get("winner", ""),
                "analysis": c.get("analysis", "")[:200],
                "reasoning": c.get("reasoning", "")[:200],
            })


def _save_ranked_candidates_csv(ranked: list[dict], filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "name", "candidate_name", "strength_score", "wins"])
        for rank, h in enumerate(ranked, 1):
            writer.writerow([
                rank, h["name"],
                h.get("candidate_name", h["name"]),
                f"{h['strength_score']:.4f}",
                h.get("wins", 0),
            ])


def _generate_cross_domain_queries(
    disease: str, assay_content: str,
    config: RobinConfiguration,
    target_queries: list[str] = None,
) -> list[str]:
    """
    生成跨领域候选查询。
    v5.2 修正：使用 Robin 原版 CANDIDATE_QUERY_GENERATION_CONTENT_MESSAGE 的 double_queries 策略：
      前 num_queries 个：治疗景观（drugs, mechanisms that help the goal）
      后 num_queries 个：疾病生物学机制
    """
    candidate_generation_goal = assay_content[:300]
    double_queries = config.double_queries  # 2 × num_queries

    # Robin 原版 CANDIDATE_QUERY_GENERATION_SYSTEM_MESSAGE
    system_msg = config.prompts.candidate_query_generation_system_message.format(
        disease_name=disease
    )

    # Robin 原版 CANDIDATE_QUERY_GENERATION_CONTENT_MESSAGE（double_queries 策略）
    content_msg = config.prompts.candidate_query_generation_content_message.format(
        num_queries=config.num_cross_domain_queries,
        double_queries=config.num_cross_domain_queries * 2,
        candidate_generation_goal=candidate_generation_goal,
        disease_name=disease,
    )

    result = _llm_call(content_msg, config, system=system_msg, temperature=0)
    # Robin 原版 <> 分隔符解析
    queries = [q.strip() for q in result.split("<>") if q.strip() and len(q.strip()) > 10]

    if target_queries:
        queries = queries + target_queries[:2]

    return queries[:config.num_cross_domain_queries * 2]


# ─────────────────────────────────────────────────────────
# Stage 1: experimental_assay()
# ─────────────────────────────────────────────────────────

def experimental_assay(config: RobinConfiguration, ctx: dict = None) -> tuple[str, Path]:
    """
    Stage 1：实验方案生成。
    完全参考 Robin assays.py 的流程，使用 choix 排名。
    """
    config.validate()
    if ctx is None:
        ctx = initialize_disease_context(config)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_path = config.get_output_path(timestamp)
    output_path.mkdir(parents=True, exist_ok=True)
    papers_dir = output_path / "papers"
    papers_dir.mkdir(exist_ok=True)

    disease = config.disease_name
    disease_type = ctx.get("disease_type", "default")

    print(f"\n{'='*60}")
    print(f"Robin v5.1 — Stage 1: 实验方案生成")
    print(f"目标疾病: {disease} [{disease_type}]")
    print(f"排名算法: choix.ilsr_pairwise (Robin 原版)")
    print(f"{'='*60}\n")

    if ctx.get("ot_context"):
        (output_path / "open_targets_context.txt").write_text(ctx["ot_context"], encoding="utf-8")

    # Step 1: 查询生成（Robin 格式，<> 分隔）
    print("[Step 1] 生成文献检索查询...")
    queries = _generate_queries(
        f"{disease} experimental models and therapeutic targets",
        f"Identify in vitro assays for {disease}",
        config, cross_domain=False,
        disease_context=ctx.get("assay_context", ""),
    )

    cross_queries = []
    if config.enable_cross_domain:
        print("[Step 1+] 生成跨领域查询...")
        cross_queries = _generate_queries(
            f"key biological mechanisms in {disease}",
            f"Disease type: {disease_type}",
            config, cross_domain=True,
        )
        if ctx.get("target_queries"):
            cross_queries = (cross_queries + ctx["target_queries"])[:config.num_queries]
        print(f"  标准: {len(queries)} | 跨领域: {len(cross_queries)}")

    # Step 2: 文献检索
    print("\n[Step 2] 文献检索（Crow）...")
    lit_dir = output_path / "experimental_assay_literature_reviews"
    lit_dir.mkdir(exist_ok=True)
    all_literature = ""

    for i, query in enumerate(queries, 1):
        review = crow_literature_review(
            query, config,
            output_file=lit_dir / f"literature_review_{i}.txt",
            papers_dir=papers_dir,
            enable_citation_traversal=(i == 1 and config.enable_citation_traversal),
        )
        all_literature += f"\n\n--- Review {i} ---\n{review[:500]}"

    cross_lit_summary = ""
    if cross_queries:
        print("\n[Step 2+] 跨领域文献检索...")
        cross_dir = output_path / "experimental_assay_cross_domain_reviews"
        cross_dir.mkdir(exist_ok=True)
        for i, query in enumerate(cross_queries, 1):
            review = crow_literature_review(
                query, config,
                output_file=cross_dir / f"cross_domain_review_{i}.txt",
                papers_dir=papers_dir,
                cross_domain=True,
            )
            cross_lit_summary += f"\n\n--- Cross-domain {i} ---\n{review[:400]}"

    # Step 3-4: 生成假设（Robin 格式 + Critique-Refine）
    print(f"\n[Step 3-4] 生成并评估 {config.num_assays} 个实验方案假设...")
    hyp_dir = output_path / "experimental_assay_detailed_hypotheses"
    hyp_dir.mkdir(exist_ok=True)

    hypotheses = _generate_assay_hypotheses(
        disease=disease,
        literature_summary=all_literature,
        config=config,
        ot_context=ctx.get("ot_context", ""),
        disease_context=ctx.get("assay_context", ""),
        cross_domain_summary=cross_lit_summary,
    )

    for h in hypotheses:
        (hyp_dir / f"{h['name']}.txt").write_text(h["content"], encoding="utf-8")
        print(f"  已保存: {h['name']}.txt")

    # Step 5: 排名（Robin 原版 choix.ilsr_pairwise）
    print(f"\n[Step 5] 排名（choix.ilsr_pairwise）...")
    assay_system = ASSAY_RANKING_SYSTEM_PROMPT.format(disease_name=disease)
    assay_format = ASSAY_RANKING_PROMPT_FORMAT

    ranked, comparisons = run_pairwise_comparisons(
        hypotheses=hypotheses,
        disease_name=disease,
        config=config,
        ranking_system_prompt=assay_system,
        ranking_prompt_format=assay_format,
        hypothesis_type="assay",
    )

    _save_ranking_csv(comparisons, output_path / "experimental_assay_ranking_results.csv")

    summary = "\n".join([
        f"Experimental Assay Summary (Robin v5.1 — {disease_type})",
        f"Disease: {disease}",
        f"Ranking: choix.ilsr_pairwise (Robin original)",
        "=" * 60, "",
    ] + [
        f"#{r} {h['name']} | strength={h['strength_score']:.4f}\n{h['content'][:300]}...\n"
        for r, h in enumerate(ranked, 1)
    ])
    (output_path / "experimental_assay_summary.txt").write_text(summary, encoding="utf-8")

    # Synthesize goal（参考 Robin assays.py synthesize_candidate_goal）
    top_assay = ranked[0]["content"]
    top_strategy = ranked[0].get("strategy", top_assay[:100])

    goal_prompt = (
        f"Here is a proposed experimental assay identified for treating '{disease}':\n\n"
        f"Assay Strategy: \"{top_strategy}\"\n"
        f"Synthesize a concise and specific research goal for the next stage, "
        f"focused on **identifying novel therapeutic compounds** to test using this assay.\n\n"
        f"Provide ONLY the synthesized goal string as the response."
    )
    candidate_generation_goal = _llm_call(goal_prompt, config, temperature=0)

    print(f"\n✅ Stage 1 完成！最优: {ranked[0]['name']} ({ranked[0]['strength_score']:.4f})")
    print(f"候选生成目标: {candidate_generation_goal[:80]}...")

    # 保存目标
    (output_path / "candidate_generation_goal.txt").write_text(
        candidate_generation_goal, encoding="utf-8"
    )

    return candidate_generation_goal, output_path


# ─────────────────────────────────────────────────────────
# Stage 2: therapeutic_candidates()
# ─────────────────────────────────────────────────────────

def therapeutic_candidates(
    config: RobinConfiguration,
    candidate_generation_goal: str,
    output_path: Optional[Path] = None,
    round_num: int = 1,
    cross_domain_mechanism: str = "",
    ctx: dict = None,
    r1_mechanisms: list[str] = None,
    experimental_insights: dict = None,
) -> list[dict]:
    """
    Stage 2：治疗候选生成。
    参考 Robin candidates.py，支持 experimental_insights（Stage 3 反馈）。
    """
    config.validate()
    ctx = ctx or {}
    r1_mechanisms = r1_mechanisms or []
    known_drugs = ctx.get("known_drugs", config.known_candidates)

    if output_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        output_path = config.get_output_path(timestamp)
        output_path.mkdir(parents=True, exist_ok=True)

    papers_dir = output_path / "papers"
    papers_dir.mkdir(exist_ok=True)

    ot_context = ctx.get("ot_context", "")
    if not ot_context:
        ot_file = output_path / "open_targets_context.txt"
        if ot_file.exists():
            ot_context = ot_file.read_text(encoding="utf-8")

    disease = config.disease_name
    suffix = f"_round{round_num}" if round_num > 1 else ""
    round_label = f"Round {round_num} " if round_num > 1 else ""

    print(f"\n{'='*60}")
    print(f"Robin v5.1 — {round_label}Stage 2: 治疗候选生成")
    print(f"目标疾病: {disease}")
    print(f"排名算法: choix.ilsr_pairwise (Robin 原版)")
    print(f"{'='*60}\n")

    # 处理 experimental_insights（Robin 原版功能）
    if experimental_insights:
        print(f"  [实验洞察] 已注入 {len(experimental_insights)} 项实验结果")
        tested_drugs = experimental_insights.get("analysis_summary", "")
        if "already been tested" not in tested_drugs:
            experimental_insights["analysis_summary"] = (
                tested_drugs + " These drugs have already been tested. "
                "DO NOT SUGGEST THESE DRUGS AGAIN."
            )

    # Step 1: 查询生成
    print("[Step 1] 生成查询...")
    queries = _generate_queries(
        f"{disease} drug candidates",
        f"Goal: {candidate_generation_goal[:300]}",
        config, cross_domain=False,
    )

    cross_queries = []
    if config.enable_cross_domain:
        if cross_domain_mechanism:
            cross_queries = _generate_queries(
                cross_domain_mechanism,
                f"Find drugs from OTHER disease areas, NOT {disease}",
                config, cross_domain=True,
            )
        else:
            cross_queries = _generate_cross_domain_queries(
                disease, candidate_generation_goal, config,
                target_queries=ctx.get("target_queries", []),
            )

    # Step 2: Falcon 深度文献分析
    print("\n[Step 2] Falcon 深度分析...")
    lit_dir = output_path / f"therapeutic_candidate_literature_reviews{suffix}"
    lit_dir.mkdir(exist_ok=True)
    all_literature = ""

    for i, query in enumerate(queries, 1):
        review = falcon_deep_review(
            query, config,
            output_file=lit_dir / f"candidate_review_{i}.txt",
            papers_dir=papers_dir,
            enable_citation_traversal=(i == 1 and config.enable_citation_traversal),
        )
        all_literature += f"\n\n--- Analysis {i} ---\n{review[:500]}"

    cross_lit_summary = ""
    if cross_queries:
        print("\n[Step 2+] 跨领域深度分析...")
        cross_dir = output_path / f"therapeutic_cross_domain_reviews{suffix}"
        cross_dir.mkdir(exist_ok=True)
        for i, query in enumerate(cross_queries, 1):
            review = falcon_deep_review(
                query, config,
                output_file=cross_dir / f"cross_domain_analysis_{i}.txt",
                papers_dir=papers_dir,
                cross_domain=True,
            )
            cross_lit_summary += f"\n\n--- Cross-domain {i} ---\n{review[:500]}"

    # Step 3-4: 生成候选（Robin <CANDIDATE START/END> 格式）
    print(f"\n[Step 3-4] 生成 {config.num_candidates} 个候选（<CANDIDATE START/END> 格式）...")
    hyp_dir = output_path / f"therapeutic_candidate_detailed_hypotheses{suffix}"
    hyp_dir.mkdir(exist_ok=True)

    hypotheses = _generate_candidate_hypotheses(
        disease=disease,
        goal=candidate_generation_goal,
        literature_summary=all_literature,
        config=config,
        ot_context=ot_context,
        cross_domain_summary=cross_lit_summary,
        cross_round_mechanisms=r1_mechanisms,
        known_drugs=known_drugs,
        ctx=ctx,
    )

    # ClinicalTrials 新颖性核查
    if config.enable_ct_novelty_check:
        print("\n[Step 4+] ClinicalTrials 新颖性核查...")
        novelty_reports = []
        for h in hypotheses:
            drug_name = h.get("candidate_name", "")
            if drug_name and len(drug_name) > 3:
                report = build_novelty_report(drug_name, disease, known_drugs)
                novelty_reports.append(report)
                print(f"    {drug_name[:60]}: {report['novelty_level']}")

        if novelty_reports:
            (output_path / f"novelty_verification{suffix}.json").write_text(
                json.dumps(novelty_reports, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

    for h in hypotheses:
        (hyp_dir / f"{h['name']}{suffix}.txt").write_text(h["content"], encoding="utf-8")

    # Step 5: 排名（Robin 原版 choix.ilsr_pairwise）
    print(f"\n[Step 5] 排名（choix.ilsr_pairwise）...")
    candidate_system = CANDIDATE_RANKING_SYSTEM_PROMPT.format(disease_name=disease)
    candidate_format = CANDIDATE_RANKING_PROMPT_FORMAT

    ranked, comparisons = run_pairwise_comparisons(
        hypotheses=hypotheses,
        disease_name=disease,
        config=config,
        ranking_system_prompt=candidate_system,
        ranking_prompt_format=candidate_format,
        hypothesis_type="candidate",
    )

    _save_ranking_csv(comparisons, output_path / f"therapeutic_candidate_ranking{suffix}.csv")
    _save_ranked_candidates_csv(ranked, output_path / f"ranked_therapeutic_candidates{suffix}.csv")

    summary = "\n".join([
        f"Therapeutic Candidates Summary (Robin v5.1 — {round_label})",
        f"Disease: {disease}",
        f"Ranking: choix.ilsr_pairwise",
        "=" * 60, "",
    ] + [
        f"#{r} {h['name']} | strength={h['strength_score']:.4f} | "
        f"candidate={h.get('candidate_name', 'unknown')}\n{h['content'][:300]}...\n"
        for r, h in enumerate(ranked, 1)
    ])
    (output_path / f"therapeutic_candidates_summary{suffix}.txt").write_text(
        summary, encoding="utf-8"
    )

    print(f"\n✅ {round_label}Stage 2 完成！Top 3:")
    for h in ranked[:3]:
        print(f"   - {h.get('candidate_name', h['name'])} ({h['strength_score']:.4f})")
    return ranked


# ─────────────────────────────────────────────────────────
# Stage 3: data_analysis()
# ─────────────────────────────────────────────────────────

def data_analysis(
    config: RobinConfiguration,
    experimental_data: dict,
    output_path: Optional[Path] = None,
) -> dict:
    """
    Stage 3：实验数据分析。
    参考 Robin analyses.py 的四段式输出（<> 分隔）。
    """
    config.validate()
    if output_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        output_path = config.get_output_path(timestamp)

    analysis_dir = output_path / "data_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    goal = experimental_data.get("goal", f"Find treatments for {config.disease_name}")
    data_html = json.dumps(experimental_data.get("results", experimental_data),
                           ensure_ascii=False, indent=2)

    # 参考 Robin DATA_INTERPRETATION_CONTENT_MESSAGE 格式（<> 分隔）
    interp_msg = DATA_INTERPRETATION_CONTENT_MESSAGE.format(
        goal=goal, data_html=data_html
    )

    response = _llm_call(
        interp_msg,
        config,
        system=DATA_INTERPRETATION_SYSTEM_MESSAGE,
        temperature=0,
    )

    # 解析 <> 分隔的四段输出（Robin 原版格式）
    parts = response.split("<>")
    EXPECTED = 4
    if len(parts) == EXPECTED:
        drugs_tested, analysis_summary, questions_raised, mechanistic_insights = parts
    else:
        drugs_tested = ""
        analysis_summary = response
        questions_raised = ""
        mechanistic_insights = ""

    # 追加已测试药物（Robin 原版策略：防止重复推荐）
    if drugs_tested:
        analysis_summary = (
            analysis_summary.strip()
            + " These drugs have already been tested: "
            + drugs_tested.strip()
            + " AS THEY HAVE BEEN TESTED, DO NOT SUGGEST THESE DRUGS AGAIN."
        )

    # Follow-up 建议
    followup_msg = FOLLOWUP_CONTENT_MESSAGE.format(
        goal=goal,
        analysis_summary=analysis_summary,
        mechanistic_insights=mechanistic_insights,
        questions_raised=questions_raised,
    )
    followup = _llm_call(followup_msg, config, system=FOLLOWUP_SYSTEM_MESSAGE, temperature=0)

    result = {
        "analysis_summary": analysis_summary.strip(),
        "mechanistic_insights": mechanistic_insights.strip(),
        "questions_raised": questions_raised.strip(),
        "followup_suggestions": followup,
        "drugs_tested": drugs_tested.strip(),
    }

    (analysis_dir / "consensus_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (analysis_dir / "consensus_results.txt").write_text(
        f"Analysis Summary:\n{result['analysis_summary']}\n\n"
        f"Mechanistic Insights:\n{result['mechanistic_insights']}\n\n"
        f"Questions Raised:\n{result['questions_raised']}\n\n"
        f"Follow-up Suggestions:\n{result['followup_suggestions']}",
        encoding="utf-8"
    )

    print(f"✅ Stage 3 完成: {analysis_dir}")
    return result


# ─────────────────────────────────────────────────────────
# 多轮迭代发现
# ─────────────────────────────────────────────────────────

# 已知因安全原因终止临床试验的药物关键词（全小写匹配）
_CLINICAL_FAILURES = [
    "mcc950", "crid3", "cp-456773",
    "bardoxolone", "cddo-me", "rta402", "rta 402",
    "verubecestat", "semagacestat", "aducanumab", "iniparib",
]


def multi_round_discovery(config: RobinConfiguration) -> dict:
    """多轮迭代发现（v5.1：完整 Robin 流程）"""
    config.validate()
    ctx = initialize_disease_context(config)
    results = {"round1": None, "round2": None, "merged_ranking": [], "ctx": ctx}

    print("\n" + "█"*60)
    print(f"█  Round 1：{ctx['disease_type']} 标准流程（Robin choix 排名）")
    print("█" * 60)

    # 将临床失败药物合并进 known_drugs 黑名单（生成阶段过滤）
    ctx["known_drugs"] = list(set(
        ctx.get("known_drugs", []) + _CLINICAL_FAILURES
    ))
    print(f"  [安全黑名单] 已加入 {len(_CLINICAL_FAILURES)} 个已知临床失败药物")

    candidate_goal, output_path = experimental_assay(config, ctx=ctx)
    ranked_r1 = therapeutic_candidates(
        config=config,
        candidate_generation_goal=candidate_goal,
        output_path=output_path,
        round_num=1,
        ctx=ctx,
    )
    results["round1"] = ranked_r1
    for h in ranked_r1:          # 标记轮次
        h["round"] = "R1"

    if config.discovery_rounds < 2:
        return results

    # 提取 Round 1 机制（跨轮约束）
    print("\n" + "─"*60)
    r1_mechanisms = []
    for h in ranked_r1[:5]:
        mech = _extract_core_mechanism(h["content"], config)
        if mech and mech not in r1_mechanisms:
            r1_mechanisms.append(mech)

    core_mechanism = r1_mechanisms[0] if r1_mechanisms else ""
    print(f"Round 1 核心机制: {core_mechanism}")

    (output_path / "round1_extracted_mechanism.txt").write_text(
        f"Top candidate: {ranked_r1[0]['name']}\n"
        f"Candidate name: {ranked_r1[0].get('candidate_name', 'unknown')}\n"
        f"Core mechanism: {core_mechanism}\n\n"
        f"All R1 mechanisms (cross-round diversity constraints):\n" +
        "\n".join(r1_mechanisms),
        encoding="utf-8"
    )

    print("\n" + "█"*60)
    print(f"█  Round 2：机制驱动跨领域深挖（跨轮约束激活）")
    print(f"█  机制：{core_mechanism[:50]}...")
    print("█" * 60)

    # [BUG-2b 修复] 将 Round 1 真实药物名加入 Round 2 黑名单
    r1_drug_names = [
        h.get("candidate_name", "")
        for h in ranked_r1
        if h.get("candidate_name", "")
    ]
    ctx_r2 = dict(ctx)
    original_known = list(ctx.get("known_drugs", []))
    ctx_r2["known_drugs"] = list(set(original_known + r1_drug_names))
    if r1_drug_names:
        print(f"  [跨轮黑名单] 已加入 Round 1 药物: {', '.join(r1_drug_names)}")

    ranked_r2 = therapeutic_candidates(
        config=config,
        candidate_generation_goal=candidate_goal,
        output_path=output_path,
        round_num=2,
        cross_domain_mechanism=core_mechanism,
        ctx=ctx_r2,          # 传入含 R1 药名的 ctx
        r1_mechanisms=r1_mechanisms,
    )
    results["round2"] = ranked_r2
    for h in ranked_r2:          # 标记轮次
        h["round"] = "R2"

    # 合并排名（注意：choix scores 可以是负数，正确处理）
    # [BUG-2b 修复] 去重基于 candidate_name（真实药物名），避免占位符冲突
    all_candidates = ranked_r1 + ranked_r2
    seen_drug_names = set()
    seen_placeholder_names = set()
    merged = []
    for h in sorted(all_candidates, key=lambda x: x["strength_score"], reverse=True):
        drug_name = h.get("candidate_name", "").strip().lower()
        placeholder = h["name"]
        # 优先用真实药物名去重；无药物名时用占位符
        dedup_key = drug_name if drug_name else placeholder
        seen_set = seen_drug_names if drug_name else seen_placeholder_names
        if dedup_key not in seen_set:
            seen_set.add(dedup_key)
            merged.append(h)
    results["merged_ranking"] = merged

    with open(output_path / "final_merged_ranking.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "name", "candidate_name", "round", "strength_score", "wins"])
        for rank, h in enumerate(merged, 1):
            round_tag = "R2" if "_round2" in h["name"] else "R1"
            writer.writerow([
                rank, h["name"],
                h.get("candidate_name", "unknown"),
                round_tag,
                f"{h['strength_score']:.4f}",
                h.get("wins", 0),
            ])

    print(f"\n{'='*60}")
    print("🎉 Robin v5.1 多轮发现完成！")
    print(f"疾病: {config.disease_name} [{ctx['disease_type']}]")
    print("最终 Top 5（choix.ilsr_pairwise 排名）：")
    for rank, h in enumerate(merged[:5], 1):
        tag = f"[{h.get('round', 'R1')}]"
        candidate = h.get("candidate_name", h["name"])
        print(f"  #{rank} {tag} {candidate} ({h['strength_score']:.4f})")
    print(f"\n输出目录: {output_path}")
    # 供 robin_demo.py 中的客户报告和验证方案生成使用
    results["output_path"] = output_path
    results["candidate_goal"] = candidate_goal
    return results
