"""Robin 本地版 v5.2 — 基于 Robin 原版源码改进版"""

from .config import RobinConfiguration
from .disease_registry import DiseaseRegistry, ASSAY_PARADIGMS
from .drug_registry import (
    get_known_drugs_for_disease,
    build_novelty_report,
    check_clinical_trials,
)
from .robin import (
    experimental_assay,
    therapeutic_candidates,
    data_analysis,
    multi_round_discovery,
    initialize_disease_context,
)
from .ranking import uniformly_random_pairs, run_pairwise_comparisons
from .prompts import (
    CANDIDATE_RANKING_SYSTEM_PROMPT,
    ASSAY_RANKING_SYSTEM_PROMPT,
    parse_candidate_blocks,
    parse_assay_proposals_json,
    Prompts,
)
from .open_targets import (
    get_disease_knowledge_context,
    verify_citation_crossref,
)

__all__ = [
    # 配置
    "RobinConfiguration",
    "Prompts",
    # 疾病注册表
    "DiseaseRegistry",
    "ASSAY_PARADIGMS",
    # 药物注册表
    "get_known_drugs_for_disease",
    "build_novelty_report",
    "check_clinical_trials",
    # 核心流水线
    "experimental_assay",
    "therapeutic_candidates",
    "data_analysis",
    "multi_round_discovery",
    "initialize_disease_context",
    # 排名工具
    "uniformly_random_pairs",
    "run_pairwise_comparisons",
    # 提示词工具
    "CANDIDATE_RANKING_SYSTEM_PROMPT",
    "ASSAY_RANKING_SYSTEM_PROMPT",
    "parse_candidate_blocks",
    "parse_assay_proposals_json",
    # Open Targets
    "get_disease_knowledge_context",
    "verify_citation_crossref",
]

__version__ = "5.2.0"
