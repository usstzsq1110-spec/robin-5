"""
config.py v5.2 — 集成 Prompts 验证类
"""

from dataclasses import dataclass, field
from pathlib import Path
import os

from .prompts import Prompts


@dataclass
class RobinConfiguration:
    """Robin v5.2 完全通用配置，含 Prompts 验证类"""

    # ── 核心输入 ──────────────────────────────────────────
    disease_name: str = "dry age-related macular degeneration"

    # ── LLM 配置 ──────────────────────────────────────────
    llm_name: str = "deepseek/deepseek-v4-pro"
    llm_config: dict = field(default_factory=lambda: {
        "temperature": 0,       # Robin 原版策略：temperature=0 确保一致性
        "max_tokens": 4096,
    })

    # ── 提示词（Prompts 验证类，直接参考 Robin configuration.py）──
    # 实例化时自动验证所有占位符正确性
    prompts: Prompts = field(default_factory=Prompts)

    # ── 流水线规模 ─────────────────────────────────────────
    num_queries: int = 5
    num_assays: int = 5
    num_candidates: int = 10
    # double_queries 自动计算（Robin 原版策略）
    @property
    def double_queries(self) -> int:
        return 2 * self.num_queries

    num_cross_domain_queries: int = 3
    max_papers_per_query: int = 5
    discovery_rounds: int = 2

    # ── v3 改进开关 ────────────────────────────────────────
    enable_cross_domain: bool = True
    enable_novelty_filter: bool = True
    enable_citation_traversal: bool = True
    max_citation_papers: int = 5

    # ── v4 改进开关 ────────────────────────────────────────
    enable_open_targets: bool = True
    enable_critique_refine: bool = True
    enable_diversity_constraint: bool = True
    enable_hierarchical_summary: bool = True
    enable_citation_verify: bool = True
    enable_europe_pmc: bool = True

    # ── v5 泛化改进开关 ────────────────────────────────────
    enable_disease_aware_assay: bool = True
    enable_dynamic_blacklist: bool = True
    enable_target_centric_search: bool = True
    enable_ct_novelty_check: bool = True
    enable_cross_round_diversity: bool = True
    enable_multidim_ranking: bool = True

    # ── 动态黑名单（运行时填充）──────────────────────────
    known_candidates: list = field(default_factory=list)

    # ── API 密钥 ──────────────────────────────────────────
    deepseek_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "")
    )

    # ── 输出路径 ──────────────────────────────────────────
    output_dir: str = "robin_output"

    def get_output_path(self, timestamp: str) -> Path:
        safe_name = self.disease_name.replace(" ", "_")[:50]
        return Path(self.output_dir) / f"{safe_name}_{timestamp}"

    def validate(self):
        if not self.deepseek_api_key:
            raise ValueError(
                "请设置 DEEPSEEK_API_KEY 环境变量。\n"
                "获取方式：https://platform.deepseek.com"
            )
        return True
