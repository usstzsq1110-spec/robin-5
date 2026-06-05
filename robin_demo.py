"""
robin_demo.py v5.3 — 通用药物重定位发现平台

新增：
  - 自动生成客户报告（client_report.md）
  - 安全过滤（排除已知临床失败药物）
  - PubMed 新颖性评分
  - Assay 多样性约束（见 robin.py v5.3）
"""

from dotenv import load_dotenv
load_dotenv()

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from robin import (
    RobinConfiguration,
    DiseaseRegistry,
    ASSAY_PARADIGMS,
    multi_round_discovery,
    initialize_disease_context,
)
from client_report import generate_client_report, generate_validation_protocols, safety_filter


def show_disease_info(disease_name: str):
    print(f"\n{'='*60}")
    print(f"疾病信息分析：{disease_name}")
    print(f"{'='*60}")
    disease_type = DiseaseRegistry.detect_type(disease_name)
    efo_id = DiseaseRegistry.get_efo_id(disease_name)
    paradigm = DiseaseRegistry.get_assay_paradigm(disease_name)
    cross_domain_dirs = DiseaseRegistry.get_cross_domain_directions(disease_name)
    print(f"\n疾病类型识别: {disease_type}")
    print(f"EFO ID: {efo_id or '需要 API 查询'}")
    print(f"\n推荐实验范式:")
    print(f"  细胞模型: {', '.join(paradigm.cell_models[:3])}")
    print(f"  核心终点: {', '.join(paradigm.primary_endpoints[:2])}")
    print(f"  关键机制: {', '.join(paradigm.key_mechanisms[:3])}")
    print(f"  相关药物类别: {', '.join(paradigm.relevant_drug_classes[:3])}")
    print(f"\n跨领域搜索方向（前3个）:")
    for d in cross_domain_dirs[:3]:
        print(f"  → {d}")
    print(f"\n支持的疾病类型: {list(ASSAY_PARADIGMS.keys())}")


def main():
    parser = argparse.ArgumentParser(
        description="Robin v5.3 — 通用药物重定位发现平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--disease", default="dry age-related macular degeneration")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--llm", default="deepseek/deepseek-v4-pro")
    parser.add_argument("--num-assays", type=int, default=3)
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument("--num-queries", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--info-only", action="store_true")
    parser.add_argument("--no-client-report", action="store_true",
                        help="跳过客户报告生成")
    parser.add_argument("--no-pubmed", action="store_true",
                        help="跳过 PubMed 新颖性查询（网络受限时使用）")
    parser.add_argument("--no-protocols", action="store_true",
                        help="跳过实验验证方案生成")

    # 功能开关（保持与原版兼容）
    parser.add_argument("--no-open-targets", action="store_true")
    parser.add_argument("--no-critique-refine", action="store_true")
    parser.add_argument("--no-diversity", action="store_true")
    parser.add_argument("--no-hierarchical", action="store_true")
    parser.add_argument("--no-citation-verify", action="store_true")
    parser.add_argument("--no-europe-pmc", action="store_true")
    parser.add_argument("--no-cross-domain", action="store_true")
    parser.add_argument("--no-novelty-filter", action="store_true")
    parser.add_argument("--no-citation-traversal", action="store_true")
    parser.add_argument("--no-disease-aware", action="store_true")
    parser.add_argument("--no-dynamic-blacklist", action="store_true")
    parser.add_argument("--no-target-centric", action="store_true")
    parser.add_argument("--no-ct-check", action="store_true")
    parser.add_argument("--no-cross-round-diversity", action="store_true")
    parser.add_argument("--no-multidim-ranking", action="store_true")

    args = parser.parse_args()

    if args.info_only:
        show_disease_info(args.disease)
        return

    if args.quick:
        args.num_assays = 2
        args.num_candidates = 3
        args.num_queries = 2
        args.rounds = 1
        print("⚡ 快速测试模式")

    config = RobinConfiguration(
        disease_name=args.disease,
        llm_name=args.llm,
        num_assays=args.num_assays,
        num_candidates=args.num_candidates,
        num_queries=args.num_queries,
        discovery_rounds=args.rounds,
        enable_cross_domain=not args.no_cross_domain,
        enable_novelty_filter=not args.no_novelty_filter,
        enable_citation_traversal=not args.no_citation_traversal,
        enable_open_targets=not args.no_open_targets,
        enable_critique_refine=not args.no_critique_refine,
        enable_diversity_constraint=not args.no_diversity,
        enable_hierarchical_summary=not args.no_hierarchical,
        enable_citation_verify=not args.no_citation_verify,
        enable_europe_pmc=not args.no_europe_pmc,
        enable_disease_aware_assay=not args.no_disease_aware,
        enable_dynamic_blacklist=not args.no_dynamic_blacklist,
        enable_target_centric_search=not args.no_target_centric,
        enable_ct_novelty_check=not args.no_ct_check,
        enable_cross_round_diversity=not args.no_cross_round_diversity,
        enable_multidim_ranking=not args.no_multidim_ranking,
        deepseek_api_key=args.api_key or os.getenv("DEEPSEEK_API_KEY", ""),
    )

    disease_type = DiseaseRegistry.detect_type(args.disease)
    print("=" * 60)
    print("Robin v5.3 — 通用药物重定位发现平台")
    print("=" * 60)
    print(f"目标疾病    : {config.disease_name}")
    print(f"疾病类型    : {disease_type}")
    print(f"LLM 模型    : {config.llm_name}")
    print(f"发现轮数    : {config.discovery_rounds}")
    print()
    print("【v3 改进】")
    print(f"  跨领域查询    : {'✅' if config.enable_cross_domain else '❌'}")
    print(f"  新颖性过滤    : {'✅' if config.enable_novelty_filter else '❌'}")
    print(f"  引用追踪      : {'✅' if config.enable_citation_traversal else '❌'}")
    print(f"  多轮迭代      : {'✅' if config.discovery_rounds >= 2 else '❌'}")
    print()
    print("【v5.3 新增】")
    print(f"  Assay多样性约束: ✅")
    print(f"  安全过滤      : ✅")
    print(f"  PubMed新颖性  : {'✅' if not args.no_pubmed else '❌'}")
    print(f"  客户报告      : {'✅' if not args.no_client_report else '❌'}")
    print(f"  验证方案生成  : {'✅' if not args.no_protocols else '❌'}")
    print("=" * 60)

    # 运行多轮发现
    results = multi_round_discovery(config)

    # 最终汇总（robin.py 内部已打印 Top 5）
    merged = results.get("merged_ranking", results.get("round1", []))
    ctx = results.get("ctx", {})
    output_path = results.get("output_path")

    print(f"\n{'='*60}")
    print("🎉 Robin v5.3 运行完成！")
    print(f"{'='*60}")
    print(f"疾病: {config.disease_name} [{ctx.get('disease_type', 'unknown')}]")
    print(f"已知候选黑名单: {len(ctx.get('known_drugs', []))} 个（动态获取）")

    print(f"\n最终候选排名 Top 5：")
    for rank, h in enumerate(merged[:5], 1):
        round_num = h.get("round", "R1")
        display_name = h.get("candidate_name") or h["name"]
        print(f"  #{rank} [{round_num}] {display_name} ({h['strength_score']:.3f})")

    # 实验验证方案（文献驱动，在客户报告之前生成）
    protocols_text = ""
    if not args.no_protocols and output_path and merged:
        try:
            safe_cands, _ = safety_filter(merged, verbose=False)
            assay_strategy = results.get("assay_strategy", results.get("candidate_goal", ""))
            protocols_text = generate_validation_protocols(
                config=config,
                candidates=safe_cands if safe_cands else merged,
                assay_strategy=assay_strategy,
                output_path=output_path,
                n_candidates=3,
            )
        except Exception as e:
            print(f"\n⚠️  验证方案生成失败: {e}")

    # 客户报告（包含摘要 + 方案引用）
    if not args.no_client_report and output_path:
        try:
            report = generate_client_report(
                config=config,
                results=results,
                output_path=output_path,
                query_pubmed=not args.no_pubmed,
            )
            # 打印报告摘要到控制台
            print("\n" + "="*60)
            print("📋 客户报告预览（完整版见 client_report.md）")
            print("="*60)
            # 只打印前 600 字
            preview = report[:600]
            print(preview)
            if len(report) > 600:
                print(f"\n... [完整报告共 {len(report)} 字，已保存至输出目录]")
        except Exception as e:
            print(f"\n⚠️  客户报告生成失败: {e}")

    print(f"\n{'='*60}")
    print("💡 换个疾病试试：")
    print("  python robin_demo.py --disease \"Alzheimer's disease\" --quick")
    print("  python robin_demo.py --disease \"Parkinson's disease\" --quick")
    print("  python robin_demo.py --disease \"type 2 diabetes\" --quick")
    print("  python robin_demo.py --disease \"multiple sclerosis\" --quick")


if __name__ == "__main__":
    main()
