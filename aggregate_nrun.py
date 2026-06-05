"""
aggregate_nrun.py — Robin n-run 结果汇总分析

读取 nrun_wrapper.py 跑出来的所有 run_NNN/metadata.json,
聚合输出 Markdown 报告:
  - 单药频次表(谁出现得多)
  - Top-K 频次表(谁进 Top 3 的次数多)
  - 机制类别频次(按关键词归类)
  - 分数分布(每个药物历次得分的 mean/std)
  - Stage 1 assay 选择分布

用法:
    python aggregate_nrun.py --nrun-dir nrun_results/dry_age_..._20260602_180000
    python aggregate_nrun.py --nrun-dir <dir> --top-n 10
"""

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


# ─────────────────────────────────────────────────────────
# 药名归一化
# ─────────────────────────────────────────────────────────

def normalize_drug_name(raw: str) -> str:
    """
    把 LLM 生成的冗长药名归一化到核心名字。
    示例:
      "LNP023 (Iptacopan)" → "LNP023 (Iptacopan)"  # 保留
      "Nicotinamide riboside (NR; e.g., ChromaDex Niagen, CAS: 1341-23-7)" → "Nicotinamide riboside"
      "ZLN005 (CAS: 49671-76-3; a selective PGC-1α transcriptional activator)" → "ZLN005"
      "Fisetin (CAS: 528-48-3; a flavonoid" → "Fisetin"
      "Mdivi-1 attenuates oxidative stress" → "Mdivi-1"
    """
    if not raw:
        return ""
    name = raw.strip()

    # 1. 剥离 CAS 号包裹的括号内容
    name = re.sub(r'\s*\(.*?CAS[:\s]+[\d\-]+.*?\)', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\s*\(CAS[:\s]+[\d\-]+[^)]*\)?', '', name, flags=re.IGNORECASE)

    # 2. 剥离 "(e.g., ChromaDex Niagen, ...)" 这类厂商/目录信息
    name = re.sub(
        r'\s*\([^)]*(?:e\.g\.|Sigma|Tocris|MedChem|ChromaDex|Cayman|Selleck|catalog)[^)]*\)?',
        '', name, flags=re.IGNORECASE
    )

    # 3. 剥离 "also known as ..." 的解释
    name = re.sub(r'\s*\(also known as[^)]+\)?', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\s*\(A specific[^)]+\)?', '', name, flags=re.IGNORECASE)

    # 4. 剥离描述性后缀(以 attenuates/induces/inhibits 等动词开头)
    name = re.sub(
        r'\s+(?:attenuates|induces|inhibits|activates|modulates|targets|enhances|protects)\b.*',
        '', name, flags=re.IGNORECASE
    )

    # 5. 剥离截断的不完整括号
    if name.count('(') > name.count(')'):
        # 找到第一个未闭合的左括号,从那里截断
        idx = name.rfind('(')
        if idx > 0:
            name = name[:idx].strip()

    # 6. 标准化空白
    name = re.sub(r'\s+', ' ', name).strip()
    name = name.rstrip(',.;:')

    return name


def canonical_key(name: str) -> str:
    """生成用于去重比较的 canonical key(更激进的归一化)"""
    norm = normalize_drug_name(name).lower()
    # 去括号及其内容(保留主名)
    norm = re.sub(r'\s*\([^)]*\)', '', norm).strip()
    return norm


# ─────────────────────────────────────────────────────────
# 机制类别归类
# ─────────────────────────────────────────────────────────

# 简单关键词匹配。每个药物按其名字或描述里的关键词归到一个机制类别。
# 这是初版,后续可换成 LLM 分类。
MECHANISM_KEYWORDS = {
    "complement": [
        "iptacopan", "lnp023", "danicopan", "pegcetacoplan", "avacincaptad",
        "factor b", "factor d", "c3", "c5", "complement", "anaphylatoxin"
    ],
    "autophagy_lysosomal": [
        "rapamycin", "trehalose", "ml-sa", "trpml", "tfeb", "lithium",
        "carbamazepine", "phenylbutyrate", "4-pba", "autophagy", "lysosomal"
    ],
    "mitochondrial_mitophagy": [
        "urolithin", "mitoq", "mdivi", "elamipretide", "sirt", "srt1720",
        "mitochonic", "alisporivir", "nicotinamide riboside", "nr",
        "mitophagy", "mitochondrial", "pgc-1", "zln005"
    ],
    "oxidative_stress_nrf2": [
        "sulforaphane", "fenretinide", "omaveloxolone", "rta 408", "rta408",
        "bardoxolone", "nrf2", "keap1", "ferulic acid", "fisetin",
        "curcumin", "antioxidant"
    ],
    "metabolic_ampk": [
        "metformin", "ampk", "a-769662", "fenofibrate", "ppar",
        "lipid", "cholesterol", "statin"
    ],
    "rock_inhibition": [
        "fasudil", "ripasudil", "belumosudil", "kd025", "rock"
    ],
    "nlrp3_inflammasome": [
        "dapansutrile", "olt1177", "mcc950", "nlrp3", "inflammasome",
        "il-1", "il-18"
    ],
    "rpe_specific": [
        "ph002", "ph-tr", "apoe", "fenretinide", "visual cycle"
    ],
    "other_novel": [],  # 兜底
}


def classify_mechanism(drug_name: str, full_context: str = "") -> str:
    """根据药名和上下文归类机制。返回类别 key 或 'other_novel'"""
    haystack = (drug_name + " " + full_context).lower()
    for category, keywords in MECHANISM_KEYWORDS.items():
        for kw in keywords:
            if kw in haystack:
                return category
    return "other_novel"


# ─────────────────────────────────────────────────────────
# 数据收集
# ─────────────────────────────────────────────────────────

def load_all_runs(nrun_dir: Path) -> list[dict]:
    """读取所有 run_NNN/metadata.json"""
    runs = []
    for run_dir in sorted(nrun_dir.glob("run_*")):
        meta_file = run_dir / "metadata.json"
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            runs.append(meta)
        except Exception as e:
            print(f"  ⚠️  无法读取 {meta_file}: {e}")
    return runs


def aggregate(runs: list[dict], top_n: int = 10) -> dict:
    """聚合统计"""
    n_total = len(runs)
    n_success = sum(1 for r in runs if r.get("status") == "success")

    # 单药频次(基于 canonical_key 去重)
    drug_appearance = Counter()  # 出现在 Top 5 的次数
    drug_top3 = Counter()  # 进入 Top 3 的次数
    drug_top1 = Counter()  # 拿到 Top 1 的次数
    drug_scores = defaultdict(list)
    drug_display_names = {}  # canonical → 一个 representative display name

    # 机制类别
    mech_top5 = Counter()
    mech_top3 = Counter()
    mech_top1 = Counter()

    # Stage 1 assay 频次
    stage1_assays = Counter()

    # R1 机制字符串(直接计数)
    r1_mechanisms = Counter()

    # Fallback 触发统计
    fallback_runs = 0

    for run in runs:
        if run.get("status") != "success":
            continue

        top5 = run.get("top5", [])
        for entry in top5:
            raw_name = entry.get("name", "")
            score = entry.get("score", 0.0)
            rank = entry.get("rank", 99)

            display = normalize_drug_name(raw_name)
            key = canonical_key(raw_name)
            if not key:
                continue

            if key not in drug_display_names:
                drug_display_names[key] = display

            drug_appearance[key] += 1
            drug_scores[key].append(score)

            if rank <= 3:
                drug_top3[key] += 1
            if rank == 1:
                drug_top1[key] += 1

            mech = classify_mechanism(display)
            mech_top5[mech] += 1
            if rank <= 3:
                mech_top3[mech] += 1
            if rank == 1:
                mech_top1[mech] += 1

        stage1_assays[run.get("stage1_assay", "")] += 1
        r1_mech = run.get("r1_mechanism_str", "")
        if r1_mech:
            r1_mechanisms[r1_mech[:80]] += 1

        if run.get("n_fallback_triggers", 0) > 0:
            fallback_runs += 1

    # 构造结果表
    drug_table = []
    for key, count in drug_appearance.most_common(top_n):
        scores = drug_scores[key]
        drug_table.append({
            "name": drug_display_names[key],
            "appearance": count,
            "top3": drug_top3[key],
            "top1": drug_top1[key],
            "mean_score": statistics.mean(scores) if scores else 0,
            "std_score": statistics.stdev(scores) if len(scores) > 1 else 0,
            "max_score": max(scores) if scores else 0,
            "mechanism": classify_mechanism(drug_display_names[key]),
        })

    return {
        "n_total": n_total,
        "n_success": n_success,
        "fallback_runs": fallback_runs,
        "drug_table": drug_table,
        "mech_top5": dict(mech_top5.most_common()),
        "mech_top3": dict(mech_top3.most_common()),
        "mech_top1": dict(mech_top1.most_common()),
        "stage1_assays": dict(stage1_assays.most_common(5)),
        "r1_mechanisms_top5": dict(r1_mechanisms.most_common(5)),
    }


# ─────────────────────────────────────────────────────────
# 报告生成
# ─────────────────────────────────────────────────────────

def render_report(agg: dict, disease: str) -> str:
    """生成 Markdown 报告"""
    lines = []
    lines.append(f"# Robin n-run 聚合报告")
    lines.append(f"")
    lines.append(f"**疾病**: {disease}")
    lines.append(f"**成功运行**: {agg['n_success']} / {agg['n_total']}")
    lines.append(f"**Fallback 触发的运行数**: {agg['fallback_runs']} "
                 f"({agg['fallback_runs']/max(agg['n_success'],1)*100:.0f}%)")
    lines.append(f"")
    lines.append(f"---")
    lines.append(f"")

    # ─── 药物频次表 ───
    lines.append(f"## 候选药物频次(Top {len(agg['drug_table'])})")
    lines.append(f"")
    lines.append(f"按候选药物在 Top 5 的出现次数排序。")
    lines.append(f"")
    lines.append(f"| 候选药物 | Top5 频次 | Top3 频次 | Top1 频次 | 均分 | 标准差 | 最高分 | 机制类别 |")
    lines.append(f"|---|---:|---:|---:|---:|---:|---:|---|")
    n = agg['n_success']
    for d in agg['drug_table']:
        lines.append(
            f"| {d['name'][:50]} | {d['appearance']}/{n} | {d['top3']}/{n} | "
            f"{d['top1']}/{n} | {d['mean_score']:.2f} | {d['std_score']:.2f} | "
            f"{d['max_score']:.2f} | {d['mechanism']} |"
        )
    lines.append(f"")
    lines.append(f"**解读**: ")
    lines.append(f"- Top5 频次高 = 系统反复指向该药物")
    lines.append(f"- Top1 频次高 = 该药物经常被判为最佳候选")
    lines.append(f"- 标准差低 = 评分稳定,系统对该药物判断一致")
    lines.append(f"")

    # ─── 机制类别频次 ───
    lines.append(f"## 机制类别频次")
    lines.append(f"")
    lines.append(f"按药名关键词归类。同一药物在不同 round 出现都计数。")
    lines.append(f"")
    lines.append(f"| 机制类别 | Top5 出现 | Top3 出现 | Top1 出现 |")
    lines.append(f"|---|---:|---:|---:|")
    all_mechs = set(agg['mech_top5'].keys()) | set(agg['mech_top3'].keys()) | set(agg['mech_top1'].keys())
    for mech in sorted(all_mechs, key=lambda m: -agg['mech_top5'].get(m, 0)):
        lines.append(
            f"| {mech} | {agg['mech_top5'].get(mech, 0)} | "
            f"{agg['mech_top3'].get(mech, 0)} | {agg['mech_top1'].get(mech, 0)} |"
        )
    lines.append(f"")
    lines.append(f"**解读**: 一个机制类别频次 ≥ 50% × n_success 说明系统稳定指向该机制方向,")
    lines.append(f"是可能的真信号。")
    lines.append(f"")

    # ─── Stage 1 assay 选择 ───
    lines.append(f"## Stage 1 实验方案选择分布")
    lines.append(f"")
    lines.append(f"| Assay | 频次 |")
    lines.append(f"|---|---:|")
    for assay, count in agg['stage1_assays'].items():
        lines.append(f"| {assay or '(空)'} | {count} |")
    lines.append(f"")

    # ─── R1 机制描述(原始) ───
    lines.append(f"## R1 核心机制(Top 5 原始字符串)")
    lines.append(f"")
    lines.append(f"| 机制描述 | 频次 |")
    lines.append(f"|---|---:|")
    for mech, count in agg['r1_mechanisms_top5'].items():
        lines.append(f"| {mech[:80]} | {count} |")
    lines.append(f"")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Robin n-run 结果聚合")
    parser.add_argument("--nrun-dir", required=True, help="n-run 输出目录")
    parser.add_argument("--top-n", type=int, default=15,
                        help="药物频次表显示前 N 个(默认 15)")
    parser.add_argument("--output", default=None,
                        help="报告输出路径(默认 nrun_dir/aggregate_report.md)")
    args = parser.parse_args()

    nrun_dir = Path(args.nrun_dir)
    if not nrun_dir.exists():
        print(f"错误: 找不到目录 {nrun_dir}")
        return

    # 读取配置
    config_file = nrun_dir / "nrun_config.json"
    disease = ""
    if config_file.exists():
        config = json.loads(config_file.read_text(encoding="utf-8"))
        disease = config.get("disease", "")

    # 收集运行结果
    print(f"扫描 {nrun_dir}...")
    runs = load_all_runs(nrun_dir)
    print(f"找到 {len(runs)} 次运行记录")

    if not runs:
        print("没有可用的运行结果")
        return

    # 聚合分析
    agg = aggregate(runs, top_n=args.top_n)
    print(f"成功运行: {agg['n_success']}, fallback 触发: {agg['fallback_runs']}")

    # 生成报告
    report_md = render_report(agg, disease)
    output_path = Path(args.output) if args.output else nrun_dir / "aggregate_report.md"
    output_path.write_text(report_md, encoding="utf-8")

    # 同时存原始 JSON
    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(agg, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\n报告已生成: {output_path}")
    print(f"原始数据: {json_path}")

    # 终端打印关键洞察
    print(f"\n{'='*60}")
    print(f"快速摘要")
    print(f"{'='*60}")
    print(f"\nTop 5 出现最多的药物:")
    for d in agg['drug_table'][:5]:
        print(f"  - {d['name'][:50]:50s} Top5={d['appearance']}/{agg['n_success']} "
              f"Top1={d['top1']}/{agg['n_success']} "
              f"均分={d['mean_score']:.2f}±{d['std_score']:.2f}")

    print(f"\nTop 3 机制类别:")
    sorted_mechs = sorted(agg['mech_top5'].items(), key=lambda x: -x[1])[:3]
    for mech, count in sorted_mechs:
        pct = count / max(agg['n_success'], 1) * 100
        print(f"  - {mech:35s} 出现 {count} 次 ({pct:.0f}% × Top5 容量)")


if __name__ == "__main__":
    main()
