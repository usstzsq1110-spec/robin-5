"""
patch_v5_4.py — 修复 4 个问题

问题 1 (line 291): _extract_name_from_content 提取到描述句而非药名
问题 2 (line 1013): MCC950 等临床失败药物未在候选生成阶段被过滤
问题 3 (line 1119): Round 标签全显示 R1，且缺少 h["round"] 赋值
问题 4: results 未包含 output_path，客户报告无法运行

用法：
    cd E:\\Robin\\robin_v5_4\\robin_v5_fixed
    python patch_v5_4.py
"""

import ast, re, shutil
from pathlib import Path

TARGET = Path("robin/robin.py")

def patch(content: str) -> str:

    # ──────────────────────────────────────────────────────────
    # 问题 1：_extract_name_from_content 加药名验证
    # ──────────────────────────────────────────────────────────
    old1 = '''def _extract_name_from_content(content: str) -> str:
    """
    [BUG-1 修复] 从生成内容中提取药物名称。
    用于 fallback 模式下 candidate_name 字段缺失的情况。
    按优先级尝试多个正则模式。
    """
    patterns = [
        # **Candidate: DrugName** 或 **Drug: DrugName**
        r\'\\*\\*(?:Candidate|Drug|Compound):\\s*([^*\\n]{3,80})\\*\\*\',
        # Overview of Therapeutic Candidate: DrugName
        r\'(?:Overview of\\s+)?Therapeutic Candidate[:\\s]+([^\\n]{3,80})\',
        # Candidate: DrugName（行首）
        r\'^(?:Candidate|Drug|Compound):\\s*(.{3,80})$\',
        # MCC950 / Danicopan 等常见格式（括号别名）
        r\'^([A-Z][A-Za-z0-9\\-\\s]{2,40}(?:\\s*\\([^)]{2,40}\\))?)\\s*(?:is\\s+a|—|-)\',
    ]
    for pattern in patterns:
        m = re.search(pattern, content, re.IGNORECASE | re.MULTILINE)
        if m:
            name = m.group(1).strip().rstrip(\'.,;:\')
            if len(name) >= 3:
                return name
    return ""'''

    new1 = '''def _is_drug_name(name: str) -> bool:
    """
    判断提取的字符串是否像药名而非描述句。
    拒绝包含 'for AMD', 'based on', 'ability to' 等描述性词汇的字符串。
    """
    if not name or len(name) < 3:
        return False
    low = name.lower()
    bad = [
        r"\\bfor\\s+\\w+", r"\\bbased on\\b", r"\\bability to\\b",
        r"\\btreatment of\\b", r"\\bthat\\b", r"\\bwhich\\b",
        r"\\bby activat", r"\\bin\\s+\\w+ cells\\b", r"\\bto treat\\b",
        r"\\bpotential\\b", r"\\bcandidate\\b",
    ]
    return not any(re.search(p, low) for p in bad)


def _extract_name_from_content(content: str) -> str:
    """
    [BUG-1 修复] 从生成内容中提取药物名称。
    用于 fallback 模式下 candidate_name 字段缺失的情况。
    按优先级尝试多个正则模式，并验证提取结果是否真的像药名。
    """
    patterns = [
        # **Candidate: DrugName** 或 **Drug: DrugName**
        r\'\\*\\*(?:Candidate|Drug|Compound):\\s*([^*\\n]{3,80})\\*\\*\',
        # Overview of Therapeutic Candidate: DrugName
        r\'(?:Overview of\\s+)?Therapeutic Candidate[:\\s]+([^\\n]{3,80})\',
        # Candidate: DrugName（行首）
        r\'^(?:Candidate|Drug|Compound):\\s*([A-Z][^\\n]{2,60})$\',
        # DrugName is a / DrugName — 等常见格式
        r\'^([A-Z][A-Za-z0-9\\-\\s]{2,40}(?:\\s*\\([^)]{2,40}\\))?)\\s*(?:is\\s+a|—|-)\',
    ]
    for pattern in patterns:
        m = re.search(pattern, content, re.IGNORECASE | re.MULTILINE)
        if m:
            name = m.group(1).strip().rstrip(\'.,;:\')
            name = re.sub(
                r\'\\s*[\\(\\[,]\\s*(?:commercially\\s+available|Sigma[-\\s]?Aldrich|\'
                r\'Tocris|MedChemExpress|Cayman|Selleck|MedChem|\'
                r\'(?:Catalog|cat)\\.?\\s*No\\.?|CAS\\s*no\\.?).*\',
                \'\', name, flags=re.IGNORECASE
            ).strip()
            if _is_drug_name(name):
                return name
    return ""'''

    assert old1 in content, "❌ 问题1：目标字符串未找到"
    content = content.replace(old1, new1, 1)
    print("✅ 问题1 修复：_extract_name_from_content + _is_drug_name")

    # ──────────────────────────────────────────────────────────
    # 问题 2：multi_round_discovery 开头加临床失败黑名单
    # ──────────────────────────────────────────────────────────
    old2 = '''def multi_round_discovery(config: RobinConfiguration) -> dict:'''

    new2 = '''# 已知因安全原因终止临床试验的药物关键词（全小写匹配）
_CLINICAL_FAILURES = [
    "mcc950", "crid3", "cp-456773",
    "bardoxolone", "cddo-me", "rta402", "rta 402",
    "verubecestat", "semagacestat", "aducanumab", "iniparib",
]


def multi_round_discovery(config: RobinConfiguration) -> dict:'''

    assert old2 in content, "❌ 问题2：multi_round_discovery 未找到"
    content = content.replace(old2, new2, 1)
    print("✅ 问题2 修复：_CLINICAL_FAILURES 常量已定义")

    # 在 ctx 初始化之后注入黑名单（找 initialize_disease_context 调用之后）
    old2b = '''    candidate_goal, output_path = experimental_assay(config, ctx=ctx)'''
    new2b = '''    # 将临床失败药物合并进 known_drugs 黑名单（生成阶段过滤）
    ctx["known_drugs"] = list(set(
        ctx.get("known_drugs", []) + _CLINICAL_FAILURES
    ))
    print(f"  [安全黑名单] 已加入 {len(_CLINICAL_FAILURES)} 个已知临床失败药物")

    candidate_goal, output_path = experimental_assay(config, ctx=ctx)'''

    assert old2b in content, "❌ 问题2b：experimental_assay 调用未找到"
    content = content.replace(old2b, new2b, 1)
    print("✅ 问题2 修复：黑名单已注入 ctx")

    # ──────────────────────────────────────────────────────────
    # 问题 3a：修复内部 Top 5 打印的 tag 逻辑
    # ──────────────────────────────────────────────────────────
    old3 = '''        tag = "[R2-跨领域]" if "_round2" in h["name"] else "[R1-标准]"'''
    new3 = '''        tag = f"[{h.get('round', 'R1')}]"'''

    assert old3 in content, "❌ 问题3：tag 行未找到"
    content = content.replace(old3, new3, 1)
    print("✅ 问题3a 修复：内部 Top 5 tag 逻辑已修正")

    # 问题 3b：加 Round 标记赋值
    # 在 results["round1"] = ranked_r1 后面加标记
    old3b = '''    results["round1"] = ranked_r1'''
    new3b = '''    results["round1"] = ranked_r1
    for h in ranked_r1:          # 标记轮次
        h["round"] = "R1"'''

    assert old3b in content, "❌ 问题3b：results[round1] 未找到"
    content = content.replace(old3b, new3b, 1)
    print("✅ 问题3b 修复：R1 轮次标记已加入")

    old3c = '''    results["round2"] = ranked_r2'''
    new3c = '''    results["round2"] = ranked_r2
    for h in ranked_r2:          # 标记轮次
        h["round"] = "R2"'''

    assert old3c in content, "❌ 问题3c：results[round2] 未找到"
    content = content.replace(old3c, new3c, 1)
    print("✅ 问题3c 修复：R2 轮次标记已加入")

    # ──────────────────────────────────────────────────────────
    # 问题 4：results 加入 output_path 和 candidate_goal
    # ──────────────────────────────────────────────────────────
    old4 = '''    return results'''
    new4 = '''    # 供 robin_demo.py 中的客户报告和验证方案生成使用
    results["output_path"] = output_path
    results["candidate_goal"] = candidate_goal
    return results'''

    # 只替换 multi_round_discovery 里的最后一个 return results
    # 用 rfind 找最后一次出现
    idx = content.rfind(old4)
    assert idx != -1, "❌ 问题4：return results 未找到"
    content = content[:idx] + new4 + content[idx + len(old4):]
    print("✅ 问题4 修复：output_path 和 candidate_goal 已加入 results")

    return content


def main():
    if not TARGET.exists():
        print(f"❌ 找不到 {TARGET}，请在项目根目录运行")
        return

    backup = TARGET.with_suffix(".py.bak_v54")
    shutil.copy2(TARGET, backup)
    print(f"✅ 已备份: {backup.name}\n")

    content = TARGET.read_text(encoding="utf-8")

    try:
        content = patch(content)
    except AssertionError as e:
        print(str(e))
        print("修复中止，文件未修改")
        return

    # 语法验证
    try:
        ast.parse(content)
    except SyntaxError as e:
        print(f"❌ 语法错误（行 {e.lineno}）: {e.msg}，已放弃写入")
        return

    TARGET.write_text(content, encoding="utf-8")
    print(f"\n✅ 全部修复完成，语法验证通过")
    print(f"   修复后行数: {content.count(chr(10))}")
    print(f"\n现在可以运行：")
    print(f"  python robin_demo.py --disease \"dry age-related macular degeneration\"")


if __name__ == "__main__":
    main()
