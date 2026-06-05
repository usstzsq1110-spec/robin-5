"""
patch_prompts.py — 修复 prompts.py 中的排名 prompt 格式

问题：ASSAY_RANKING_PROMPT_FORMAT 和 CANDIDATE_RANKING_PROMPT_FORMAT
      使用 JSON Schema 格式，DeepSeek 看到 Schema 定义后返回空字符串。

修复：改为填空模板 + "A 或 B" 格式，与 ranking.py v5.2 匹配。

用法：
    cd E:\\Robin\\robin_v5_4\\robin_v5_fixed
    python patch_prompts.py
"""

import ast
import re
import shutil
from pathlib import Path

TARGET = Path("robin/prompts.py")

# ── 修复后的两个 prompt format（直接替换整个变量定义）────────────────────

NEW_ASSAY_FORMAT = '''\
ASSAY_RANKING_PROMPT_FORMAT = (
    "Evaluate the two experimental assays above based on:\\n"
    "1. Biological relevance to the disease\\n"
    "2. Simplicity and speed of readout\\n"
    "3. Direct measurement of functional endpoints\\n"
    "4. Scientific rigor and reproducibility\\n"
    "5. Historical usage and validation\\n\\n"
    "Respond ONLY with a valid JSON object in exactly this format "
    "(fill in your actual analysis as plain text values):\\n"
    "{{\\n"
    '    \\"Analysis\\": \\"your detailed comparative analysis of the two assays\\",\\n'
    '    \\"Reasoning\\": \\"your explanation of why the winner is better suited\\",\\n'
    '    \\"Winner\\": \\"A\\",\\n'
    '    \\"Loser\\": \\"B\\"\\n'
    "}}\\n\\n"
    "Use exactly the letter A or B in the Winner and Loser fields. "
    "A refers to the first assay shown above, B refers to the second."
)'''

NEW_CANDIDATE_FORMAT = '''\
CANDIDATE_RANKING_PROMPT_FORMAT = (
    "Evaluate the two drug candidates above based on:\\n"
    "1. Strength of mechanistic rationale\\n"
    "2. Quality of preclinical evidence\\n"
    "3. Clinical translatability and safety profile\\n"
    "4. Novelty and differentiation from existing treatments\\n"
    "5. Feasibility of development\\n\\n"
    "Respond ONLY with a valid JSON object in exactly this format "
    "(fill in your actual analysis as plain text values):\\n"
    "{{\\n"
    '    \\"Analysis\\": \\"your detailed comparative analysis of the two candidates\\",\\n'
    '    \\"Reasoning\\": \\"your explanation of why the winner is the better candidate\\",\\n'
    '    \\"Winner\\": \\"A\\",\\n'
    '    \\"Loser\\": \\"B\\"\\n'
    "}}\\n\\n"
    "Use exactly the letter A or B in the Winner and Loser fields. "
    "A refers to the first candidate shown above, B refers to the second."
)'''


def find_assignment_block(content: str, var_name: str) -> tuple[int, int] | None:
    """
    在源码中找到 var_name = ( ... ) 的完整块，返回 (start, end) 字节偏移。
    通过括号计数来确定结束位置，不依赖精确字符串匹配。
    """
    # 找变量赋值起始位置
    pattern = rf'^{var_name}\s*=\s*\('
    m = re.search(pattern, content, re.MULTILINE)
    if not m:
        return None

    start = m.start()
    # 从 '(' 开始计数括号深度
    depth = 0
    i = m.end() - 1  # 指向第一个 '('
    in_single = False
    in_double = False
    escape = False

    while i < len(content):
        ch = content[i]
        if escape:
            escape = False
        elif ch == '\\' and (in_single or in_double):
            escape = True
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    return start, i + 1
        i += 1
    return None


def patch_file(path: Path) -> None:
    if not path.exists():
        print(f"❌ 找不到文件: {path}")
        print("   请确认在 robin_v5_fixed 根目录下运行")
        return

    # 备份
    backup = path.with_suffix(".py.bak_prompt")
    shutil.copy2(path, backup)
    print(f"✅ 已备份至: {backup.name}")

    content = path.read_text(encoding="utf-8")
    replacements = [
        ("ASSAY_RANKING_PROMPT_FORMAT",     NEW_ASSAY_FORMAT),
        ("CANDIDATE_RANKING_PROMPT_FORMAT",  NEW_CANDIDATE_FORMAT),
    ]

    offset = 0  # 累计偏移（替换后字符串长度变化）
    patched = content

    for var_name, new_block in replacements:
        result = find_assignment_block(patched, var_name)
        if result is None:
            print(f"❌ {var_name} 未找到，跳过")
            continue
        start, end = result
        patched = patched[:start] + new_block + patched[end:]
        print(f"✅ 已替换: {var_name}")

    if patched == content:
        print("\n⚠️  文件未发生变化，请检查变量名是否存在")
        return

    # 写入前先验证语法
    try:
        ast.parse(patched)
    except SyntaxError as e:
        print(f"\n❌ 语法错误（第 {e.lineno} 行）: {e.msg}")
        print("   已放弃写入，备份文件未改动")
        return

    path.write_text(patched, encoding="utf-8")
    print("\n✅ prompts.py 写入成功")
    print("✅ Python 语法验证通过")
    print("\n现在可以重新运行:")
    print("  python robin_demo.py --disease \"dry age-related macular degeneration\" --quick")


if __name__ == "__main__":
    patch_file(TARGET)
