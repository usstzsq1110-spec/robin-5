"""
literature.py v4.0
改进四：层次化文献摘要（避免截断导致关键发现遗漏）
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import litellm

from .pdf_downloader import (
    auto_download_papers,
    download_cited_papers,
    get_existing_pdfs,
)


def _hierarchical_summarize(
    txt_path: Path,
    query: str,
    max_chars: int = 6000,
) -> str:
    """
    改进四：层次化文献摘要。
    原始实现直接截取前 N 字符，导致结论部分被遗漏。
    本函数按优先级提取：摘要 > 结论 > 与查询最相关段落。

    对应原版 Robin PaperQA2 的分块检索策略。
    """
    try:
        content = txt_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

    parts = []
    used_chars = 0

    # 1. 标题（必须包含）
    title_match = re.search(r'Title:\s*([^\n]+)', content)
    if title_match:
        title = f"标题：{title_match.group(1).strip()}"
        parts.append(title)
        used_chars += len(title)

    # 2. 摘要（最高优先级）
    abstract_match = re.search(
        r'Abstract[:\s]*\n(.*?)(?:\n\n|\nIntroduction|\nBackground)',
        content, re.DOTALL | re.IGNORECASE
    )
    if abstract_match:
        abstract = abstract_match.group(1).strip()[:1500]
        parts.append(f"摘要：\n{abstract}")
        used_chars += len(abstract)

    # 3. 结论/讨论（次高优先级，最常被截断）
    conclusion_match = re.search(
        r'(?:Conclusion[s]?|Discussion)[:\s]*\n(.*?)(?:\n\n[A-Z]|\nReferences|\Z)',
        content, re.DOTALL | re.IGNORECASE
    )
    if conclusion_match and used_chars < max_chars:
        conclusion = conclusion_match.group(1).strip()[:1500]
        parts.append(f"结论：\n{conclusion}")
        used_chars += len(conclusion)

    # 4. 与查询最相关的段落（关键词匹配）
    if used_chars < max_chars:
        query_keywords = [
            w.lower() for w in re.split(r'\W+', query)
            if len(w) > 4
        ][:8]

        paragraphs = [
            p.strip() for p in re.split(r'\n{2,}', content)
            if len(p.strip()) > 100
        ]

        scored = []
        for para in paragraphs:
            para_lower = para.lower()
            score = sum(1 for kw in query_keywords if kw in para_lower)
            if score >= 2:
                scored.append((score, para))

        scored.sort(reverse=True)
        remaining = max_chars - used_chars
        for _, para in scored[:4]:
            if remaining <= 0:
                break
            excerpt = para[:min(500, remaining)]
            parts.append(f"相关段落：\n{excerpt}")
            remaining -= len(excerpt)

    return "\n\n".join(parts)


def _read_fulltext_files(
    papers_dir: Path,
    query: str = "",
    use_hierarchical: bool = True,
    max_chars_per_file: int = 6000,
) -> str:
    """
    读取 papers_dir 中所有论文文件。
    改进四：use_hierarchical=True 时使用层次化摘要而非简单截断。
    """
    txt_files = get_existing_pdfs(papers_dir)
    if not txt_files:
        return ""

    parts = []
    for i, f in enumerate(txt_files[:10], 1):
        try:
            if use_hierarchical and query:
                content = _hierarchical_summarize(f, query, max_chars_per_file)
            else:
                content = f.read_text(
                    encoding="utf-8", errors="ignore"
                )[:max_chars_per_file]
            parts.append(f"=== 论文 {i}: {f.stem} ===\n{content}\n")
        except Exception:
            continue

    combined = "\n".join(parts)
    mode = "层次化摘要" if use_hierarchical else "直接截断"
    print(f"    [全文读取-{mode}] {len(txt_files)} 篇，共 {len(combined)//1000}K 字符")
    return combined


def _fulltext_review(
    query: str,
    papers_dir: Path,
    config,
    depth: str = "crow",
    cross_domain: bool = False,
    use_hierarchical: bool = True,
) -> str:
    """全文直读综述，支持层次化摘要（改进四）"""
    fulltext_context = _read_fulltext_files(
        papers_dir, query=query,
        use_hierarchical=use_hierarchical,
    )
    if not fulltext_context:
        return _abstract_review(query, config, depth=depth, cross_domain=cross_domain)

    cross_domain_instruction = """
⚡ 跨领域发现指令：
1. 这些论文中的机制在其他疾病中是否有研究？
2. 其他领域是否有药物靶向相同分子靶点？
3. 主动指出任何跨领域联系。
""" if cross_domain else ""

    if depth == "falcon":
        prompt = f"""你是顶级科学分析专家（Robin Falcon Agent）。
{cross_domain_instruction}
研究问题：{query}

论文内容（含摘要、结论、相关段落）：
{fulltext_context}

深度分析（必须引用具体论文编号和数据）：
1. 核心科学机制（精确到蛋白质/基因级别）
2. 实验证据强度（体外/体内/临床，区分证据等级）
3. 药物靶点机会（可成药的具体分子靶点）
4. 现有候选分析（已知药物的证据评估）
5. 关键障碍（什么是最大的未解决问题）
6. 下一步建议（最小化验证实验设计）
{"7. 跨领域机会（其他疾病领域的可重定位药物）" if cross_domain else ""}"""
    else:
        prompt = f"""你是专业科学文献综述专家（Robin Crow Agent）。
{cross_domain_instruction}
查询：{query}

论文内容：
{fulltext_context}

综述（引用具体论文编号）：
1. 主要发现（3-5个关键点，含具体数据）
2. 关键机制
3. 研究空白
4. 科学影响
{"5. 跨领域联系" if cross_domain else ""}"""

    try:
        response = litellm.completion(
            model=config.llm_name,
            messages=[{"role": "user", "content": prompt}],
            api_key=config.deepseek_api_key,
            temperature=0.1,
            max_tokens=3000,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[LLM 调用失败: {e}]"


def _pubmed_search(query: str, max_results: int = 10) -> list[dict]:
    """PubMed 摘要搜索（降级备用）"""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    try:
        req = urllib.request.Request(
            f"{base}/esearch.fcgi?db=pubmed"
            f"&term={urllib.parse.quote(query)}"
            f"&retmax={max_results}&retmode=json&sort=relevance",
            headers={"User-Agent": "RobinLocal/4.0"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        pmids = data.get("esearchresult", {}).get("idlist", [])
    except Exception:
        return []

    if not pmids:
        return []

    try:
        req = urllib.request.Request(
            f"{base}/esummary.fcgi"
            f"?db=pubmed&id={','.join(pmids[:max_results])}&retmode=json",
            headers={"User-Agent": "RobinLocal/4.0"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        results = data.get("result", {})
        return [
            {
                "pmid": pmid,
                "title": results[pmid].get("title", ""),
                "pubdate": results[pmid].get("pubdate", ""),
                "abstract": results[pmid].get("abstract", ""),
            }
            for pmid in pmids[:max_results]
            if pmid in results
        ]
    except Exception:
        return []


def _abstract_review(
    query: str, config, depth: str = "crow", cross_domain: bool = False
) -> str:
    """降级：基于摘要的综述"""
    papers = _pubmed_search(query, max_results=12)
    if not papers:
        return f"未找到文献：{query}"

    context = "\n\n".join([
        f"[{i}] {p['title']} ({p['pubdate']})\n{p['abstract'][:600]}"
        for i, p in enumerate(papers[:10], 1)
        if p.get("abstract")
    ])

    cross_note = "\n注意：寻找跨疾病领域的药物重定位机会。" if cross_domain else ""
    prompt = f"""{"深度分析" if depth == "falcon" else "文献综述"}：{query}{cross_note}

{context}

提供{"深度分析" if depth == "falcon" else "综述"}：机制、证据、靶点、空白{"、跨领域联系" if cross_domain else ""}"""

    try:
        response = litellm.completion(
            model=config.llm_name,
            messages=[{"role": "user", "content": prompt}],
            api_key=config.deepseek_api_key,
            temperature=0.1, max_tokens=2048,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[LLM 调用失败: {e}]"


# ─────────────────────────────────────────────────────────
# 公共接口
# ─────────────────────────────────────────────────────────

def crow_literature_review(
    query: str, config,
    output_file: Optional[Path] = None,
    papers_dir: Optional[Path] = None,
    cross_domain: bool = False,
    enable_citation_traversal: bool = False,
) -> str:
    """Crow Agent：快速文献综述（支持层次化摘要）"""
    mode_str = "跨领域" if cross_domain else "标准"
    print(f"  [Crow-{mode_str}] {query[:65]}...")

    if papers_dir is None:
        papers_dir = Path("papers") / query[:40].replace(" ", "_")

    existing = get_existing_pdfs(papers_dir)
    if len(existing) < 3:
        auto_download_papers(
            queries=[query],
            save_dir=papers_dir,
            max_per_query=getattr(config, 'max_papers_per_query', 5),
            use_europe_pmc=getattr(config, 'enable_europe_pmc', True),
        )
        time.sleep(0.5)

    if enable_citation_traversal and getattr(config, 'enable_citation_traversal', False):
        download_cited_papers(
            source_papers_dir=papers_dir,
            save_dir=papers_dir,
            max_citations=getattr(config, 'max_citation_papers', 5),
        )

    pdf_files = get_existing_pdfs(papers_dir)
    use_hier = getattr(config, 'enable_hierarchical_summary', True)

    if pdf_files:
        print(f"  [Crow → 全文直读{'层次化' if use_hier else ''}] {len(pdf_files)} 篇...")
        review_text = _fulltext_review(
            query, papers_dir, config,
            depth="crow", cross_domain=cross_domain,
            use_hierarchical=use_hier,
        )
        mode = f"PMC全文({'层次化' if use_hier else '直接'}，{len(pdf_files)}篇){'跨领域' if cross_domain else ''}"
    else:
        review_text = _abstract_review(query, config, depth="crow", cross_domain=cross_domain)
        mode = "摘要降级"

    output = f"""文献综述（Crow {'跨领域' if cross_domain else ''}）
查询：{query}
检索模式：{mode}
{'='*60}

{review_text}

{'='*60}
"""
    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(output, encoding="utf-8")
        print(f"  [Crow] 已保存: {output_file.name}")
    return output


def falcon_deep_review(
    query: str, config,
    output_file: Optional[Path] = None,
    papers_dir: Optional[Path] = None,
    cross_domain: bool = False,
    enable_citation_traversal: bool = False,
) -> str:
    """Falcon Agent：深度文献分析（支持层次化摘要）"""
    mode_str = "跨领域" if cross_domain else "标准"
    print(f"  [Falcon-{mode_str}] {query[:65]}...")

    if papers_dir is None:
        papers_dir = Path("papers") / query[:40].replace(" ", "_")

    existing = get_existing_pdfs(papers_dir)
    if len(existing) < 5:
        auto_download_papers(
            queries=[query],
            save_dir=papers_dir,
            max_per_query=min(8, getattr(config, 'max_papers_per_query', 5) + 3),
            use_europe_pmc=getattr(config, 'enable_europe_pmc', True),
        )
        time.sleep(0.5)

    if enable_citation_traversal:
        if getattr(config, 'enable_citation_traversal', False):
            download_cited_papers(
                source_papers_dir=papers_dir,
                save_dir=papers_dir,
                max_citations=getattr(config, 'max_citation_papers', 5),
            )

    pdf_files = get_existing_pdfs(papers_dir)
    use_hier = getattr(config, 'enable_hierarchical_summary', True)

    if pdf_files:
        print(f"  [Falcon → 深度{'层次化' if use_hier else ''}] {len(pdf_files)} 篇...")
        review_text = _fulltext_review(
            query, papers_dir, config,
            depth="falcon", cross_domain=cross_domain,
            use_hierarchical=use_hier,
        )
        mode = f"PMC全文深度({'层次化' if use_hier else '直接'}，{len(pdf_files)}篇){'跨领域' if cross_domain else ''}"
    else:
        review_text = _abstract_review(query, config, depth="falcon", cross_domain=cross_domain)
        mode = "摘要降级"

    output = f"""深度文献分析（Falcon {'跨领域' if cross_domain else ''}）
查询：{query}
检索模式：{mode}
{'='*60}

{review_text}

{'='*60}
"""
    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(output, encoding="utf-8")
        print(f"  [Falcon] 已保存: {output_file.name}")
    return output
