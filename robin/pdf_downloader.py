"""
pdf_downloader.py v4.0
新增：Europe PMC 搜索（改进六）、改进引用提取
"""

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


def search_pmc_ids(query: str, max_results: int = 8) -> list[str]:
    """搜索 NCBI PMC 开放获取文章"""
    search_term = f"{query} AND open access[filter]"
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pmc&term={urllib.parse.quote(search_term)}"
        f"&retmax={max_results}&retmode=json&sort=relevance"
    )
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "RobinLocal/4.0"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        ids = data.get("esearchresult", {}).get("idlist", [])
        print(f"    [NCBI PMC] 找到 {len(ids)} 篇")
        return ids
    except Exception as e:
        print(f"    [NCBI PMC 失败] {e}")
        return []


def search_europe_pmc(query: str, max_results: int = 8) -> list[dict]:
    """
    改进六：Europe PMC 搜索。
    比 NCBI PMC 覆盖更广，包含预印本、专利引用等。
    """
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        f"?query={urllib.parse.quote(query + ' OPEN_ACCESS:y')}"
        f"&resultType=core&pageSize={max_results}"
        f"&format=json&sort=RELEVANCE"
    )
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "RobinLocal/4.0"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        results = data.get("resultList", {}).get("result", [])
        print(f"    [Europe PMC] 找到 {len(results)} 篇")
        return results
    except Exception as e:
        print(f"    [Europe PMC 失败] {e}")
        return []


def download_europe_pmc_fulltext(
    pmcid: str,
    save_path: Path,
    timeout: int = 20,
) -> bool:
    """从 Europe PMC 下载全文 XML"""
    txt_path = save_path.with_suffix(".txt")
    if txt_path.exists() and txt_path.stat().st_size > 500:
        return True

    url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    )
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "RobinLocal/4.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_content = resp.read().decode("utf-8", errors="ignore")

        if "<article" not in xml_content:
            return False

        extracted = _extract_text_from_xml(xml_content)
        full_text = (
            extracted.get("full_text", "")
            if extracted.get("full_text") and len(extracted["full_text"]) > 200
            else xml_content[:50000]
        )
        txt_path.write_text(full_text, encoding="utf-8")
        return True
    except Exception:
        return False


def _extract_text_from_xml(xml_content: str) -> dict:
    """从 PMC XML 中提取结构化文本"""
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return {}

    result = {
        "title": "", "abstract": "", "body": "",
        "full_text": "", "references": [],
    }

    for elem in root.iter("article-title"):
        result["title"] = "".join(elem.itertext()).strip()
        break

    abstract_parts = []
    for elem in root.iter("abstract"):
        abstract_parts.append("".join(elem.itertext()).strip())
    result["abstract"] = "\n".join(abstract_parts)

    body_parts = []
    for elem in root.iter("body"):
        for p in elem.iter("p"):
            text = "".join(p.itertext()).strip()
            if text and len(text) > 20:
                body_parts.append(text)
    result["body"] = "\n\n".join(body_parts)

    refs = []
    for ref in root.iter("ref"):
        title_elem = ref.find(".//article-title")
        if title_elem is not None:
            title = "".join(title_elem.itertext()).strip()
            if title:
                refs.append(title)
    result["references"] = refs

    parts = []
    if result["title"]:
        parts.append(f"Title: {result['title']}\n")
    if result["abstract"]:
        parts.append(f"Abstract:\n{result['abstract']}\n")
    if result["body"]:
        parts.append(f"Full Text:\n{result['body']}")
    result["full_text"] = "\n\n".join(parts)

    return result


def download_pmc_fulltext(pmc_id: str, save_path: Path, timeout: int = 20) -> bool:
    """从 NCBI PMC 下载全文 XML"""
    txt_path = save_path.with_suffix(".txt")
    if txt_path.exists() and txt_path.stat().st_size > 500:
        return True

    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=pmc&id=PMC{pmc_id}&rettype=full&retmode=xml"
    )
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "RobinLocal/4.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_content = resp.read().decode("utf-8", errors="ignore")

        if "<article" not in xml_content and "<pmc-articleset" not in xml_content:
            return False

        extracted = _extract_text_from_xml(xml_content)
        full_text = (
            extracted.get("full_text", "")
            if extracted.get("full_text") and len(extracted["full_text"]) > 200
            else xml_content[:50000]
        )
        txt_path.write_text(full_text, encoding="utf-8")
        return True
    except Exception:
        return False


def auto_download_papers(
    queries: list[str],
    save_dir: Path,
    max_per_query: int = 5,
    total_max: int = 20,
    use_europe_pmc: bool = True,
) -> list[Path]:
    """
    搜索并下载论文全文（NCBI PMC + Europe PMC）。
    改进六：同时使用两个来源，扩大覆盖范围。
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    seen_ids = set()

    for q_idx, query in enumerate(queries):
        if len(downloaded) >= total_max:
            break

        print(f"  [全文下载] 查询 {q_idx+1}/{len(queries)}: {query[:55]}...")

        # NCBI PMC
        pmc_ids = search_pmc_ids(query, max_results=max_per_query + 3)
        time.sleep(0.5)

        downloaded_this_query = 0
        for pmc_id in pmc_ids:
            if pmc_id in seen_ids or downloaded_this_query >= max_per_query:
                continue
            if len(downloaded) >= total_max:
                break

            seen_ids.add(pmc_id)
            save_path = save_dir / f"PMC{pmc_id}.txt"

            if save_path.exists() and save_path.stat().st_size > 500:
                print(f"    [跳过] PMC{pmc_id} 已存在")
                downloaded.append(save_path)
                downloaded_this_query += 1
                continue

            success = download_pmc_fulltext(pmc_id, save_path, timeout=20)
            time.sleep(0.4)

            if success and save_path.exists():
                size_kb = save_path.stat().st_size // 1024
                print(f"    [✓] PMC{pmc_id} 下载成功 ({size_kb}KB)")
                downloaded.append(save_path)
                downloaded_this_query += 1
            else:
                print(f"    [✗] PMC{pmc_id} 不可用")

        # Europe PMC 补充（改进六）
        if use_europe_pmc and downloaded_this_query < max_per_query:
            epmc_results = search_europe_pmc(query, max_results=5)
            time.sleep(0.5)

            for item in epmc_results:
                pmcid = item.get("pmcid", "")
                if not pmcid or pmcid in seen_ids:
                    continue
                if downloaded_this_query >= max_per_query:
                    break

                seen_ids.add(pmcid)
                save_path = save_dir / f"{pmcid}.txt"

                if save_path.exists() and save_path.stat().st_size > 500:
                    downloaded.append(save_path)
                    downloaded_this_query += 1
                    continue

                success = download_europe_pmc_fulltext(pmcid, save_path)
                time.sleep(0.4)

                if success and save_path.exists():
                    size_kb = save_path.stat().st_size // 1024
                    print(f"    [✓] EPMC {pmcid} 下载成功 ({size_kb}KB)")
                    downloaded.append(save_path)
                    downloaded_this_query += 1

    print(f"  [全文下载] 共下载 {len(downloaded)} 篇论文")
    return downloaded


def extract_references_from_txt(txt_path: Path) -> list[str]:
    """从论文全文中提取参考文献标题（多模式匹配）"""
    try:
        content = txt_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    ref_match = re.search(
        r'(?:References|Bibliography|参考文献)\s*\n(.*?)(?:\Z|(?:\n[A-Z][^\n]{0,30}\n))',
        content, re.DOTALL | re.IGNORECASE
    )
    ref_section = ref_match.group(1) if ref_match else content[-3000:]

    titles = []

    # 模式一：数字编号 "1. Title"
    titles.extend(re.findall(
        r'(?:^|\n)\s*\d+[.\)]\s+([A-Z][^\n]{25,120})',
        ref_section
    ))

    # 模式二：方括号 "[1] Title"
    titles.extend(re.findall(
        r'\[\d+\]\s+([A-Z][^\n]{25,120})',
        ref_section
    ))

    # 模式三：XML 解析后的 Title 字段
    titles.extend(re.findall(
        r'Title:\s+([A-Z][^\n]{25,120})',
        content
    )[:5])

    # 模式四：包含医学关键词的长句（兜底）
    if not titles:
        titles.extend(re.findall(
            r'\n([A-Z][a-z].{30,100}(?:degeneration|disease|therapy|'
            r'inhibit|pathway|cells|retinal|macular|AMD|receptor|'
            r'oxidative|lysosomal|autophagy)[^\n]{0,60})',
            ref_section
        )[:8])

    return list(dict.fromkeys([
        t.strip().rstrip('.')
        for t in titles
        if 25 < len(t.strip()) < 150
    ]))[:15]


def download_cited_papers(
    source_papers_dir: Path,
    save_dir: Path,
    max_citations: int = 5,
    total_max: int = 10,
) -> list[Path]:
    """追踪引用链并下载被引论文"""
    all_refs = []
    for txt_file in get_existing_pdfs(source_papers_dir):
        refs = extract_references_from_txt(txt_file)
        all_refs.extend(refs)

    if not all_refs:
        print("  [引用追踪] 未找到参考文献，跳过")
        return []

    unique_refs = list(dict.fromkeys(all_refs))[:max_citations]
    print(f"  [引用追踪] 追踪 {len(unique_refs)} 篇被引论文...")

    return auto_download_papers(
        queries=unique_refs,
        save_dir=save_dir,
        max_per_query=2,
        total_max=total_max,
    )


def get_existing_pdfs(papers_dir: Path) -> list[Path]:
    """返回目录中已有的论文文件"""
    if not papers_dir.exists():
        return []
    files = list(papers_dir.glob("*.txt")) + list(papers_dir.glob("*.pdf"))
    return [f for f in files if f.stat().st_size > 500]
