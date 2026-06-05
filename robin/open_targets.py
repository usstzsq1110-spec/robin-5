"""
open_targets.py v4.0 — Open Targets Platform 集成

原版 Robin 明确使用 Open Targets Platform 作为文献检索的前置步骤，
获取疾病相关靶点、遗传证据和可成药性数据。

本模块实现：
  get_disease_targets()    — 获取疾病关联靶点（含证据评分）
  get_target_tractability() — 获取靶点可成药性
  search_disease_efo()     — 通过名称搜索 EFO ID
  format_targets_for_prompt() — 将靶点数据格式化为 LLM 可用的上下文

完全免费，无需 API Key，使用 Open Targets 官方 GraphQL API。
"""

import json
import time
import urllib.request
import urllib.parse
from typing import Optional

OT_API = "https://api.platform.opentargets.org/api/v4/graphql"


def _graphql_query(query: str, variables: dict, timeout: int = 15) -> dict:
    """执行 Open Targets GraphQL 查询"""
    payload = json.dumps({
        "query": query,
        "variables": variables,
    }).encode("utf-8")

    req = urllib.request.Request(
        OT_API,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "RobinLocal/4.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"  [Open Targets API 错误] {e}")
        return {}


def search_disease_efo(disease_name: str) -> Optional[str]:
    """
    通过疾病名称搜索 Open Targets EFO ID。
    用于当 config 中没有预设 EFO ID 时的自动查找。
    """
    query = """
    query searchDisease($q: String!) {
      search(queryString: $q, entityNames: ["disease"]) {
        hits {
          id
          name
          object {
            ... on Disease {
              id
              name
            }
          }
        }
      }
    }
    """
    data = _graphql_query(query, {"q": disease_name})
    hits = data.get("data", {}).get("search", {}).get("hits", [])
    if hits:
        efo_id = hits[0].get("id", "")
        name = hits[0].get("name", "")
        print(f"  [Open Targets] 找到疾病: {name} (EFO: {efo_id})")
        return efo_id
    return None


def get_disease_targets(
    efo_id: str,
    top_n: int = 20,
    min_score: float = 0.1,
) -> list[dict]:
    """
    获取疾病关联靶点列表。

    返回靶点信息包括：
      - 基因符号（TMEM97、CFH 等）
      - 总体关联评分（0-1）
      - 遗传证据评分（对药物重定位最重要）
      - 已知药物数量

    原版 Robin 使用此数据作为 Crow/Falcon 搜索的种子靶点列表。
    """
    query = """
    query getDiseaseTargets($efoId: String!, $size: Int!) {
      disease(efoId: $efoId) {
        name
        associatedTargets(page: {index: 0, size: $size}) {
          count
          rows {
            target {
              id
              approvedSymbol
              approvedName
              biotype
            }
            score
            datatypeScores {
              id
              score
            }
          }
        }
      }
    }
    """
    data = _graphql_query(query, {"efoId": efo_id, "size": top_n})

    disease_data = data.get("data", {}).get("disease", {})
    if not disease_data:
        print(f"  [Open Targets] 未找到疾病数据: {efo_id}")
        return []

    rows = disease_data.get("associatedTargets", {}).get("rows", [])
    targets = []

    for row in rows:
        score = row.get("score", 0)
        if score < min_score:
            continue

        target = row.get("target", {})
        datatype_scores = {
            d["id"]: d["score"]
            for d in row.get("datatypeScores", [])
        }

        targets.append({
            "symbol": target.get("approvedSymbol", ""),
            "name": target.get("approvedName", ""),
            "ensembl_id": target.get("id", ""),
            "biotype": target.get("biotype", ""),
            "overall_score": round(score, 3),
            # 遗传证据最重要（与 AMD GWAS 关联）
            "genetic_score": round(
                datatype_scores.get("genetic_association", 0), 3
            ),
            # 已知药物证据
            "drug_score": round(
                datatype_scores.get("known_drug", 0), 3
            ),
            # 文献证据
            "literature_score": round(
                datatype_scores.get("literature", 0), 3
            ),
        })

    print(f"  [Open Targets] 获取到 {len(targets)} 个关联靶点")
    return targets


def get_target_tractability(ensembl_id: str) -> dict:
    """
    获取靶点的可成药性数据。
    包括：小分子结合口袋、已有探针、临床候选化合物等。
    这是原版 Robin 评估候选可行性的关键数据源。
    """
    query = """
    query getTargetTractability($ensemblId: String!) {
      target(ensemblId: $ensemblId) {
        approvedSymbol
        tractability {
          label
          modality
          value
        }
        knownDrugs {
          count
          rows {
            drug {
              name
              maximumClinicalTrialPhase
            }
            disease {
              name
            }
            mechanismOfAction
          }
        }
      }
    }
    """
    data = _graphql_query(query, {"ensemblId": ensembl_id})
    target_data = data.get("data", {}).get("target", {})

    if not target_data:
        return {}

    tractability = target_data.get("tractability", [])
    small_mol = [t for t in tractability if t.get("modality") == "SM"]
    antibody = [t for t in tractability if t.get("modality") == "AB"]

    known_drugs = target_data.get("knownDrugs", {})
    drug_rows = known_drugs.get("rows", [])[:5]

    return {
        "symbol": target_data.get("approvedSymbol", ""),
        "small_molecule_tractable": any(
            t.get("value") for t in small_mol
        ),
        "antibody_tractable": any(
            t.get("value") for t in antibody
        ),
        "known_drugs_count": known_drugs.get("count", 0),
        "top_drugs": [
            {
                "name": d.get("drug", {}).get("name", ""),
                "max_phase": d.get("drug", {}).get(
                    "maximumClinicalTrialPhase", 0
                ),
                "disease": d.get("disease", {}).get("name", ""),
                "mechanism": d.get("mechanismOfAction", ""),
            }
            for d in drug_rows
        ],
    }


def get_disease_knowledge_context(
    efo_id: str,
    top_n: int = 15,
) -> str:
    """
    核心函数：获取疾病的完整知识上下文，
    用于增强 Stage 1 的假设生成和 Stage 2 的候选生成。

    输出格式化的文本，可直接注入到 LLM 提示词中。
    这是原版 Robin 超越简单文献检索的关键——
    它在搜索前就知道哪些靶点是有据可查的。
    """
    print(f"  [Open Targets] 获取疾病知识图谱...")
    targets = get_disease_targets(efo_id, top_n=top_n)

    if not targets:
        return ""

    # 按遗传证据评分排序（GWAS 关联最可靠）
    genetic_targets = sorted(
        [t for t in targets if t["genetic_score"] > 0],
        key=lambda x: x["genetic_score"],
        reverse=True,
    )[:8]

    # 有已知药物的靶点（药物重定位最有价值）
    druggable_targets = sorted(
        [t for t in targets if t["drug_score"] > 0],
        key=lambda x: x["drug_score"],
        reverse=True,
    )[:5]

    # 格式化为 LLM 可读文本
    lines = [
        "=== Open Targets 疾病靶点知识图谱 ===",
        "",
        "【遗传证据最强的靶点】（GWAS/遗传关联，可信度最高）：",
    ]
    for t in genetic_targets:
        lines.append(
            f"  - {t['symbol']} ({t['name']}): "
            f"遗传评分={t['genetic_score']}, 总分={t['overall_score']}"
        )

    lines += [
        "",
        "【已有药物的靶点】（药物重定位机会）：",
    ]
    for t in druggable_targets:
        lines.append(
            f"  - {t['symbol']} ({t['name']}): "
            f"药物评分={t['drug_score']}"
        )

    lines += [
        "",
        "【含义】：",
        "  遗传证据强的靶点 = 疾病因果性更确定，新药开发风险更低",
        "  已有药物的靶点 = 存在药物重定位机会，可加速临床转化",
        "=== 结束 ===",
    ]

    context = "\n".join(lines)
    print(f"  [Open Targets] 知识图谱生成完成（{len(targets)} 个靶点）")
    return context


def verify_citation_crossref(title: str) -> dict:
    """
    通过 Crossref API 验证论文引用是否真实存在。
    原版 Robin 的 PaperQA2 自动验证引用，
    本函数为手动实现的引用核查工具。
    """
    if not title or len(title) < 10:
        return {"verified": False, "reason": "标题太短"}

    url = (
        "https://api.crossref.org/works"
        f"?query.title={urllib.parse.quote(title[:100])}"
        f"&rows=1"
        f"&select=DOI,title,author,published,is-referenced-by-count"
    )
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "RobinLocal/4.0 (mailto:research@example.com)"
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())

        items = data.get("message", {}).get("items", [])
        if not items:
            return {"verified": False, "reason": "未找到匹配论文"}

        item = items[0]
        actual_title = item.get("title", [""])[0]
        doi = item.get("DOI", "")
        citations = item.get("is-referenced-by-count", 0)

        # 模糊匹配标题（允许部分匹配）
        title_lower = title.lower()
        actual_lower = actual_title.lower()
        overlap = len(set(title_lower.split()) & set(actual_lower.split()))
        match_ratio = overlap / max(len(title_lower.split()), 1)

        if match_ratio > 0.5:
            return {
                "verified": True,
                "doi": doi,
                "actual_title": actual_title,
                "citations": citations,
                "url": f"https://doi.org/{doi}",
            }
        return {
            "verified": False,
            "reason": f"标题匹配度不足 ({match_ratio:.0%})",
        }
    except Exception as e:
        return {"verified": False, "reason": str(e)}
