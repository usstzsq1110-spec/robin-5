"""
drug_registry.py v5.0 — 动态药物知识库

功能：
  1. 从 Open Targets 动态获取疾病已知药物（替代硬编码黑名单）
  2. 通过 ClinicalTrials.gov 核查候选是否已在该疾病有临床试验
  3. 基于 Open Targets 遗传靶点生成靶点驱动（Target-centric）搜索查询

核心改进：
  v4 硬编码 KNOWN_AMD_CANDIDATES 列表 → v5 自动从数据库获取任意疾病的已知药物
"""

import json
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Optional

OT_API = "https://api.platform.opentargets.org/api/v4/graphql"
CT_API = "https://clinicaltrials.gov/api/v2/studies"


def _graphql_query(query: str, variables: dict, timeout: int = 15) -> dict:
    """执行 Open Targets GraphQL 查询"""
    payload = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request(
        OT_API, data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "RobinLocal/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"  [OT API 错误] {e}")
        return {}


def get_known_drugs_for_disease(
    efo_id: str,
    min_phase: int = 2,
    max_drugs: int = 50,
) -> list[str]:
    """
    从 Open Targets 动态获取疾病已知药物列表。
    Phase >= min_phase 的药物认为是"已知候选"，加入黑名单。

    替代 v4 的硬编码 KNOWN_AMD_CANDIDATES。
    """
    if not efo_id:
        return []

    query = """
    query getDiseaseKnownDrugs($efoId: String!, $size: Int!) {
      disease(efoId: $efoId) {
        name
        knownDrugs(size: $size) {
          count
          rows {
            drug {
              name
              maximumClinicalTrialPhase
              synonyms
            }
            phase
            status
          }
        }
      }
    }
    """
    data = _graphql_query(query, {"efoId": efo_id, "size": max_drugs})
    disease_data = data.get("data", {}).get("disease", {})
    if not disease_data:
        return []

    drug_names = []
    rows = disease_data.get("knownDrugs", {}).get("rows", [])
    for row in rows:
        phase = row.get("phase", 0) or 0
        if phase >= min_phase:
            drug = row.get("drug", {})
            name = drug.get("name", "")
            if name:
                drug_names.append(name)
                # 也加入同义词
                synonyms = drug.get("synonyms", []) or []
                drug_names.extend(synonyms[:2])

    unique_names = list(dict.fromkeys(drug_names))
    print(f"  [药物注册表] 获取到 {len(unique_names)} 个已知 {disease_data.get('name', '')} 候选药物")
    return unique_names


def check_clinical_trials(
    drug_name: str,
    disease_name: str,
    max_results: int = 5,
) -> dict:
    """
    通过 ClinicalTrials.gov API v2 核查候选药物
    是否已在目标疾病有临床试验。

    返回：{"has_trials": bool, "trial_count": int, "phases": list}
    """
    query = f"{drug_name} {disease_name}"
    url = (
        f"{CT_API}?query.term={urllib.parse.quote(query)}"
        f"&pageSize={max_results}"
        f"&fields=protocolSection.identificationModule,"
        f"protocolSection.statusModule.overallStatus,"
        f"protocolSection.designModule.phases"
    )

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "RobinLocal/5.0"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())

        studies = data.get("studies", [])
        if not studies:
            return {"has_trials": False, "trial_count": 0, "phases": []}

        phases = []
        for study in studies:
            phase_list = (
                study.get("protocolSection", {})
                .get("designModule", {})
                .get("phases", [])
            )
            phases.extend(phase_list)

        return {
            "has_trials": True,
            "trial_count": len(studies),
            "phases": list(set(phases)),
        }
    except Exception:
        return {"has_trials": False, "trial_count": 0, "phases": []}


def get_target_centric_queries(
    efo_id: str,
    disease_name: str,
    top_n_targets: int = 5,
) -> list[str]:
    """
    靶点驱动（Target-centric）搜索查询生成。

    流程：
    1. 从 Open Targets 获取遗传证据最强的靶点（如 ABCA1、CFH、TMEM97）
    2. 针对每个靶点，生成"在其他疾病中靶向该靶点的药物"查询
    3. 返回查询列表供 Stage 2 跨领域搜索使用

    这是原版 Robin 发现 Ripasudil 后，
    通过 ABCA1 靶点进行下一轮深挖的核心逻辑。
    """
    if not efo_id:
        return []

    query = """
    query getDiseaseTargets($efoId: String!, $size: Int!) {
      disease(efoId: $efoId) {
        associatedTargets(page: {index: 0, size: $size}) {
          rows {
            target {
              approvedSymbol
              approvedName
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
    data = _graphql_query(query, {"efoId": efo_id, "size": top_n_targets + 5})
    rows = (
        data.get("data", {})
        .get("disease", {})
        .get("associatedTargets", {})
        .get("rows", [])
    )

    # 按遗传证据评分排序
    genetic_targets = []
    for row in rows:
        genetic_score = next(
            (d["score"] for d in row.get("datatypeScores", [])
             if d["id"] == "genetic_association"),
            0
        )
        if genetic_score > 0.1:
            genetic_targets.append({
                "symbol": row["target"]["approvedSymbol"],
                "name": row["target"]["approvedName"],
                "genetic_score": genetic_score,
            })

    genetic_targets.sort(key=lambda x: x["genetic_score"], reverse=True)

    # 生成靶点驱动查询
    target_queries = []
    for t in genetic_targets[:top_n_targets]:
        symbol = t["symbol"]
        name = t["name"]
        # 搜索在其他疾病中靶向该基因的药物
        target_queries.append(
            f"{symbol} inhibitor activator agonist antagonist drug "
            f"approved NOT {disease_name}"
        )
        target_queries.append(
            f"{name} modulator clinical trial repurposing "
            f"mechanism NOT macular NOT retinal"
        )

    print(f"  [靶点驱动] 基于 {len(genetic_targets[:top_n_targets])} 个遗传靶点生成查询")
    return target_queries[:top_n_targets * 2]


def build_novelty_report(
    candidate_name: str,
    disease_name: str,
    known_drugs: list[str],
) -> dict:
    """
    综合评估候选药物的新颖性：
    1. 是否在已知药物黑名单中
    2. 是否已有临床试验
    3. 给出新颖性评级
    """
    # 检查黑名单
    candidate_lower = candidate_name.lower()
    in_blacklist = any(
        known.lower() in candidate_lower or candidate_lower in known.lower()
        for known in known_drugs
    )

    # 检查临床试验
    time.sleep(0.3)
    ct_result = check_clinical_trials(candidate_name, disease_name)

    # 评级
    if in_blacklist or (ct_result["has_trials"] and "PHASE3" in ct_result["phases"]):
        novelty_level = "低（已知候选）"
        novelty_score = 2
    elif ct_result["has_trials"] and ct_result["trial_count"] > 0:
        novelty_level = "中（有早期临床试验）"
        novelty_score = 5
    else:
        novelty_level = "高（未有临床试验）"
        novelty_score = 9

    return {
        "candidate": candidate_name,
        "disease": disease_name,
        "in_known_blacklist": in_blacklist,
        "clinical_trials": ct_result,
        "novelty_level": novelty_level,
        "novelty_score": novelty_score,
    }
