"""
ranking.py v5.2 — 修复版

Bug 修复（相对 v5.1）：
  [BUG-3] Pairwise 排名始终默认 idx_a 获胜
    - 原因：JSON 解析失败时 winner_idx 硬编码为 idx_a，
            且 A/B fallback 逻辑依赖字母位置（无效）
    - 修复：① 解析 Winner 字段时支持大小写不敏感键名
            ② Winner 判断改为字符串匹配（A/B/候选名），
               不再依赖易出错的 ID 数字提取
            ③ fallback 用明确的正则模式匹配 "B wins" 语义
            ④ 添加 debug 日志，便于排查后续问题

参考：robin/assays.py 和 robin/candidates.py 中的排名逻辑
"""

import json
import logging
import math
import random
import re
import time
from pathlib import Path
from typing import Optional

import litellm

logger = logging.getLogger(__name__)

# Robin 原版常量
GAME_REQUIREMENT = 2  # 每个候选至少参与的比较次数


def uniformly_random_pairs(n_hypotheses: int) -> list[tuple[int, int]]:
    """
    生成均匀随机的成对比较列表。
    直接参考 Robin 原版的 uniformly_random_pairs() 逻辑。
    """
    if n_hypotheses < 2:
        return []

    all_pairs = [
        (i, j)
        for i in range(n_hypotheses)
        for j in range(i + 1, n_hypotheses)
    ]

    min_comparisons = math.ceil(n_hypotheses * GAME_REQUIREMENT / 2)
    n_comparisons = max(min_comparisons, min(len(all_pairs), n_hypotheses * 2))

    if n_comparisons >= len(all_pairs):
        random.shuffle(all_pairs)
        return all_pairs

    selected = random.sample(all_pairs, n_comparisons)
    return selected


def _parse_ranking_json(response_text: str) -> Optional[dict]:
    """
    解析 LLM 的 JSON 排名输出。
    支持多种常见格式：
      - 标准 JSON 对象
      - Markdown 代码块包裹的 JSON
      - 键名大小写不一致的 JSON（统一转换）
    """
    # 清理 markdown 代码块
    clean = re.sub(r'```(?:json)?', '', response_text).strip().strip('`').strip()

    def _normalize_keys(d: dict) -> dict:
        """将所有顶层键统一为首字母大写，处理大小写不一致问题"""
        normalized = {}
        for k, v in d.items():
            # 尝试标准化：Analysis/Reasoning/Winner/Loser
            lower_k = k.lower()
            if lower_k == "analysis":
                normalized["Analysis"] = v
            elif lower_k == "reasoning":
                normalized["Reasoning"] = v
            elif lower_k == "winner":
                normalized["Winner"] = v
            elif lower_k == "loser":
                normalized["Loser"] = v
            else:
                normalized[k] = v
        return normalized

    try:
        data = json.loads(clean)
        if isinstance(data, dict):
            return _normalize_keys(data)
    except json.JSONDecodeError:
        pass

    # 尝试提取 JSON 对象子串
    match = re.search(r'\{.*\}', clean, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, dict):
                return _normalize_keys(data)
        except json.JSONDecodeError:
            pass

    return None


def _determine_winner(
    parsed: Optional[dict],
    response_text: str,
    idx_a: int,
    idx_b: int,
    name_a: str,
    name_b: str,
) -> Optional[int]:
    """
    从解析结果或原始文本中可靠地确定获胜者索引。

    策略（优先级从高到低）：
      1. parsed["Winner"] 字段：匹配 "A"/"B" 或候选名关键词
      2. 原始文本正则：匹配明确的 "winner: A/B"、"candidate A/B is better" 等语义
      3. 返回 None 表示无法判断（调用方应弃权该比较）

    v5.3 改动：默认不再返回 idx_a,避免系统性偏向第一个候选。
    返回 None 时,主循环应跳过该对,不计入 games_data。
    """
    # ─── 优先级 1: 从解析的 JSON 中读取 Winner 字段 ───
    if parsed:
        winner_raw = str(parsed.get("Winner", "")).strip()
        if winner_raw:
            winner_upper = winner_raw.upper()
            name_a_keyword = name_a.split()[0].upper() if name_a else ""
            name_b_keyword = name_b.split()[0].upper() if name_b else ""

            # 明确以 "B" 开头,或包含候选 B 的名字关键词
            if (winner_upper.startswith("B")
                    or winner_upper == "CANDIDATE B"
                    or (name_b_keyword and name_b_keyword in winner_upper
                        and name_b_keyword not in name_a.upper())):
                logger.debug(f"  Winner=B (parsed field): {winner_raw!r}")
                return idx_b

            # 明确以 "A" 开头,或包含候选 A 的名字关键词
            if (winner_upper.startswith("A")
                    or winner_upper == "CANDIDATE A"
                    or (name_a_keyword and name_a_keyword in winner_upper
                        and name_a_keyword not in name_b.upper())):
                logger.debug(f"  Winner=A (parsed field): {winner_raw!r}")
                return idx_a

    # ─── 优先级 2: 在原始文本中寻找明确语义 ───
    text_upper = response_text.upper()

    b_wins_patterns = [
        r'["\']?WINNER["\']?\s*[:=]\s*["\']?B\b',
        r'\bCANDIDATE\s+B\b.{0,30}\b(?:BETTER|SUPERIOR|PREFERRED|WINS|STRONGER)\b',
        r'\b(?:BETTER|SUPERIOR|PREFERRED|WINS|STRONGER)\b.{0,30}\bCANDIDATE\s+B\b',
        r'\bB\b\s+(?:IS\s+)?(?:THE\s+)?(?:CLEAR\s+)?(?:BETTER|WINNER|SUPERIOR)',
        r'\bCANDIDATE\s+B\b.{0,60}\b(?:MORE\s+COMPELLING|MORE\s+TRANSLATABLE|MORE\s+RELEVANT|STRONGER\s+RATIONALE)\b',
    ]
    for pattern in b_wins_patterns:
        if re.search(pattern, text_upper):
            logger.debug(f"  Winner=B (text pattern): {pattern}")
            return idx_b

    # ─── 新增 (v5.3): A 的对称正向匹配 ───
    a_wins_patterns = [
        r'["\']?WINNER["\']?\s*[:=]\s*["\']?A\b',
        r'\bCANDIDATE\s+A\b.{0,30}\b(?:BETTER|SUPERIOR|PREFERRED|WINS|STRONGER)\b',
        r'\b(?:BETTER|SUPERIOR|PREFERRED|WINS|STRONGER)\b.{0,30}\bCANDIDATE\s+A\b',
        r'\bA\b\s+(?:IS\s+)?(?:THE\s+)?(?:CLEAR\s+)?(?:BETTER|WINNER|SUPERIOR)',
        r'\bCANDIDATE\s+A\b.{0,60}\b(?:MORE\s+COMPELLING|MORE\s+TRANSLATABLE|MORE\s+RELEVANT|STRONGER\s+RATIONALE)\b',
    ]
    for pattern in a_wins_patterns:
        if re.search(pattern, text_upper):
            logger.debug(f"  Winner=A (text pattern): {pattern}")
            return idx_a

    # ─── 优先级 3: 真正无法判断 → 返回 None ───
    logger.warning(
        f"  Winner=UNDETERMINED for ({idx_a}v{idx_b}), 返回 None 让主循环弃权"
    )
    return None


def run_pairwise_comparisons(
    hypotheses: list[dict],
    disease_name: str,
    config,
    ranking_system_prompt: str,
    ranking_prompt_format: str,
    hypothesis_type: str = "candidate",
) -> tuple[list[dict], list[dict]]:
    """
    核心排名函数：使用 Robin 原版的完整排名流程。

    v5.2 修复：
      - 胜者判断改为 A/B 字符串匹配，不再依赖数字 ID 提取
      - Analysis/Reasoning 支持大小写不敏感键名
      - 添加 debug 日志
    """
    n = len(hypotheses)
    if n < 2:
        for h in hypotheses:
            h["strength_score"] = 1.0
            h["wins"] = 0
        return hypotheses, []

    pairs = uniformly_random_pairs(n_hypotheses=n)
    print(f"  [排名] {n} 个{'候选' if hypothesis_type == 'candidate' else '方案'}，"
          f"进行 {len(pairs)} 次比较（均匀随机采样）...")

    games_data = []
    comparison_records = []
    parse_failures = 0

    for orig_idx_a, orig_idx_b in pairs:
        # ─── v5.3 新增: A/B 位置随机化,缓解 LLM 位置偏见 ───
        swap = random.random() < 0.5
        if swap:
            present_a_idx, present_b_idx = orig_idx_b, orig_idx_a
        else:
            present_a_idx, present_b_idx = orig_idx_a, orig_idx_b

        hyp_a = hypotheses[present_a_idx]
        hyp_b = hypotheses[present_b_idx]
        name_a = hyp_a.get("candidate_name") or hyp_a["name"]
        name_b = hyp_b.get("candidate_name") or hyp_b["name"]

        # 构造排名提示词
        prompt = (
            f"**Candidate A** (Name: {name_a}):\n"
            f"{hyp_a['content'][:800]}\n\n"
            f"**Candidate B** (Name: {name_b}):\n"
            f"{hyp_b['content'][:800]}\n\n"
            f"{ranking_prompt_format}\n\n"
            f"IMPORTANT: In the Winner field, respond with exactly 'A' or 'B' only."
        )

        # ─── v5.3 改动: 重试加强(最多 3 次尝试) ───
        response_text = ""
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                response = litellm.completion(
                    model=config.llm_name,
                    messages=[
                        {"role": "system", "content": ranking_system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    api_key=config.deepseek_api_key,
                    temperature=0,
                    max_tokens=4096,
                )
                response_text = response.choices[0].message.content.strip()
                if response_text:
                    if attempt > 0:
                        logger.info(
                            f"  [排名] 重试 {attempt} 成功 ({orig_idx_a}v{orig_idx_b})"
                        )
                    break
                # 空响应,继续重试
                logger.warning(
                    f"  [排名] 空响应 ({orig_idx_a}v{orig_idx_b}), "
                    f"重试 {attempt+1}/{max_attempts-1}..."
                )
                time.sleep(1.0 * (attempt + 1))
            except Exception as e:
                logger.warning(
                    f"  排名 LLM 调用失败 ({orig_idx_a}v{orig_idx_b}) "
                    f"第 {attempt+1} 次: {e}"
                )
                time.sleep(1.0 * (attempt + 1))

        logger.debug(
            f"  [排名 LLM 响应 {orig_idx_a}v{orig_idx_b}]: {response_text[:200]!r}"
        )

        # ─── 解析 ───
        parsed = _parse_ranking_json(response_text) if response_text else None
        if parsed is None and response_text:
            parse_failures += 1
            logger.warning(
                f"  [排名] JSON 解析失败 ({orig_idx_a}v{orig_idx_b}), "
                f"原始响应: {response_text[:150]!r}"
            )

        # ─── 判定 ───
        # 注意: 传入的是 present_a_idx / present_b_idx (实际呈现位置对应的索引)
        # 返回的 winner_idx 已经是 hypotheses 数组里的真实索引,无需"反向 swap"
        winner_idx = _determine_winner(
            parsed, response_text, present_a_idx, present_b_idx, name_a, name_b
        )

        # ─── v5.3 新增: 处理弃权 ───
        if winner_idx is None:
            logger.warning(
                f"  [排名] 弃权 ({orig_idx_a}v{orig_idx_b}) "
                f"— 不计入 games_data, 让 choix 用其他比较推断"
            )
            comparison_records.append({
                "hypothesis_a": hypotheses[orig_idx_a]["name"],
                "hypothesis_b": hypotheses[orig_idx_b]["name"],
                "winner": None,
                "winner_id": None,
                "status": "abstained",
                "swapped": swap,
                "analysis": "",
                "reasoning": "",
            })
            time.sleep(0.3)
            continue

        loser_idx = present_b_idx if winner_idx == present_a_idx else present_a_idx

        # 提取 Analysis / Reasoning
        analysis_text = parsed.get("Analysis", "") if parsed else ""
        reasoning_text = parsed.get("Reasoning", "") if parsed else ""

        games_data.append((winner_idx, loser_idx))
        comparison_records.append({
            "hypothesis_a": hypotheses[orig_idx_a]["name"],
            "hypothesis_b": hypotheses[orig_idx_b]["name"],
            "winner": hypotheses[winner_idx]["name"],
            "winner_id": winner_idx,
            "status": "ok",
            "swapped": swap,
            "analysis": analysis_text,
            "reasoning": reasoning_text,
        })

        time.sleep(0.3)

    # ─── v5.3 新增: 如果所有比较都弃权,无法运行 choix ───
    abstained = sum(1 for r in comparison_records if r.get("status") == "abstained")
    if abstained > 0:
        logger.warning(
            f"  [排名] {abstained}/{len(pairs)} 次比较弃权 (LLM 响应无法判定胜者)"
        )
    if not games_data:
        logger.error(
            f"  [排名] 所有 {len(pairs)} 次比较均弃权,无法运行 choix。"
            f"返回均匀分数,排名将退化为生成顺序。"
        )
        for h in hypotheses:
            h["strength_score"] = 0.0
            h["wins"] = 0
        return hypotheses, comparison_records

    if parse_failures > 0:
        logger.warning(
            f"  [排名] {parse_failures}/{len(pairs)} 次比较 JSON 解析失败，"
            f"已使用文本匹配 fallback。建议检查 LLM 响应格式。"
        )

    # choix.ilsr_pairwise() 计算最终排名
    try:
        import choix
        params = choix.ilsr_pairwise(n, games_data, alpha=0.1)
        logger.info(f"choix.ilsr_pairwise 完成，参数: {params}")
    except ImportError:
        logger.warning("choix 未安装，回退到胜场计数。请运行: pip install choix")
        wins = {i: 0 for i in range(n)}
        for w, _ in games_data:
            wins[w] += 1
        params = [wins[i] / max(len(pairs), 1) for i in range(n)]
    except Exception as e:
        logger.error(f"choix.ilsr_pairwise 失败: {e}，回退到胜场计数")
        wins = {i: 0 for i in range(n)}
        for w, _ in games_data:
            wins[w] += 1
        params = [wins[i] / max(len(pairs), 1) for i in range(n)]

    for i, h in enumerate(hypotheses):
        h["strength_score"] = float(params[i]) if i < len(params) else 0.0
        h["wins"] = sum(1 for w, _ in games_data if w == i)

    ranked = sorted(hypotheses, key=lambda x: x["strength_score"], reverse=True)
    return ranked, comparison_records
