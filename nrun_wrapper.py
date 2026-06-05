"""
nrun_wrapper.py — Robin v5.3.1 多次运行编排器

用法:
    python nrun_wrapper.py --disease "dry age-related macular degeneration" --n-runs 30
    python nrun_wrapper.py --disease "Alzheimer's disease" --n-runs 30 --start-from 15  # 从第 15 次继续

对每次运行:
  - 创建独立目录 nrun_results/run_NNN/
  - 调用 python robin_demo.py 把 stdout/stderr 全部捕获到 terminal.log
  - 解析 stdout 拿到 robin 自己的输出目录,记录到 robin_output_dir.txt
  - 异常不中断后续运行(crashed.txt 标记失败)

设计目标:
  - 可中断恢复(用 --start-from 继续)
  - 单运行崩溃不影响其他
  - 详细日志便于事后分析

预期运行时间: 单次约 30 分钟 × N。30 次 ≈ 15 小时,建议晚上挂着跑。
"""

import argparse
import datetime
import json
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_robin_output_dir(stdout: str) -> str:
    """从 robin 的 stdout 里提取"输出目录: ..."这一行"""
    m = re.search(r'输出目录:\s*(\S+)', stdout)
    return m.group(1).strip() if m else ""


def parse_top5(stdout: str) -> list[dict]:
    """从 stdout 解析最终 Top 5 候选(早期诊断用)"""
    # 匹配 "  #1 [R1] DrugName (1.4315)" 这种行
    pattern = re.compile(
        r'#(\d+)\s+\[(R[12])\]\s+(.+?)\s+\(([-\d.]+)\)\s*$',
        re.MULTILINE
    )
    # 只在"最终 Top 5"或类似 header 之后的部分匹配
    sections = re.split(r'最终[^\n]*Top 5[^\n]*\n', stdout)
    if len(sections) < 2:
        return []
    relevant = sections[-1][:2000]  # 只看后续 2000 字符
    results = []
    for match in pattern.finditer(relevant):
        rank, round_label, name, score = match.groups()
        results.append({
            "rank": int(rank),
            "round": round_label,
            "name": name.strip(),
            "score": float(score),
        })
        if len(results) >= 5:
            break
    return results


def parse_stage1_assay(stdout: str) -> str:
    """提取 Stage 1 选中的 assay 名"""
    m = re.search(r'Stage 1 完成！最优:\s*(\S+)', stdout)
    return m.group(1) if m else ""


def parse_r1_mechanism(stdout: str) -> str:
    """提取 R1 核心机制描述"""
    m = re.search(r'Round 1 核心机制:\s*([^\n]+)', stdout)
    return m.group(1).strip() if m else ""


def count_fallback_triggers(stdout: str) -> int:
    """计数 fallback 触发次数(批量解析失败)"""
    return stdout.count("[警告] 批量解析失败")


def run_one(
    run_idx: int,
    disease: str,
    nrun_dir: Path,
    robin_demo_path: str,
) -> dict:
    """执行单次运行并返回元数据"""
    run_dir = nrun_dir / f"run_{run_idx:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    terminal_log = run_dir / "terminal.log"
    metadata_file = run_dir / "metadata.json"

    start_ts = datetime.datetime.now()
    print(f"\n{'='*60}")
    print(f"[Run {run_idx:03d}] 开始 @ {start_ts.strftime('%H:%M:%S')}")
    print(f"{'='*60}")

    metadata = {
        "run_idx": run_idx,
        "disease": disease,
        "start": start_ts.isoformat(),
        "status": "running",
    }

    try:
        # Windows 上子进程默认非 UTF-8 stdout,中文会爆 UnicodeEncodeError
        import os
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        # 调用 robin_demo.py,实时输出 + 同时写文件
        proc = subprocess.Popen(
            [sys.executable, robin_demo_path, "--disease", disease],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

        full_stdout = []
        with open(terminal_log, "w", encoding="utf-8") as logf:
            for line in proc.stdout:
                # 实时打印到终端(可选,如果不想看可以注释掉)
                # 简化版:只打印关键阶段
                if any(key in line for key in [
                    "Round 1", "Round 2", "Stage 1 完成", "Stage 2 完成",
                    "完成！Top", "最终 Top 5", "[警告]", "[排名] 弃权",
                    "[去重]", "输出目录", "运行完成"
                ]):
                    print(f"  | {line.rstrip()}")
                logf.write(line)
                logf.flush()
                full_stdout.append(line)

        exit_code = proc.wait()
        stdout_full = "".join(full_stdout)

        end_ts = datetime.datetime.now()
        duration_min = (end_ts - start_ts).total_seconds() / 60

        # 解析关键指标
        robin_output_dir = parse_robin_output_dir(stdout_full)
        top5 = parse_top5(stdout_full)
        stage1_assay = parse_stage1_assay(stdout_full)
        r1_mech = parse_r1_mechanism(stdout_full)
        n_fallback = count_fallback_triggers(stdout_full)

        metadata.update({
            "end": end_ts.isoformat(),
            "duration_min": round(duration_min, 1),
            "exit_code": exit_code,
            "status": "success" if exit_code == 0 else "failed",
            "robin_output_dir": robin_output_dir,
            "top5": top5,
            "stage1_assay": stage1_assay,
            "r1_mechanism_str": r1_mech,
            "n_fallback_triggers": n_fallback,
        })

        # 写 robin 输出目录路径到独立文件(冗余但方便人工检查)
        if robin_output_dir:
            (run_dir / "robin_output_dir.txt").write_text(
                robin_output_dir, encoding="utf-8"
            )

        print(f"\n[Run {run_idx:03d}] 完成: exit={exit_code}, "
              f"用时 {duration_min:.1f} 分钟")
        if top5:
            print(f"  Top 3: {', '.join(c['name'][:30] for c in top5[:3])}")
        if n_fallback > 0:
            print(f"  ⚠️  fallback 触发 {n_fallback} 次")

    except KeyboardInterrupt:
        metadata.update({
            "end": datetime.datetime.now().isoformat(),
            "status": "interrupted",
        })
        print(f"\n[Run {run_idx:03d}] 被用户中断")
        raise
    except Exception as e:
        end_ts = datetime.datetime.now()
        metadata.update({
            "end": end_ts.isoformat(),
            "duration_min": (end_ts - start_ts).total_seconds() / 60,
            "status": "crashed",
            "error": str(e),
        })
        print(f"\n[Run {run_idx:03d}] 异常: {e}")
        (run_dir / "crashed.txt").write_text(
            f"{type(e).__name__}: {e}", encoding="utf-8"
        )

    # 总是写 metadata
    metadata_file.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Robin n-run 编排器")
    parser.add_argument("--disease", required=True, help="目标疾病")
    parser.add_argument("--n-runs", type=int, default=30, help="运行次数(默认 30)")
    parser.add_argument(
        "--output-base", default="nrun_results",
        help="输出根目录(默认 nrun_results)"
    )
    parser.add_argument(
        "--robin-demo", default="robin_demo.py",
        help="robin_demo.py 路径(默认当前目录)"
    )
    parser.add_argument(
        "--start-from", type=int, default=1,
        help="从第 N 次开始(中断后恢复用)"
    )
    parser.add_argument(
        "--sleep-between", type=int, default=10,
        help="每次运行间隔秒数(避免 API 频率限制,默认 10)"
    )
    args = parser.parse_args()

    if not Path(args.robin_demo).exists():
        print(f"错误: 找不到 {args.robin_demo}")
        sys.exit(1)

    # 用疾病名 + 时间戳给本次批量运行命名
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    disease_slug = re.sub(r'[^a-zA-Z0-9]+', '_', args.disease)[:40]
    nrun_dir = Path(args.output_base) / f"{disease_slug}_{timestamp}"

    # 如果是恢复,允许复用已有目录
    if args.start_from > 1:
        # 找最近一个匹配 disease 的目录
        existing = sorted(Path(args.output_base).glob(f"{disease_slug}_*"))
        if existing:
            nrun_dir = existing[-1]
            print(f"恢复模式: 复用目录 {nrun_dir}")

    nrun_dir.mkdir(parents=True, exist_ok=True)

    # 主配置记录
    config_file = nrun_dir / "nrun_config.json"
    if not config_file.exists():
        config_file.write_text(json.dumps({
            "disease": args.disease,
            "n_runs": args.n_runs,
            "started_at": datetime.datetime.now().isoformat(),
            "robin_demo": str(Path(args.robin_demo).absolute()),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"批量运行目录: {nrun_dir.absolute()}")
    print(f"疾病: {args.disease}")
    print(f"总运行次数: {args.n_runs}, 从 #{args.start_from} 开始")
    print(f"预估总耗时: {(args.n_runs - args.start_from + 1) * 30 / 60:.1f} 小时")
    print()

    all_metadata = []
    overall_start = datetime.datetime.now()

    try:
        for i in range(args.start_from, args.n_runs + 1):
            meta = run_one(
                run_idx=i,
                disease=args.disease,
                nrun_dir=nrun_dir,
                robin_demo_path=args.robin_demo,
            )
            all_metadata.append(meta)

            # 间隔(最后一次不需要)
            if i < args.n_runs:
                time.sleep(args.sleep_between)
    except KeyboardInterrupt:
        print("\n\n用户中断。已完成的运行结果保留在:")
        print(f"  {nrun_dir.absolute()}")
        print(f"恢复运行: python nrun_wrapper.py --disease \"{args.disease}\" "
              f"--n-runs {args.n_runs} --start-from {len(all_metadata) + 1}")
        sys.exit(0)

    # 最终汇总
    overall_end = datetime.datetime.now()
    total_min = (overall_end - overall_start).total_seconds() / 60

    summary = {
        "total_runs": len(all_metadata),
        "succeeded": sum(1 for m in all_metadata if m["status"] == "success"),
        "failed": sum(1 for m in all_metadata if m["status"] in ("failed", "crashed")),
        "total_duration_min": round(total_min, 1),
        "fallback_trigger_runs": sum(
            1 for m in all_metadata if m.get("n_fallback_triggers", 0) > 0
        ),
    }
    (nrun_dir / "nrun_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"全部 {args.n_runs} 次运行完成")
    print(f"{'='*60}")
    print(f"成功: {summary['succeeded']}, 失败: {summary['failed']}")
    print(f"总耗时: {total_min:.1f} 分钟 ({total_min/60:.1f} 小时)")
    print(f"\n下一步: python aggregate_nrun.py --nrun-dir \"{nrun_dir}\"")


if __name__ == "__main__":
    main()
