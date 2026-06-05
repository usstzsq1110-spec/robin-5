# Robin n-run 工具使用说明

两个脚本配合用,**目的是把 Robin 从"一次跑一个结果"变成"多次跑+统计分布"**,
以区分真信号和噪声。

## 文件放哪里

把这两个文件放到 `robin_v5_4\robin_v5_fixed\` 目录下(和 `robin_demo.py` 同级):

```
robin_v5_4\robin_v5_fixed\
├── robin_demo.py              # 你已有的
├── robin\                     # 已有
│   ├── robin.py
│   ├── ranking.py
│   └── prompts.py
├── nrun_wrapper.py            # 新增
└── aggregate_nrun.py          # 新增
```

## 用法

### Step 1: 跑 N 次

```powershell
# 默认 30 次,晚上挂着跑
python nrun_wrapper.py --disease "dry age-related macular degeneration"

# 自定义次数
python nrun_wrapper.py --disease "dry age-related macular degeneration" --n-runs 20

# 中断后恢复(假设之前跑到第 12 次中断,继续从 13 开始)
python nrun_wrapper.py --disease "dry age-related macular degeneration" --n-runs 30 --start-from 13
```

**实际行为**:
- 在当前目录创建 `nrun_results/<疾病>_<时间戳>/` 目录
- 每次运行的输出存到 `run_001/`, `run_002/`, ...
- 每个 run 目录里有:
  - `terminal.log` — 完整终端输出
  - `metadata.json` — 解析过的关键指标(top5, stage1 assay, fallback 触发数)
  - `robin_output_dir.txt` — robin 自己输出目录的路径
  - `crashed.txt`(仅崩溃时) — 错误信息
- 终端只打印阶段性进度,详细输出在 log 文件里

**预估时长**: 单次 ~30 分钟 × N 次。30 次约 15 小时,**晚上挂着跑**最合适。

**Ctrl+C 安全**: 中途按 Ctrl+C 会停在当前运行,已完成的不丢失。下次用 `--start-from` 继续。

### Step 2: 聚合分析

跑完之后:

```powershell
python aggregate_nrun.py --nrun-dir "nrun_results\dry_age-related_macular_degeneration_20260603_080000"
```

(具体目录名看上一步的输出)

**输出**:
- `<nrun-dir>/aggregate_report.md` — 主报告(Markdown)
- `<nrun-dir>/aggregate_report.json` — 原始聚合数据
- 终端打印关键摘要

## 报告里能看到什么

**1. 候选药物频次表**

| 候选药物 | Top5 频次 | Top3 频次 | Top1 频次 | 均分 | 标准差 |
|---|---:|---:|---:|---:|---:|
| LNP023 (Iptacopan) | 18/30 | 12/30 | 5/30 | 0.87 | 0.42 |
| Urolithin A | 14/30 | 6/30 | 1/30 | 0.34 | 0.51 |
| ... | | | | | |

读法:
- **Top5 频次 ≥ 50%** = 系统反复指向的候选,这是真信号
- **Top1 频次高 + 标准差低** = 系统对该药物有稳定的高评价
- 标准差大的候选 = 评分不稳定,可能是单次偶然

**2. 机制类别频次表**

| 机制类别 | Top5 出现 | Top3 出现 | Top1 出现 |
|---|---:|---:|---:|
| complement | 45 | 30 | 12 |
| autophagy_lysosomal | 28 | 15 | 5 |
| ... | | | |

读法:
- 一个机制类别在 Top5 出现 ≥ 0.5 × 5 × n_success 次 = 系统稳定指向该机制
- 例如 30 次成功运行,某机制在 Top5 出现 ≥ 75 次,说明系统强烈偏向该方向
- 类别归类是关键词匹配,见 `aggregate_nrun.py` 顶部的 `MECHANISM_KEYWORDS` 字典,可以根据需要扩展

**3. Stage 1 assay 选择分布**

看系统选 assay 的稳定性。如果总选同一个 assay → Stage 1 是确定性的。
如果分散选 → Stage 1 有真实多样性。

**4. R1 核心机制原始字符串(Top 5)**

看 LLM 输出的机制描述用词频次。

## 关键决策依据(跑完后干嘛)

看完报告后,**根据下面三种情形决定下一步**:

### 情形 A:看到清晰的机制信号
- 某个机制类别 Top5 频次 > 50%
- Top 3 单药物总频次 > 60%

→ **这是 publishable 信号**。下一步:
1. 做 retrospective validation(用旧文献快照能否重发现同样候选)
2. 加 in silico 验证(target 表达、pathway 富集)
3. 选高频次药物做 case study

### 情形 B:机制频次分散
- 没有机制类别超过 30% 频次
- 单药物频次都低于 20%

→ **当前系统是"高方差探索器"**。下一步:
1. 降低温度参数(让生成更收敛)
2. 检查 Stage 1 assay 是否过于开放,导致每次方向不同
3. 增强多样性约束的措辞

### 情形 C:同一药物高频但分数低
- 某药物 Top5 频次 25/30,但均分 < 0
- 说明系统提到但不偏好

→ **该药物是"绕不开的边缘选项"**。手动审视:可能是 prompt 引导太强 / blacklist 缺漏。

## 注意事项

1. **API 频次限制**: `--sleep-between` 默认 10 秒间隔。如果 DeepSeek 触发 rate limit,加大到 30。

2. **磁盘占用**: 30 次运行约 5-10 GB(每次有 papers/ 目录存 PMC 论文)。跑前确保磁盘有空间。

3. **同一疾病多次批量**: 时间戳目录隔离,不会冲突。

4. **不同疾病并行**: 别在同一台机器上同时跑两个疾病的批量(API 配额会冲突)。

5. **机制归类不准** = 改 `MECHANISM_KEYWORDS` 字典,把新看到的药名补进去。这是个迭代过程。

## 我会重点关注什么

跑完看报告时,主要看三件事:

1. **LNP023 / Iptacopan 的 Top1 频次**——如果 ≥ 30%,说明这是系统的稳定 best pick,与 Novartis 真实在做的事一致,是非常强的 retrospective validation 信号。

2. **R1 是不是总产生完美传递序分数(1.4315/0.8763/0.1895)**——`metadata.json` 里能看到每次 R1 的具体分数。如果 80%+ 运行都是这组数字,说明仍有系统性偏好或默认 leak;如果只有 30%-50%,说明这是 LLM 真实判断的特性。

3. **机制覆盖广度**——complement / autophagy / oxidative stress / mitochondrial 这几个 AMD 主要病理方向,有几个能在 Top5 出现 ≥ 20% 频次。覆盖广 = 系统真在探索多方向;覆盖窄 = 系统被某个 prompt 锁定了。

跑出来贴报告。我们看具体数字定下一步。
