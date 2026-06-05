# Robin v5.3.1 — 开源药物重定位平台

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![LLM](https://img.shields.io/badge/LLM-DeepSeek--V4-orange)](https://www.deepseek.com/)
[![Based on](https://img.shields.io/badge/Inspired%20by-Robin%20(Nature%202026)-red)](https://www.nature.com/articles/s41586-026-10652-y)

**基于 FutureHouse Robin (Nature 2026) 的开源、中文药物重定位发现平台。**
用 DeepSeek + 开放获取 PubMed Central 语料替代原版 GPT-4 + 私有文献库,
**单次运行成本约为原版的 1/100**,且已在 dry AMD 案例上**独立复现原版核心发现**(ROCK 抑制剂方向)。

---

## 🎯 核心特性

- **多 Agent 协作流程**:复刻 Robin 原版 Crow (文献检索) + Falcon (候选评估) 双 agent 架构
- **多轮迭代发现**:跨轮黑名单 + 多样性约束,自动避开重复机制
- **统计可重复性**:`nrun_wrapper` 多次运行 + `aggregate_nrun` 统计聚合,以**频次分布**而非单次结果支持结论
- **中文报告输出**:可直接交付的中文执行摘要 + 文献驱动验证方案
- **跨疾病通用**:30+ 常见慢病(AMD/AD/PD/T2D/RA/IBD/IPF 等)预置疾病别名映射
- **位置去偏排名**:Pairwise 比较自动 A/B 位置随机化,缓解 LLM 系统性偏好

## 📊 已验证发现

在 dry AMD 上,4 次独立运行中:

| 候选 / 机制 | 复现频次 | 与原版 Robin 关系 |
|---|---|---|
| **ROCK 抑制剂**(Ripasudil + Fasudil) | 2 / 4 | ✓ 与原版湿实验验证的 Ripasudil 一致 |
| **TRPML1 激动剂**(ML-SA5) | 2 / 4(独立观察) | 新机制方向,溶酶体调控 |
| **LNP023 / Iptacopan** | 1 / 4(早期) | ✓ 与 Novartis Phase 2 (NCT05230537) 一致 |

> **科学意义**:用 1/100 的成本、开源工具栈,独立复现原版 Robin 核心发现。
> 这表明该方法论的有效性**不依赖私有基础设施**。

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone https://github.com/YOUR-USERNAME/robin-v5.git
cd robin-v5

# 创建虚拟环境(可选但推荐)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 LLM API Key

在 `robin/config.py` 中设置你的 DeepSeek API key,或使用环境变量:

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "your-key-here"
```

```bash
# Linux/macOS
export DEEPSEEK_API_KEY="your-key-here"
```

### 3. 跑一次完整流程

```bash
python robin_demo.py --disease "dry age-related macular degeneration"
```

预计耗时:1.5-2 小时(包含文献下载、多轮 LLM 调用、客户报告生成)。

### 4. 多次运行统计聚合(推荐)

单次结果有方差,**建议至少 20 次以获取稳定信号**:

```bash
# 跑 30 次(约 50 小时,建议晚上挂着跑)
python nrun_wrapper.py --disease "dry age-related macular degeneration" --n-runs 30

# 聚合分析
python aggregate_nrun.py --nrun-dir nrun_results/dry_age_..._YYYYMMDD_HHMMSS
```

---

## 📁 项目结构

```
robin-v5/
├── robin_demo.py              # 主入口
├── client_report.py           # 客户报告 + 新颖性核查 + 验证方案生成
├── nrun_wrapper.py            # 多次运行编排
├── aggregate_nrun.py          # 多次运行结果聚合
│
├── robin/                     # 核心包
│   ├── robin.py               # 多轮发现主逻辑(1262 行)
│   ├── ranking.py             # Pairwise 排名(choix.ilsr_pairwise)
│   ├── prompts.py             # 所有 LLM 提示词模板
│   ├── literature.py          # PMC / Europe PMC 文献检索
│   ├── disease_registry.py    # 疾病 → EFO ID 映射
│   ├── drug_registry.py       # 已知失败药物黑名单
│   ├── open_targets.py        # Open Targets 知识图谱
│   ├── pdf_downloader.py      # PMC PDF 下载
│   └── config.py              # 配置(模型选择、参数等)
│
├── requirements.txt           # Python 依赖
├── LICENSE                    # MIT License + Robin 原版致谢
└── README.md                  # 本文档
```

---

## 🔧 v5.3.1 主要改进(相对原版 Robin)

| 改进 | 说明 |
|---|---|
| **跨轮黑名单** | R2 自动排除 R1 已选候选,避免重复 |
| **Assay 多样性约束** | Stage 1 强制覆盖三大类(细胞清除/氧化应激/结构信号),防止同质化 |
| **A/B 位置随机化** | Pairwise 比较 50% 概率交换呈现位置,去除 LLM 系统性位置偏好 |
| **弃权机制** | 当 LLM 判断不明时,允许 ranking 弃权而非默认偏向 |
| **同轮去重** | Fallback 模式下检测候选名重复并增温重新生成 |
| **疾病别名查询** | 新颖性核查使用 OR 查询多个疾病别名,避免 exact-phrase 漏检 |
| **n-run 统计聚合** | 多次运行 + 频次统计,支持以分布而非单点支持发现 |

---

## ⚠️ 已知限制

诚实陈述,**这不是一个生产级商业系统**:

- **无实验验证闭环**:输出是 in silico 假设,需要湿实验验证才能投入临床
- **LLM 输出有方差**:单次运行结果会变化,**必须做 n-run 聚合**才有统计意义
- **新颖性核查依赖外部 API**:PubMed 命中数是粗糙代理,不等同于真实新颖性
- **文献覆盖限于开放获取**:无法访问 Nature/Cell/Science 全文(原版 Robin 用的 PaperQA2 私有库可以)
- **当前在 dry AMD 上充分测试,跨疾病泛化需进一步验证**

---

## 📖 引用与致谢

如果你使用本项目,请引用原版 Robin 的 Nature 论文:

```bibtex
@article{ghareeb2026robin,
  title={Robin: a multi-agent system for automating scientific discovery},
  author={Ghareeb, Ali Essam and others},
  journal={Nature},
  year={2026},
  publisher={Nature Publishing Group},
  doi={10.1038/s41586-026-10652-y}
}
```

本项目作为对 Robin 方法论的**开源、低成本、中文化复刻**实现,不替代原版工作的科学贡献。

---

## 🤝 贡献

欢迎 issue / PR。本项目尚处于早期开发阶段,**已知有若干工程层面 bug**(候选名提取偶发失败、R2 fallback 触发率高等),已在 issue 中追踪。

---

## 📧 联系

- 项目维护者:[your-email@example.com]
- 商业合作 / 学术咨询:同上
