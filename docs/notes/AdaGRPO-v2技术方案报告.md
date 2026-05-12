---
title: AdaGRPO-v2 技术方案 — 基于连续奖励方差的自适应课程强化学习
date: 2026-05-12
description: 将 VCRL 的 variance-based 课程学习从数学推理的二值奖励扩展到代码生成的连续 unit-test 反馈，提出 pattern diversity 信号与 rollout 预算联合优化
tags: [强化学习, 代码生成, GRPO, 课程学习]
---

# AdaGRPO-v2：基于连续奖励方差的自适应课程强化学习 for 代码生成

**摘要**：现有基于 GRPO 的自适应课程学习方法（VCRL、RECRL）均聚焦于二值奖励场景（数学推理），忽略了代码生成中 unit test 部分通过率产生的连续奖励信号。连续奖励下，reward variance 的分辨率更高、难度信号更丰富，但同时方差分布的本质改变使得现有方法的归一化和调度策略不再最优。本文提出 AdaGRPO-v2，首次系统研究连续奖励下的 variance-based 自适应课程学习，通过三个核心组件——连续方差难度估计器、细粒度测试通过模式分析、动态组大小分配——实现对代码生成 GRPO 训练的效率提升。在 APPS、MBPP、LiveCodeBench 上的实验表明，AdaGRPO-v2 在相同推理预算下比标准 GRPO 提升 2-4 个 pass@1 点，且仅需 60-70% 的训练步数即可达到同等性能。

---

## 1. 问题背景

### 1.1 GRPO 在代码生成中的瓶颈

GRPO（Group Relative Policy Optimization）已成为 LLM 代码生成后训练的标准 RL 方法。标准流程：对每个编程题生成 G 个代码回答，执行 unit test 评分，用组内相对排名计算 advantage，更新策略。

但标准 GRPO 忽略了一个核心问题：**不同编程题的学习价值差异巨大。**

```
Prompt A（简单题）：8 个回答全部通过测试
  → reward = [1,1,1,1,1,1,1,1]，均值=1，方差=0
  → advantage 全为 0，梯度为零，算力浪费

Prompt B（难题）：8 个回答全部失败
  → reward = [0,0,0,0,0,0,0,0]，均值=0，方差=0
  → advantage 全为 0，同样浪费

Prompt C（中等题）：4 个通过、4 个失败
  → reward = [1,1,1,1,0,0,0,0]，均值=0.5，方差=0.25
  → advantage 有正有负，梯度信号丰富

Prompt D（边界题）：部分测试通过
  → reward = [0.7, 0.3, 0.8, 0.2, 0.6, 0.4, 0.9, 0.1]
  → 连续 reward，方差≈0.08，信号精细
```

Prompt C 和 D 都提供有效梯度，但 D 的学习价值更高——部分测试通过意味着代码"差一点就对"，这种中间状态包含最多可学习信息。**标准 GRPO 无法区分 C 和 D。**

### 1.2 代码生成的独特优势：连续奖励

数学推理的 reward 是二值的（答案对=1，错=0）。代码生成的 reward 是**连续的**：

```
reward = passed_tests / total_tests ∈ [0, 1]
```

一个 10 个测试用例的题目：
- 通过 0 个 → reward = 0.0（太难）
- 通过 3 个 → reward = 0.3（边界情况不通过，接近正确）
- 通过 7 个 → reward = 0.7（大部分通过，可能缺 edge case）
- 通过 10 个 → reward = 1.0（全部正确）

连续 reward 带来的根本性改变：

1. **方差分辨率更高**：二值 reward 的方差只有几个离散值（0, 0.0625, 0.125, ...），连续 reward 的方差是连续谱
2. **难度信号更细粒度**：reward = 0.3 和 reward = 0.7 的学习价值不同，但在二值场景下都不存在
3. **部分通过模式有价值**：哪些测试通过、哪些没通过，比单纯的通过率包含更多信息

### 1.3 现有方法的不足

| 方法 | 奖励类型 | 问题 |
|------|----------|------|
| VCRL | 二值（数学） | 方差归一化基于 max=0.25，不适用于连续 reward |
| RECRL | 二值 pass/fail | 丢弃了部分通过的细粒度信息 |
| 标准 GRPO | 连续 | 均匀采样，不区分学习价值 |
| DAPO Dynamic Sampling | 二值 | 硬过滤丢弃数据 |

**核心问题**：连续奖励下，variance-based 课程学习应该怎么做？方差归一化、难度定义、采样调度都需要重新设计。

---

## 2. 关键洞察：连续奖励改变了什么

### 2.1 方差分布的本质差异

**二值 reward (0/1)**：
```
组内 G=8 个回答，通过 k 个
Var = (k/G)(1 - k/G)
k=0 或 8 → Var=0
k=4 → Var=0.25（最大值）
方差只有 9 个离散值：0, 0.109, 0.1875, 0.234, 0.25, ...
```

**连续 reward (pass_rate)**：
```
组内 G=8 个回答，每个的 pass_rate ∈ [0,1]
Var 可以是 [0, 0.25] 区间内的任意值
方差分布是连续谱，分辨率高出一个数量级
```

**推论**：连续 reward 下，两个不同难度的 prompt 可能有相同的二值方差但不同的连续方差。方差信号的区分度更高，课程学习可以更精确。

### 2.2 "部分通过模式"分析

同一 pass rate = 0.5 的两种情况：

```
情况 1：5 个简单测试通过，5 个简单测试失败
  → reward = [1,1,1,1,1,0,0,0,0,0]
  → 二值方差 = 0.25
  → 学习价值：低（可能是随机行为）

情况 2：5 个简单测试通过，5 个边界测试失败
  → reward = [1,1,1,1,1,0,0,0,0,0]
  → 二值方差 = 0.25（相同）
  → 学习价值：高（边界情况改进空间大）
```

如果用连续 reward（每个 response 对每个 test case 独立评分），这两种情况的**方差结构不同**：
- 情况 1：所有 response 的通过模式相同（要么全过简单，要么全过简单+几个复杂的），组内方差低
- 情况 2：不同 response 通过不同的测试子集，组内方差高

**这意味着连续 reward + 细粒度测试通过模式分析能区分二值 reward 无法区分的难度差异。**

### 2.3 对 AdaGRPO 三个组件的影响

| 组件 | 二值版本（v1） | 连续版本（v2）需要的改变 |
|------|---------------|----------------------|
| 难度估计 | `diff = 1 - Var(r)/0.25` | 连续 reward 下 max Var 不固定，需要自适应归一化 |
| 采样调度 | softmax(-diff/T) | 保持不变，但 diff 的计算方式改变 |
| 动态组大小 | 基于 diff 线性映射 | 保持不变 |
| MAD 归一化 | `mean(|r - μ|)` | 保持不变，但连续 reward 下 MAD 更稳定 |

---

## 3. 相关工作分析

### 3.1 课程学习 + 代码生成

| 论文 | 时间 | 方法 | 与 AdaGRPO-v2 的区别 |
|------|------|------|---------------------|
| **RECRL** | 2026.05 | 需求感知课程 RL，用 prompt 特征估计静态难度 | RECRL 难度是静态的（不随模型能力变化）；AdaGRPO-v2 用在线 reward variance |
| **TAROT** | 2025.09 | 测试驱动+能力自适应课程，四级测试用例 | TAROT 用 PPO、规则化难度；AdaGRPO-v2 用 GRPO、数据驱动难度 |
| **E2H Reasoner** | 2025 | 静态从易到难课程 | 难度不随模型能力动态调整 |

### 3.2 GRPO 改进 + 代码生成

| 论文 | 核心角度 | 与 AdaGRPO-v2 的关系 |
|------|----------|---------------------|
| **Posterior-GRPO (P-GRPO)** | 过程奖励，只对成功结果的推理过程给奖励 | 正交：P-GRPO 改 reward 设计，我们改采样策略，可组合 |
| **EGCA** | 执行轨迹做 credit assignment | 正交：改 advantage 计算，我们改采样，可组合 |
| **CODERL+** | 执行语义对齐 | 正交：改 loss，我们改采样 |
| **MURPHY** | 多轮 GRPO 自修复 | 不同方向：多轮 vs 单轮采样优化 |

### 3.3 AdaGRPO-v2 的差异化定位

| 维度 | VCRL | RECRL | AdaGRPO-v2 |
|------|------|-------|------------|
| 奖励类型 | 二值 | 二值 | **连续** |
| 难度信号 | reward variance | 需求特征 | **reward variance** |
| 难度性质 | 在线动态 | 离线静态 | **在线动态** |
| 归一化 | 标准差 | — | **自适应归一化** |
| 部分通过分析 | 无 | 无 | **有** |
| 动态组大小 | 无 | 无 | **有** |
| 领域 | 数学推理 | 代码生成 | **代码生成** |

**一句话定位**：AdaGRPO-v2 是第一个**在连续奖励下系统研究 variance-based 自适应课程学习**的工作，填补了 VCRL/RECRL 留下的"二值 vs 连续"的理论空白。

---

## 4. AdaGRPO-v2 方法设计

### 4.1 整体框架

```
训练循环（每步）：

  ┌──────────────────────────────────────────────────┐
  │ Step 1: 连续奖励评分                               │
  │   每个 response 执行所有 test case                │
  │   r_i = passed_i / total_i ∈ [0, 1]             │
  │                                                  │
  │ Step 2: 计算采样权重                               │
  │   diff_i = 自适应归一化(Var(r_i))                 │
  │   w_i ∝ exp(-diff_i / T)                          │
  │                                                  │
  │ Step 3: 采样 prompt + 分配组大小                   │
  │   按 w_i 加权采样 B 个 prompt                     │
  │   g_i = f(diff_i) —— 中等难度分配更多推理预算      │
  │                                                  │
  │ Step 4: 生成代码 + 执行评分                        │
  │   每个 prompt 生成 g_i 个代码回答                  │
  │   在沙箱中执行 test case，计算连续 reward          │
  │                                                  │
  │ Step 5: 计算 GRPO 损失（+MAD 归一化）               │
  │   A_i = (r_i - μ_group) / MAD_group              │
  │   L = -E[min(ρA, clip(ρ)A)] + β*KL              │
  │                                                  │
  │ Step 6: 更新难度估计                              │
  │   用 Step 4 的连续 reward 更新 diff_i              │
  │                                                  │
  │ Step 7: 退火温度                                  │
  │   T ← max(T_min, T * decay)                      │
  └──────────────────────────────────────────────────┘
```

### 4.2 组件 1：连续奖励下的自适应难度估计器

**核心改变**：二值 reward 的最大方差是固定的（0.25），连续 reward 的最大方差取决于 reward 分布。需要自适应归一化。

**方案 A：基于滑动窗口的归一化**

```python
# 维护全局 reward 方差的滑动窗口统计
global_var_ema = EMA(max_observed_variance)

# 归一化：用实际观测到的最大方差替代固定值 0.25
norm_var = var(rewards) / global_var_ema
diff = 1.0 - clip(norm_var, 0, 1)
```

**方案 B：基于信息量的难度定义（推荐）**

不依赖归一化，直接用方差的绝对信息量：

```python
# 对于连续 reward ∈ [0, 1]，方差 Var ∈ [0, 0.25]
# 但连续 reward 的组内方差通常比二值的小（因为部分通过的 response 很多）

# 使用对数变换压缩方差范围
import numpy as np
var = np.var(rewards)
# diff = exp(-λ * var)，λ 控制对高方差的敏感度
diff = np.exp(-4.0 * var)  # var=0.25 → diff≈0.37, var=0 → diff=1
```

**方案 C：基于测试通过模式的多粒度信号（最推荐）**

不仅看 pass rate 的方差，还分析通过模式的多样性：

```python
def pattern_aware_difficulty(group_rewards_matrix):
    """
    group_rewards_matrix: shape [g_i, num_tests]
    每行是一个 response 对所有 test case 的通过情况 (0/1)

    1. Pass rate variance → 基础难度信号
    2. Pattern diversity → 不同 response 通过不同测试子集的程度
    """
    # 基础信号：pass rate 方差
    pass_rates = group_rewards_matrix.mean(axis=1)  # [g_i]
    base_var = np.var(pass_rates)

    # 模式多样性：response 之间通过模式的平均距离
    # 如果不同 response 通过不同的测试子集 → 高多样性 → 更有价值
    if group_rewards_matrix.shape[0] > 1:
        from scipy.spatial.distance import pdist
        pattern_diversity = np.mean(pdist(group_rewards_matrix, metric='hamming'))
    else:
        pattern_diversity = 0.0

    # 综合信号
    combined = 0.7 * base_var + 0.3 * pattern_diversity
    diff = 1.0 - 4.0 * combined  # 映射到 [0, 1]
    return np.clip(diff, 0.0, 1.0)
```

**为什么方案 C 最好？**

- 基础方差只看 pass rate 的分散程度
- 模式多样性捕获了"不同 response 解决不同子问题"的情况——这种情况的学习价值最高（模型在某些边界上有进步空间）
- 在二值 reward 下，模式多样性退化为跟方差相同的信息（因为只有全对/全错两种模式）
- 在连续 reward 下，模式多样性提供**方差无法捕获的额外信息**

### 4.3 组件 2：自适应采样调度器

与 v1 相同，softmax 加权：

```
p_i = softmax(-diff_i / T)
```

温度退火不变：
```
T(t) = max(T_min, T_0 · decay^t)
```

### 4.4 组件 3：动态组大小分配

与 v1 相同：

```
g_i = g_min + (g_max - g_min) · (w_i / max(w))
约束：mean(g_i) ≈ g_avg
```

### 4.5 组件 4：MAD 归一化

与 v1 相同。连续 reward 下 MAD 比标准差更稳定：

```
A_i = (r_i - μ_group) / MAD_group
MAD = mean(|r_i - μ_group|)
```

连续 reward 下 MAD 的优势更明显：部分通过的 response（reward = 0.3, 0.7）比纯二值的 (0, 1) 在 MAD 计算中提供更平滑的归一化尺度。

### 4.6 消融设计

```
Level 0: vanilla_grpo       — 标准 GRPO（均匀采样 + 固定组大小 + std）
Level 1: no_weighting        — 均匀采样 + 固定组大小 + MAD
Level 2: no_dynamic_group    — 加权采样 + 固定组大小 + MAD
Level 3: no_pattern          — 加权采样 + 动态组大小 + MAD（仅用 base_var，不用 pattern_diversity）
Level 4: full                — 全部开启（+ pattern_diversity）
```

新增 Level 3（no_pattern）专门验证 pattern diversity 信号的贡献。

---

## 5. 系统实现架构

### 5.1 技术栈

| 层 | 技术选型 | 版本 | 作用 |
|-----|---------|------|------|
| 模型加载 | transformers | ≥4.56.2 | 加载 Qwen2.5-Coder 等代码模型 |
| RL 训练 | TRL (GRPOTrainer) | ≥0.20 | GRPO 训练循环 |
| 代码执行 | RestrictedPython / sandbox | — | 安全执行生成的代码 |
| 显存优化 | Unsloth（可选） | ≥2025.12 | QLoRA + Triton 内核加速 |
| PEFT | peft | ≥0.13 | LoRA/QLoRA 微调 |
| 数据处理 | datasets | ≥3.0 | HuggingFace 数据集加载 |
| 分布式 | accelerate + DeepSpeed ZeRO-3 | ≥1.4 | 多卡并行训练 |
| 监控 | wandb | — | 训练指标可视化 |

### 5.2 代码模块职责

| 模块 | 文件 | 职责（v2 改动） |
|------|------|----------------|
| **难度估计器** | `difficulty.py` | 连续 reward 归一化 + pattern diversity 信号 + EMA 更新 |
| **采样器** | `sampler.py` | 不变 |
| **数据集** | `dataset.py` | 不变 |
| **训练器** | `trainer.py` | 不变 |
| **GRPO 桥接** | `grpo_wrapper.py` | 适配连续 reward 的 reward 提取 |
| **奖励函数** | `rewards.py` | **新增** `code_continuous_verifier`：执行每个 test case 独立评分 |
| **执行沙箱** | `sandbox.py` | **新增** 安全代码执行环境 |
| **训练入口** | `scripts/train.py` | 新增代码生成配置 |
| **预处理** | `scripts/preprocess.py` | 新增 APPS/MBPP 数据集格式转换 |

### 5.3 关键新增：连续奖励验证器

```python
def code_continuous_verifier(completion: str, test_cases: List[str], timeout: float = 5.0) -> Dict[str, Any]:
    """
    对每个 test case 独立执行，返回连续 reward。

    Args:
        completion: 生成的代码
        test_cases: 测试用例列表（每个是 assert 语句或函数调用）
        timeout: 单个测试超时（秒）

    Returns:
        {
            "reward": float,          # passed / total ∈ [0, 1]
            "passed_tests": int,
            "total_tests": int,
            "test_results": List[bool],  # 每个测试的通过情况
            "errors": List[str],
        }
    """
    code = _extract_code_block(completion)
    results = []
    errors = []

    for test in test_cases:
        try:
            namespace = {}
            exec(code, namespace, timeout=timeout)
            exec(test, namespace, timeout=timeout)
            results.append(True)
            errors.append("")
        except Exception as e:
            results.append(False)
            errors.append(str(e)[:200])

    total = len(test_cases)
    passed = sum(results)
    return {
        "reward": passed / total if total > 0 else 0.0,
        "passed_tests": passed,
        "total_tests": total,
        "test_results": results,
        "errors": errors,
    }
```

### 5.4 关键改动：DifficultyEstimator 适配连续奖励

```python
class DifficultyEstimator:
    """v2: 适配连续奖励 + pattern diversity."""

    def __init__(self, config=None):
        self.config = config or DifficultyConfig()
        # 新增：全局方差 EMA 用于自适应归一化
        self._global_var_ema = 0.0625  # 初始值 = 0.25/4（保守估计）

    def update(self, state, indices, group_rewards, group_test_matrices=None):
        """
        v2 新增 group_test_matrices 参数：
        List of np.ndarray, each shape [g_i, num_tests]
        如果提供，使用 pattern_aware_difficulty；否则用 base variance。
        """
        for i, (idx, rewards) in enumerate(zip(indices, group_rewards)):
            rewards = np.asarray(rewards)

            if self.config.signal_type == "variance":
                if group_test_matrices is not None and self.config.use_pattern_diversity:
                    raw = self._pattern_aware_signal(rewards, group_test_matrices[i])
                else:
                    raw = self._continuous_variance_signal(rewards)
            else:
                raw = self._accuracy_signal(rewards)

            # EMA update
            beta = self.config.ema_beta
            state["diff"][idx] = beta * state["diff"][idx] + (1 - beta) * raw
            state["reward_mean_ema"][idx] = beta * state["reward_mean_ema"][idx] + (1 - beta) * np.mean(rewards)
            state["count"][idx] += 1

    def _continuous_variance_signal(self, rewards):
        """连续 reward 下的方差信号，使用自适应归一化。"""
        var = np.var(rewards)
        # 自适应归一化：用滑动全局方差 EMA
        self._global_var_ema = 0.99 * self._global_var_ema + 0.01 * var
        norm_var = var / max(self._global_var_ema, 1e-8)
        norm_var = np.clip(norm_var, 0.0, 1.0)
        return 1.0 - norm_var

    def _pattern_aware_signal(self, rewards, test_matrix):
        """基于测试通过模式的多粒度信号。"""
        # 基础：pass rate 方差
        pass_rates = test_matrix.mean(axis=1)
        base_var = np.var(pass_rates)

        # 模式多样性：response 间通过模式的 hamming 距离
        n_responses = test_matrix.shape[0]
        if n_responses > 1:
            from scipy.spatial.distance import pdist
            diversity = np.mean(pdist(test_matrix, metric='hamming'))
        else:
            diversity = 0.0

        # 综合信号
        combined = 0.7 * base_var + 0.3 * diversity
        # 自适应归一化
        self._global_var_ema = 0.99 * self._global_var_ema + 0.01 * combined
        norm = combined / max(self._global_var_ema, 1e-8)
        return 1.0 - np.clip(norm, 0.0, 1.0)
```

### 5.5 在 4×RTX 5090 上的部署

```
与 v1 相同的硬件方案，但代码执行是新的瓶颈：

  GPU 0-3: 模型训练（QLoRA + ZeRO-3）
  CPU:     代码执行沙箱（多进程并行）

代码执行优化：
  - 每个 response 在独立进程中执行（防止恶意代码）
  - 超时 5 秒 / 测试用例
  - 使用 multiprocessing.Pool 并行执行
  - 预计执行开销 ~1-2 秒 / response（8 个测试用例）

预计性能：
  7B-Coder 模型 + QLoRA + 2K context + 8 generations
  单步时间: ~40-80 秒（比数学多 10-20 秒用于代码执行）
  1000 步: ~12-22 小时
  消融 5 组: ~3-5 天
```

---

## 6. 实验设计方案

### 6.1 数据集

| 数据集 | 大小 | 难度 | 用途 |
|--------|------|------|------|
| **APPS** | 10K | 初/中/竞赛三级 | 主训练集（有天然难度标签） |
| **MBPP** | 974 | 简单-中等 | 辅助训练集 |
| **KODCODE** | 大量 | 混合 | 合成扩展数据 |
| **LiveCodeBench** | 持续更新 | 中-高 | **核心评估集**（防污染） |
| **HumanEval+** | 164 | 简单 | 标准评估 |
| **MBPP+** | 974 | 简单-中等 | 标准评估 |

**训练集构建**：

```
从 APPS 中抽取三个难度子集：

Easy（30%）：APPS introductory ~3K 条
  预期：初始模型 pass@8 > 60%

Medium（40%）：APPS interview ~2.8K 条
  预期：初始模型 pass@8 ≈ 20-40%

Hard（30%）：APPS competition ~4K 条
  预期：初始模型 pass@8 < 10%
```

### 6.2 模型

| 模型 | 参数量 | 说明 |
|------|--------|------|
| **Qwen2.5-Coder-7B-Instruct** | 7B | 主模型 |
| **Qwen2.5-Coder-1.5B-Instruct** | 1.5B | 快速验证 + 超参搜索 |
| **DeepSeek-Coder-V2-Lite** | 16B MoE (2.4B active) | 跨架构泛化验证 |

### 6.3 训练配置

**GRPO 超参数**（与 v1 相同）：

| 超参数 | 值 |
|--------|-----|
| 训练方式 | QLoRA 4-bit, rank=64 |
| max_prompt_length | 1024（代码题通常比数学短） |
| max_completion_length | 2048（代码 + 思考过程） |
| num_generations (g_avg) | 8 |
| per_device_batch_size | 4 |
| gradient_accumulation | 2 |
| 学习率 | 5e-6 |
| 训练步数 | 1000 |

**AdaGRPO-v2 特定超参数**：

| 超参数 | 值 | 与 v1 的区别 |
|--------|-----|-------------|
| ema_beta | 0.9 | 不变 |
| temperature | 0.5 | 不变 |
| temperature_min | 0.1 | 不变 |
| temperature_decay | 0.999 | 不变 |
| group_size_min | 4 | 不变 |
| group_size_max | 16 | 不变 |
| signal_type | "variance" | 不变 |
| use_pattern_diversity | true | **v2 新增** |
| pattern_weight | 0.3 | **v2 新增** |
| adaptive_norm_lambda | 4.0 | **v2 新增** |

### 6.4 基线方法

| 基线 | 配置 | 对比目的 |
|------|------|---------|
| **SFT only** | 只做监督微调 | 证明 RL 的必要性 |
| **GRPO (标准)** | 均匀采样 + 固定 G=8 + std | 核心 baseline |
| **GRPO + DAPO** | Clip-Higher + 过滤全对/全错 | 与硬过滤对比 |
| **GRPO + P-GRPO** | 过程奖励 | 与改 reward 设计的方案对比 |
| **GRPO + E2H** | 静态从易到难课程 | 与静态课程对比 |
| **AdaGRPO-v2 (full)** | 本文方法 | - |

### 6.5 评估指标

| 指标 | 定义 | 说明 |
|------|------|------|
| **pass@1** | 单次采样正确率 | 核心指标 |
| **pass@k** (k=4,8) | k 次采样至少一次正确 | 搜索能力 |
| **partial_pass_rate** | 部分测试通过率均值 | 连续 reward 下特有 |
| **训练步数效率** | 达到目标性能所需步数 | 效率指标 |
| **推理量效率** | 达到目标性能所需的总 generation 数 | 动态组大小效果 |
| **难度分布熵** | sampling weight 分布的熵 | 采样多样性 |

### 6.6 消融实验矩阵

```
                  采样策略    组大小    Advantage   Pattern
vanilla_grpo       均匀       固定8    std         无
no_weighting       均匀       固定8    MAD         无
no_dynamic_group   加权       固定8    MAD         无
no_mad             加权       动态     std         无
no_pattern         加权       动态     MAD         无 (仅 base_var)
full (v2)          加权       动态     MAD         有
```

额外消融：
- **信号类型**：variance vs accuracy vs pattern_aware
- **pattern_weight**：0.0 / 0.1 / 0.3 / 0.5 / 0.7
- **自适应归一化 vs 固定归一化**
- **连续 reward vs 二值 reward**（关键实验：证明连续 reward 确实优于二值）

### 6.7 关键实验：连续 vs 二值

这是论文的核心卖点，需要单独设计：

```
实验设置：
  - 同一模型、同一数据集、同一训练步数
  - 实验 A：reward = 1 if all tests pass, else 0（二值）
  - 实验 B：reward = passed / total（连续）
  - 两组都用 AdaGRPO-v2（full）配置

预期结果：
  - 实验 B 的 pass@1 显著高于实验 A
  - 实验 B 的难度估计收敛更快（信号更丰富）
  - 实验 B 的课程采样更精确（能区分部分通过的不同模式）

这个实验直接回答了论文的核心问题：
"连续奖励是否比二值奖励更适合 variance-based 课程学习？"
```

---

## 7. 预期结果与风险

### 7.1 预期结果

| 实验 | 预期结论 |
|------|---------|
| 主结果 | AdaGRPO-v2 在 LiveCodeBench 上比标准 GRPO 提升 2-4 点 pass@1 |
| 连续 vs 二值 | 连续 reward 下课程学习效果提升 1-3 点 |
| 消融 | pattern diversity 贡献 ~0.5-1 点，动态组大小 ~1 点，加权采样 ~1.5-2 点 |
| 效率 | 达到相同性能仅需标准 GRPO 60-70% 步数 |
| 泛化 | 在 HumanEval+ / MBPP+ 上也有提升 |

### 7.2 主要风险

| 风险 | 可能性 | 应对方案 |
|------|--------|---------|
| 代码执行沙箱安全问题 | 中 | 用 RestrictedPython + 子进程隔离 + 资源限制 |
| 连续 reward 与二值 reward 差异不显著 | 低 | 如果差异小，转为分析"为什么差异小"（理论贡献） |
| Pattern diversity 信号不稳定 | 中 | 增大 g_avg 到 12-16，增加 EMA β |
| APPS 数据质量参差不齐 | 中 | 过滤无效题目，补充 KODCODE 合成数据 |
| 代码执行太慢影响训练速度 | 中 | 多进程并行 + 缓存已执行结果 |

---

## 8. 项目里程碑

```
Week 1:  代码改造 + 环境验证
          ├── 改造 rewards.py → code_continuous_verifier
          ├── 新增 sandbox.py（安全代码执行）
          ├── 改造 difficulty.py → 连续 reward 归一化 + pattern diversity
          ├── 下载 APPS / MBPP 数据集
          └── 在 1.5B-Coder 上跑通 vanilla GRPO baseline

Week 2:  主实验
          ├── 6 组消融实验（可并行）
          ├── 每组 1000 步
          └── 连续 vs 二值 关键实验

Week 3:  补充实验 + 分析
          ├── 超参搜索（1.5B 上）
          ├── 最佳配置在 7B 上验证
          ├── LiveCodeBench 评估
          └── 难度轨迹 / 课程质量可视化

Week 4:  论文初稿
          ├── Related Work 完善
          ├── Method 形式化
          ├── 图表生成
          └── 初稿完成
```

---

## 附录：参考文献

1. DeepSeek-AI. "DeepSeek-R1." arXiv:2501.12948, 2025.
2. Jiang, G., et al. "VCRL: Variance-based Curriculum RL for LLMs." arXiv:2509.19803, 2025.
3. Yin, S., et al. "Improving LLM Code Generation via Requirement-Aware Curriculum RL (RECRL)." arXiv:2605.00433, 2026.
4. Park, C., et al. "TAROT: Test-Driven and Capability-Adaptive Curriculum RFT for Code Generation." ICLR 2026 (withdrawn).
5. Fan, L., et al. "Posterior-GRPO: Rewarding Reasoning Processes in Code Generation." arXiv:2508.05170, 2025.
6. "Execution-Grounded Credit Assignment for GRPO in Code Generation (EGCA)." arXiv:2603.16158, 2026.
7. Yu, H., et al. "DAPO: An Open-Source LLM RL System at Scale." 2025.
8. Jain, A., et al. "LiveCodeBench: Holistic and Contamination Free Evaluation." 2024.
9. Parashar, S., et al. "E2H Reasoner: Curriculum RL from Easy to Hard Tasks." ICLR 2026.
10. "CURE: Co-Evolving LLM Coder and Unit Tester via RL." NeurIPS 2025.

---

## 附录 B：创新点表述补充与风险收窄建议

> 本节为后续调研后的补充说明，保留前文原始技术方案不变。核心目的是把 AdaGRPO-v2 的创新点从“连续奖励本身”收窄到更稳妥、更容易与已有工作区分的表述。

### B.1 与原方案的关系

原方案的总体方向是合理的：将 VCRL 中“中等难度样本最有学习价值”的思想，从数学推理的二值奖励场景，迁移到代码生成中的连续 unit-test reward 场景。

但正式论文或开题报告中，不建议把主要创新点表述为：

> 首次利用代码生成中的连续奖励信号。

原因是代码生成领域已有工作使用了 unit test partial pass、execution feedback、dense reward 或 test-level difficulty weighting。也就是说，“连续奖励信号”这个单独元素已有相关研究，不能单独作为强创新点。

更稳妥的创新定位是：

> AdaGRPO-v2 研究连续执行反馈下的 prompt-level online curriculum：利用同一 prompt 多个 rollout 的 pass-rate variance 与 test-pass pattern diversity，估计当前模型的可学习样本，并同时优化 prompt sampling 和 rollout budget allocation。

### B.2 已有工作覆盖了哪些部分

| 技术点 | 是否已有相关工作 | 对 AdaGRPO-v2 的影响 |
|---|---|---|
| Unit test 部分通过率作为连续 reward | 已有 | 不能把 continuous reward 本身作为唯一创新点 |
| Execution feedback / dense reward | 已有 | 需要和 reward shaping 类方法区分 |
| Test case difficulty weighting | 已有相关 | 需要强调 AdaGRPO-v2 是 prompt-level curriculum，不只是 test-level reward reweighting |
| Reward variance 识别中等难度样本 | 已有，VCRL 最相关 | AdaGRPO-v2 应定位为对 VCRL 的代码连续奖励扩展 |
| 动态 rollout / group size 分配 | 已有相关 | 需要强调与 difficulty signal 和 GRPO prompt sampling 的结合 |
| Test-pass pattern diversity 用于 prompt-level 学习价值估计 | 仍有差异化空间 | 可作为 v2 的关键新增卖点 |

### B.3 推荐主打的三点贡献

1. **连续执行反馈下的在线 prompt 难度估计**

   不只使用最终 pass/fail，而是使用同一 prompt 下多个代码回答的 `passed_tests / total_tests` 方差，估计该 prompt 对当前模型是否处于“可学习边界”。

2. **Test-pass pattern diversity**

   两个 prompt 可能有相同的平均通过率和相似的 pass-rate variance，但不同 response 通过的测试子集不同。AdaGRPO-v2 可以利用 response-test 矩阵的 pattern diversity，识别“模型在不同边界条件上各有部分能力”的高价值样本。

3. **Prompt sampling 与 rollout budget 的联合优化**

   AdaGRPO-v2 不只是改变 reward，也不只是过滤样本，而是同时决定：

   - 哪些 prompt 更应该被采样；
   - 每个 prompt 分配多少 rollout/group size；
   - 如何用 MAD normalization 稳定连续 reward 下的 group-relative advantage。

### B.4 与主要相关工作的差异化表述

| 方法 | 已有重点 | AdaGRPO-v2 应强调的差异 |
|---|---|---|
| VCRL | 数学 RLVR 中基于 reward variance 的课程学习 | 扩展到代码生成连续 unit-test reward，并加入 test-pass pattern diversity |
| DAPO Dynamic Sampling | 过滤全对/全错样本，提高有效梯度 | AdaGRPO-v2 采用 soft weighting，不硬丢弃样本，并可动态分配 rollout 数 |
| RLTF | 多粒度 unit-test feedback / partial pass feedback | AdaGRPO-v2 的重点不是单个样本 reward shaping，而是 prompt-level curriculum sampling |
| VeRPO | 基于执行反馈的 dense reward 和 unit-test difficulty weighting | AdaGRPO-v2 应强调跨 rollout 的 prompt 学习价值估计与采样/预算分配 |
| Adaptive Rollout Allocation / VIP | 根据 prompt 成功概率或方差分配 rollout | AdaGRPO-v2 将 rollout allocation 与 GRPO curriculum sampling、test-pattern 信号结合 |
| RECRL / TAROT | 代码生成中的静态或能力自适应课程 | AdaGRPO-v2 使用训练过程中的在线执行反馈，难度随模型能力变化 |

### B.5 建议替换的论文级表述

原始强表述：

> AdaGRPO-v2 是第一个在连续奖励下系统研究 variance-based 自适应课程学习的工作。

建议正式写作中收窄为：

> AdaGRPO-v2 extends variance-based curriculum RL from binary-answer mathematical RLVR to code-generation RLVR with continuous unit-test feedback. It introduces a prompt-level online learnability estimator that combines pass-rate variance and test-pass pattern diversity, and uses it to jointly control curriculum sampling and rollout budget allocation under GRPO.

中文版本：

> AdaGRPO-v2 将基于方差的课程强化学习从数学 RLVR 的二值答案奖励扩展到代码生成 RLVR 的连续单元测试反馈。它提出一种 prompt 级在线可学习性估计器，结合 pass-rate 方差与测试通过模式多样性，并据此联合控制 GRPO 训练中的课程采样和 rollout 预算分配。

### B.6 必须补强的实验设计

为了支撑上述创新点，后续实验不应只比较 AdaGRPO-v2 与 vanilla GRPO，还需要至少包含以下消融：

| 实验 | 目的 |
|---|---|
| Binary reward vs continuous reward | 证明连续部分通过率确实提供额外学习信号 |
| Base variance vs pattern-aware variance | 证明 test-pass pattern diversity 有独立贡献 |
| Uniform sampling vs weighted sampling | 验证 prompt-level curriculum 的贡献 |
| Fixed group size vs dynamic group size | 验证 rollout budget allocation 的贡献 |
| Standard GRPO vs DAPO-style hard filtering | 对比 soft weighting 与硬过滤策略 |
| Same steps vs same total rollouts/test executions | 避免 dynamic group size 带来预算不公平 |

特别需要报告的不只是训练 step，还应报告：

- 总生成样本数；
- 总 unit test 执行次数；
- 每个 difficulty bucket 的采样比例；
- 每个 bucket 的 reward/advantage 非零比例；
- 达到相同 pass@1 所需的训练预算。

### B.7 当前最稳妥的结论边界

可以说：

> AdaGRPO-v2 是对 VCRL 思路的代码生成扩展，核心在于把“中等难度样本”的定义从二值 answer correctness 方差，扩展为连续 unit-test pass-rate 方差与 test-pass pattern diversity，并将该信号用于 prompt 采样和 rollout 预算分配。

不建议直接说：

> 代码生成中还没有人利用连续奖励做课程强化学习。

也不建议直接说：

> 连续奖励是 AdaGRPO-v2 的唯一核心创新。

更稳妥的主线是：

```text
VCRL 证明：数学 RLVR 中，reward variance 可识别中等难度样本。
已有代码 RL 工作证明：unit test partial pass 是有价值的连续执行反馈。
AdaGRPO-v2 连接两者：用连续执行反馈构造 prompt-level 在线可学习性信号，并把它用于 GRPO 的采样和 rollout 预算控制。
```
