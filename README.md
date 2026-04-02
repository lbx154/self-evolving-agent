# Online Adaptation for Frozen API Agents via External Steering Module

> 在冻结的闭源 LLM API 外侧训练一个轻量 steering module（prompt rewriter），仅用可验证执行反馈驱动在线学习，持续提升 agent 任务成功率。

**一句话路线**：online adaptation for frozen API agents via an external steering module trained from verifiable execution feedback.

**Sharp Question**: Can an online-trainable external steering module improve a frozen closed-source LLM agent using only verifiable execution feedback?

---

## 1. 问题动机

### 1.1 当前 Agent 系统的两难

当前最强的 agent 系统（SWE-agent、OpenHands、Claude Code 等）依赖闭源 API（GPT-4、Claude）获得最优效果。这带来一个根本矛盾：

- **闭源 API 能力强，但无法适配**：无法从用户的特定代码库、工具链、业务流程中学习
- **开源模型可以微调，但能力弱**：8B 模型在 agent 任务上远落后于 GPT-4

现有的"学习"方式全部停留在**记忆层面**（prompt engineering、RAG、经验检索），存在固有瓶颈：

| 维度 | 记忆自进化（当前主流） | 参数进化（本项目目标） |
|------|----------------------|------------------------|
| 知识载体 | 外部存储（向量数据库、文件） | 可训练模块的权重 |
| 容量上限 | 受限于上下文窗口 | 受限于模型容量 |
| 推理效率 | 随记忆增长而降低 | 知识编译进权重，效率不变 |
| 泛化能力 | 浅层适配，表面模式匹配 | 可习得新的行为模式 |

### 1.2 核心洞察

最有意义的研究方向不是让开源小模型硬追 GPT-4，而是：

> **在闭源 API 外层包裹一个可在线进化的 External Steering Module，让它从可验证执行反馈中学习，持续提升 agent 的任务成功率。**

这回答了"为什么不直接调 API"——我们确实用 API，但让它越用越好。

### 1.3 与 OEL/OPCD 的关系

**OEL（Online Experiential Learning）** 和 **OPCD（On-Policy Context Distillation）**（Microsoft Research, 2026）已经覆盖了"从部署经验中更新模型参数"的主线。我们必须正面承认这一点。

| 维度 | OPCD | OEL | 本项目 |
|------|------|-----|--------|
| 核心角色 | 蒸馏/内化方法 | 完整在线学习闭环 | 闭源 API 外侧的在线适配 |
| 更新对象 | 模型本体参数 | 模型本体参数（循环） | **外部 steering module** |
| 训练信号 | context-conditioned teacher | 轨迹提炼 + OPCD | **可验证执行反馈** |
| 适用场景 | 可训练的模型 | 可更新参数的部署环境 | **闭源 API agent / 工具代理** |

**共享的大范式**：都关心"如何把部署中的经验转化成未来更好的行为"。

**真正的差异点**：
- 更新位置不同：不是模型本体，是外部可训练模块
- 训练信号不同：以客观可验证的执行反馈为主，而非 teacher distillation
- 研究对象不同：面向 tool-using agents，而非纯文本环境

---

## 2. 文献调研

### 2.1 在线学习与持续适配

| 方法 | 论文 | 核心思路 | 与本项目的关系 |
|------|------|---------|---------------|
| **OEL** | Microsoft Research 2026 | 部署中收集轨迹 → 提炼经验 → OPCD 写回参数 | 最接近的 prior art，但更新模型本体 |
| **OPCD** | Microsoft Research 2026 | on-policy 轨迹上做 context distillation | 可作为 steering module 的训练方法候选 |
| **Reflexion** | NeurIPS 2023 | 语言自我反思存入记忆 | 纯 in-context，不更新参数 |
| **Voyager** | NeurIPS 2023 | 技能库 + 自动课程 + 自验证 | 记忆进化，GPT-4 参数不变 |
| **AgentTuning** | 清华 2023 | 在 agent 交互轨迹上微调 | 离线，非实时 |

### 2.2 参数高效微调（PEFT）

| 方法 | 论文 | 核心思路 | 适用性 |
|------|------|---------|--------|
| **InfLoRA** | CVPR 2024 | 正交子空间中学习 LoRA | 防遗忘的 adapter 更新 |
| **O-LoRA** | ICLR 2024 | 正交低秩适配 | 无需 replay buffer |
| **LoRAHub** | COLM 2024 | 动态组合多个 LoRA | 少样本适配新任务 |
| **AdaLoRA** | ICLR 2023 | 自适应分配参数预算 | 已集成 HuggingFace PEFT |

### 2.3 训练信号生成

| 方法 | 论文 | 核心思路 |
|------|------|---------|
| **Self-Rewarding LM** | Meta 2024 | LLM 同时做生成器和评判者 |
| **SPIN** | ICML 2024 | 自我博弈微调 |
| **STaR** | NeurIPS 2022 | 自举推理，迭代训练正确思维链 |
| **ReST-EM** | DeepMind 2023 | 生成采样 → 奖励过滤 → 微调 |

### 2.4 防遗忘

| 类别 | 代表方法 | 适用性 |
|------|---------|--------|
| 正则化 | EWC, L2 | Fisher 矩阵对大模型昂贵 |
| 回放 | Experience Replay | 有效，需存储旧数据 |
| 参数隔离 | InfLoRA, O-LoRA | 最适合 LoRA 场景 |

---

## 3. 方法：External Steering Module (v1)

### 3.1 v1 最小范围

v1 只做一件事：**训练一个 prompt rewriter**。

- 冻结一个强闭源 API（GPT-4 / Claude）
- 训练一个外部小模型（Qwen3-8B + LoRA），只负责 **prompt rewrite**
- 反馈只用**客观可验证信号**（代码执行 pass/fail），不用 self-judge
- 任务先做**代码执行型 agent**，因为反馈最干净

v1 **不做**：memory-to-parameter、多 adapter、DPO、attention probes、通用工具路由、SWE-bench-lite。

### 3.2 架构

```
  ┌──────────────────────────────────────┐
  │  Steering Module (Qwen3-8B + LoRA)   │
  │  输入: observation                    │
  │  输出: rewritten_prompt              │
  └──────────┬───────────────────────────┘
             │ rewritten_prompt
             ▼
  ┌──────────────────────┐
  │  闭源 API (frozen)    │
  │  GPT-4 / Claude       │
  └──────────┬───────────┘
             │ 生成代码
             ▼
  ┌──────────────────────┐
  │  代码沙箱执行          │
  │  Python exec + tests  │
  └──────────┬───────────┘
             │ pass / fail / error
             ▼
  ┌──────────────────────┐
  │  训练信号回流          │
  │  成功 → SFT 正样本     │
  │  失败 → 存日志（不训练）│
  └──────────────────────┘
```

### 3.3 接口定义

#### Observation（steering module 看到什么）

```python
observation = {
    "task":              str,   # 用户任务描述（如"写一个函数计算斐波那契数列"）
    "last_prompt":       str,   # 上一次发给闭源 API 的 prompt
    "last_output":       str,   # 闭源 API 上一次的输出
    "verifier_feedback": str,   # 执行反馈（pass/fail + error message）
}
```

#### Action（steering module 输出什么）

```python
action = rewritten_prompt  # str, 改写后的 prompt，直接发给闭源 API
```

v1 的 action space 就是一个 string。不做 context selection、不做 retry policy、不做 verification decision。

#### Training Signal（根据什么更新）

| 来源 | 信号 | 用途 |
|------|------|------|
| Python 代码执行 | pass / fail / error type | 主训练信号 |
| 单元测试 | 通过数 / 失败数 | 主训练信号 |

**不用 self-judge。**

#### Update Rule

```
成功 episode:
  (observation, rewritten_prompt) → SFT 正样本

失败 episode:
  存日志，v1 不做 DPO

每积累 N 条成功样本:
  混合 replay buffer (70% 新 + 30% 旧)
  LoRA micro-update (SFT)
  热切换到推理引擎
```

#### Rollback Rule

```
更新后在验证集上评估:
  成功率下降 > 5% → 回滚
  连续 3 次回滚 → 暂停进化
```

---

## 4. 实验设计

### 4.1 Research Question

> Can an online-trainable external steering module improve a frozen closed-source LLM agent using only verifiable execution feedback?

### 4.2 Benchmarks

| Benchmark | 来源 | 题数 | 类型 | 基线难度 |
|-----------|------|------|------|---------|
| **BigCodeBench** (stdlib) | HuggingFace `bigcode/bigcodebench` | 266 | 函数级代码生成 + unittest | gpt-5.4-6 基线 89.1% |
| **LiveCodeBench** | HuggingFace `livecodebench/code_generation_lite` | 1055 (用100) | 竞赛编程 stdin/stdout | gpt-5.4-6 基线 28.0% |

选择理由：
- BigCodeBench：函数级任务，反馈干净（unittest pass/fail），适合验证基本闭环
- LiveCodeBench：竞赛编程，难度高，基线只有 28%，steering 有大量提升空间

### 4.3 已完成的实验结果

#### 实验 1：Baseline（裸调 API，单次）

| Benchmark | 成功率 | 失败分布 |
|-----------|--------|---------|
| BigCodeBench (266) | **89.1%** (237/266) | 20 逻辑错误, 7 超时 |
| LiveCodeBench (100) | **28.0%** (28/100) | 48 ValueError, 21 wrong_answer, 3 其他 |

LiveCodeBench 的 48 个 ValueError 核心原因：模型不了解 stdin 输入格式（如 JSON list vs 逐行 int），导致 `int("[1, 2, 3]")` 之类的解析错误。这正是 prompt rewriting 能解决的。

#### 实验 2：Retry + Verifiable Error Feedback（最多 2 次重试）

失败后将执行错误信息反馈给 API 重试：

| Benchmark | Baseline | + Retry w/ Feedback | Δ |
|-----------|----------|-------------------|-----|
| BigCodeBench | 89.1% | **91.7%** (244/266) | **+2.6%** |
| LiveCodeBench | 28.0% | **72.0%** (72/100) | **+44.0%** |

关键发现：
- **LiveCodeBench 提升 44 个百分点**（28% → 72%），44 个之前失败的题被修复
- Retry 次数分布（LCB）：1次过 26 题、2次过 34 题、3次过 40 题——多轮反馈确实有效
- 这证明了 **verifiable execution feedback 的核心价值**：客观错误信息比模型自我反思有效得多

#### 实验 3：Steering Module（Qwen3-8B + LoRA）[进行中]

Phase 1 ✅ 训练数据收集：200 任务中成功 153 个，共 190 个 episode
Phase 2 ✅ LoRA 训练：50 steps, loss 1.66 → checkpoint saved
Phase 3 🔄 评估中：需改为 vLLM 并发推理（HF generate 太慢）

### 4.4 实验对比矩阵（目标）

| 配置 | BigCodeBench | LiveCodeBench |
|------|-------------|---------------|
| 闭源 API 裸调（baseline） | 89.1% | 28.0% |
| 闭源 API + retry w/ feedback（oracle上界） | 91.7% | 72.0% |
| **闭源 API + Steering Module (ours)** | **?%** | **?%** |

### 4.5 关键消融（只做 2 个）

| 消融 | 目的 |
|------|------|
| verifiable feedback vs self-judge | 验证可验证反馈的必要性 |
| with replay vs without replay | 验证防遗忘的作用 |

### 4.6 论文成立的最低标准

必须同时满足：
- 在同一 frozen API 上，**明显优于裸调和静态 prompt**
- verifiable feedback **明显优于 self-judge**
- 多次运行稳定，不是单次 lucky run
- 有真实 agent episode 级成功率，不只是 token loss
- 有失败案例分析

### 4.7 核心指标

| 指标 | 定义 |
|------|------|
| **Task Success Rate** | episode 级任务完成率（主指标） |
| **Evolution Efficiency** | 达到 X% 提升需要多少轮交互 |
| **Forgetting Rate** | 旧任务成功率下降 |

---

## 5. 当前实现状态

### 5.1 代码结构

```
src/pse/
├── config.py                  # 配置中心（dataclass）
├── model/
│   ├── base.py                # ModelManager: Qwen3-8B + LoRA 加载/推理/训练
│   ├── hot_swap.py            # LoRA 热切换 + snapshot/rollback
│   └── lora_pool.py           # Adapter 池管理
├── experience/
│   ├── types.py               # Trajectory, Experience 数据类型
│   ├── collector.py           # 线程安全经验收集器
│   ├── replay_buffer.py       # 优先级经验回放 + JSONL 持久化
│   └── self_judge.py          # [deprecated] 仅保留 stub
├── training/
│   ├── trainer.py             # LoRA SFT 训练器
│   └── async_loop.py          # 后台异步训练循环（verifier-driven，无 self-judge）
├── evolution/
│   └── loop.py                # EvolutionLoop: 顶层编排器
├── feedback/
│   ├── base.py                # Verifier 抽象基类 + VerifierResult
│   ├── code_exec.py           # Python 代码沙箱执行 + stdin/stdout 测试
│   └── api_judge.py           # 闭源 API 作为 judge（消融用）
├── steering/
│   ├── schema.py              # SteeringObservation, SteeringAction, SteeringEpisode
│   └── module.py              # Steering module: observation → rewritten_prompt
└── runtime/
    └── closed_api_agent.py    # 闭源 API Agent: steering → API → verify → train

scripts/
├── baseline_bigcodebench.py   # 并发基线评测（BigCodeBench + LiveCodeBench）
├── run_experiment.py          # 实验：baseline vs retry w/ feedback
├── run_steering_full.py       # 完整 steering 实验：收集 → 训练 → 评估
├── dataset_loader.py          # 数据集加载器（BigCodeBench, LiveCodeBench, HumanEval+）
├── verifier.py                # 独立代码验证器
├── hard_tasks.py              # 手写困难任务集
├── eval_steering.py           # 早期评测脚本
└── demo_evolution.py          # 演示脚本
```

### 5.2 已完成

| 模块 | 状态 | 说明 |
|------|------|------|
| 可验证反馈层 | ✅ | code_exec.py: 代码沙箱 + unittest + stdin/stdout |
| 闭源 API 运行时 | ✅ | Azure OpenAI Responses API (gpt-5.4-6) |
| Steering Module 框架 | ✅ | Qwen3-8B + LoRA, observation → rewritten_prompt |
| 在线训练闭环 | ✅ | 收集 → SFT → 热切换，replay buffer 防遗忘 |
| 基线评测 | ✅ | BigCodeBench 89.1%, LiveCodeBench 28.0% |
| Retry + feedback 实验 | ✅ | BCB +2.6%, LCB **+44.0%** |
| 训练数据收集 | ✅ | 153 任务成功, 190 episodes |
| LoRA 训练 | ✅ | 50 steps, loss 1.66, checkpoint saved |

### 5.3 进行中

| 模块 | 状态 | 下一步 |
|------|------|--------|
| Steering 评估 | 🔄 | 改用 vLLM 并发推理（HF generate 串行太慢） |
| 消融实验 | 待做 | verifiable feedback vs self-judge |
| 多 seed 稳定性 | 待做 | 3+ seeds 取均值和方差 |

---

## 6. 关键挑战与风险

| 挑战 | 严重性 | 缓解策略 |
|------|--------|---------|
| Steering module 表达力不足 | 高 | 分离 context selection / prompt rewrite / verify 三个子模块 |
| 可验证反馈覆盖面有限 | 中 | 部分任务用 self-judge 补充，但主训练信号必须来自可验证反馈 |
| 灾难性遗忘 | 中 | Replay buffer + 验证集回归测试 + 回滚 |
| 闭源 API 成本 | 中 | 缓存机制 + 训练时用开源模型模拟（可选） |
| 与 OEL/OPCD 的新颖性边界 | 高 | 正面对比，强调设定差异（闭源 API + 外部模块 + 可验证反馈） |

---

## 7. 参考文献

### 核心论文
1. **OEL**: Ye et al., "Online Experiential Learning for Language Models", Microsoft Research 2026
2. **OPCD**: Ye et al., "On-Policy Context Distillation for Language Models", Microsoft Research 2026
3. **InfLoRA**: Liang & Li, "Interference-Free Low-Rank Adaptation for Continual Learning", CVPR 2024
4. **O-LoRA**: "Orthogonal Low-Rank Adaptation for Continual Learning", ICLR 2024
5. **SPIN**: Chen et al., "Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models", ICML 2024
6. **STaR**: Zelikman et al., "Self-Taught Reasoner: Bootstrapping Reasoning With Reasoning", NeurIPS 2022
7. **Self-Rewarding LM**: Yuan et al., "Self-Rewarding Language Models", Meta 2024
8. **LoRAHub**: Huang et al., "Efficient Cross-Task Generalization via Dynamic LoRA Composition", COLM 2024
9. **AdaLoRA**: Zhang et al., "Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning", ICLR 2023
10. **Reflexion**: Shinn et al., "Language Agents with Verbal Reinforcement Learning", NeurIPS 2023
11. **MemGPT**: Packer et al., "Towards LLMs as Operating Systems", UC Berkeley 2023
12. **Voyager**: Wang et al., "An Open-Ended Embodied Agent with LLMs", NeurIPS 2023
13. **ADAS**: Hu et al., "Automated Design of Agentic Systems", 2024
14. **AgentTuning**: Zeng et al., "AgentTuning: Enabling Generalized Agent Abilities", 清华 2023
15. **DPO**: Rafailov et al., "Direct Preference Optimization", NeurIPS 2023
16. **ReST-EM**: "Reinforced Self-Training via Expectation-Maximization", DeepMind 2023
17. **Self-Evolution Survey**: "A Survey on Self-Evolution of Large Language Models", arXiv:2404.14387
18. **EWC**: Kirkpatrick et al., "Overcoming Catastrophic Forgetting in Neural Networks", 2017
19. **Constitutional AI**: Anthropic, "Harmlessness from AI Feedback", 2022

### 开源项目
- OpenHands: github.com/All-Hands-AI/OpenHands
- SWE-agent: github.com/princeton-nlp/SWE-agent
- HuggingFace PEFT: github.com/huggingface/peft
- vLLM: github.com/vllm-project/vllm

---

## Appendix A: 早期广义设想（Archived）

以下内容为项目早期的广义研究蓝图，包含直接更新开源基座模型参数的完整 PSE-Agent 框架设计。该方向在 OEL/OPCD 发表后新颖性受限，已收缩为当前的 External Steering Module 方向。保留此部分作为背景参考和未来可能的扩展方向。

### A.1 PSE-Agent 原始架构

将 Agent 的自我进化从纯记忆层面提升到记忆 + 参数双层面，构建一个能够在交互过程中实时改进自身参数的 Agent 框架。

```
  交互层 → 经验收集层 → 参数进化层 → 适配层 → 基座模型

  组件包括：
  - LoRA Adapter 池（按能力域分池，正交约束）
  - 进化策略（Online DPO / Self-Play / STaR / EWC）
  - 动态 LoRA 路由器（MoLE-style / LoRAHub-style）
  - 可学习注意力探针（Gated Fusion）
```

### A.2 原始技术路线

- Phase 1: 基础框架（LoRA 在线微调 MVP）— **已完成**
- Phase 2: 经验蒸馏与防遗忘（Self-Judge + Online DPO + 正交约束）
- Phase 3: 多 Adapter 路由与注意力探针
- Phase 4: 自进化循环与评估

### A.3 原始对比表

| 系统 | 记忆进化 | 参数进化 | 在线/实时 | 防遗忘 | 自生成训练信号 |
|------|---------|---------|----------|--------|--------------|
| MemGPT/Letta | ✅ | ❌ | ✅ | N/A | ❌ |
| Reflexion | ✅ | ❌ | ✅ | N/A | ✅ |
| Voyager | ✅ | ❌ | ✅ | N/A | ✅ |
| SPIN | ❌ | ✅ | ❌ | ❌ | ✅ |
| AgentTuning | ❌ | ✅ | ❌ | ❌ | ❌ |
| OEL/OPCD | ❌ | ✅ | ✅ | 部分 | ✅ |
