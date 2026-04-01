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

### 4.2 开发阶段

用 **MBPP / HumanEval 的多轮代码修复模式**调通系统。理由：反馈最客观，开发快。

### 4.3 论文主实验

代码执行型 agent 任务。主对比 3 个配置：

| 配置 | 代码执行成功率 |
|------|--------------|
| 闭源 API 裸调（基线） | ?% |
| 闭源 API + 静态 few-shot / memory | ?% |
| **闭源 API + Steering Module (ours)** | **?%** |

如果时间够，补一个真工具 benchmark。不要一上来做 SWE-bench-lite。

### 4.4 关键消融（只做 2 个）

| 消融 | 目的 |
|------|------|
| verifiable feedback vs self-judge | 验证可验证反馈的必要性 |
| with replay vs without replay | 验证防遗忘的作用 |

### 4.5 论文成立的最低标准

必须同时满足：
- 在同一 frozen API 上，**明显优于裸调和静态 prompt**
- verifiable feedback **明显优于 self-judge**
- 多次运行稳定，不是单次 lucky run
- 有真实 agent episode 级成功率，不只是 token loss
- 有失败案例分析

如果做不到，最多写成系统原型，不要写成"新学习方法"。

### 4.6 核心指标

| 指标 | 定义 |
|------|------|
| **Task Success Rate** | episode 级任务完成率（主指标） |
| **Evolution Efficiency** | 达到 X% 提升需要多少轮交互 |
| **Forgetting Rate** | 旧任务成功率下降 |

---

## 5. 当前实现状态

### 5.1 已完成：在线 LoRA 进化引擎（MVP 原型）

当前代码实现了一个完整的**在线 LoRA 微调闭环**，作为未来 Steering Module 的训练基础设施。

**技术栈**：Qwen3-8B + HuggingFace PEFT + vLLM + PyTorch

#### 代码结构

```
src/pse/
├── config.py                  # 配置中心（YAML → dataclass）
│                                EvolutionConfig / ModelConfig / LoraConfig / TrainingConfig
├── model/
│   ├── base.py                # ModelManager: 双引擎架构
│   │                            - vLLM 引擎: 快速推理（支持 LoRA 热加载）
│   │                            - HuggingFace PEFT 引擎: LoRA 训练
│   │                            - 热切换: 训练完 → 存盘 → vLLM 加载新版 LoRA
│   ├── lora_pool.py           # LoRA Adapter 池管理
│   │                            create / activate / save / load / delete adapter
│   └── hot_swap.py            # 线程安全热切换 + snapshot / rollback
│                                stage_update → apply_if_ready → rollback
├── experience/
│   ├── types.py               # 数据类型: Trajectory (prompt, response, judge_score)
│   │                                      Experience (训练就绪样本)
│   ├── collector.py           # 线程安全经验收集器（deque + pending 队列）
│   ├── self_judge.py          # 模型自评估（结构化 rubric 打分 0-1）
│   │                            温度分离: 推理 temp=0.7, 评估 temp=0 (greedy)
│   │                            解析: JSON → 正则 fallback → 丢弃
│   └── replay_buffer.py       # 优先级经验回放
│                                score^alpha 加权采样, JSONL 持久化
├── training/
│   ├── data.py                # ExperienceDataset
│   │                            prompt tokens → labels=-100 (masked)
│   │                            仅 response tokens 参与 loss 计算
│   ├── trainer.py             # LoRA SFT 训练器
│   │                            AdamW, gradient clipping, gradient accumulation
│   │                            cooperative scheduling: optimizer.step() 仅在推理空闲时执行
│   └── async_loop.py          # 异步训练循环（后台 daemon 线程）
│                                trigger_threshold 控制触发 → self-judge 过滤
│                                → 70% 新 + 30% replay 混合 → micro-update → 热切换
├── evolution/
│   └── loop.py                # EvolutionLoop: 顶层编排器
│                                interact() → collect → [async: judge → train → swap]
│                                force_evolution_step() 用于同步调试
│                                save_checkpoint / load_checkpoint
└── utils/
    └── logging.py             # 结构化日志

scripts/
├── demo_evolution.py          # 端到端演示: 基线 → 训练交互 → 进化 → 对比
└── eval_evolution.py          # 严格评估: 多轮进化 + held-out 准确率对比

configs/
└── default.yaml               # 默认配置 (Qwen3-8B, r=16, lr=2e-5, threshold=16)
```

#### 核心机制

**1. 双引擎架构**

```
vLLM 引擎 (推理, ~15 GB)          HF PEFT 引擎 (训练, ~22 GB)
  │                                   │
  │ LoRARequest(version=N)            │ model.train() → loss.backward()
  │ 每次生成自动加载最新 LoRA          │ optimizer.step()
  │                                   │
  └───── 共享 LoRA 权重文件 ──────────┘
         (adapter_checkpoints/active/)
```

- vLLM 负责快速推理（batch 化, CUDA graph, FlashAttention）
- HF PEFT 负责 LoRA 梯度计算和参数更新
- 热切换通过 LoRA 版本号递增实现，vLLM 自动加载新版本

**2. 在线进化闭环**

```
interact(prompt) → generate(vLLM) → response
       ↓
  collector.record(Trajectory)
       ↓
  [后台线程, 积累 ≥ threshold 条触发]
       ↓
  self_judge.filter_quality() → 过滤低质量轨迹
       ↓
  replay_buffer 混合 (70% 新 + 30% 旧)
       ↓
  trainer.train_on_experiences() → LoRA micro-update
       ↓
  hot_swapper.stage_update() → publish_lora_update()
       ↓
  下次 generate() 自动使用新 LoRA
```

**3. 防遗忘与回滚**

- **Replay Buffer**: 优先级采样（score^α 加权），防止新经验覆盖旧能力
- **回归检测**: 训练后 loss 若上升超过阈值（默认 5%），自动回滚
- **Snapshot/Rollback**: 每次训练前保存 LoRA 快照，失败时原子回滚

#### 已验证的实验结果

在 Qwen3-8B 上的数学推理任务评估：

| 指标 | 基线 | 进化后 (3轮) | 变化 |
|------|------|-------------|------|
| Held-out 准确率 | 50.0% (5/10) | 70.0% (7/10) | **+20%** |
| 训练 Loss | — | 0.493 → 0.325 | -34% |

进化后新答对的题目：
- `17 * 23`: 错误 340 → 正确 **391** ✓
- `99 + 88`: 错误 34 → 正确 **187** ✓
- `192 / 8`: 错误 32 → 正确 **24** ✓

实验条件：A100 80GB, 3 轮进化 × 20 条数据, 每轮 4 步梯度更新, 总训练时间 < 2 分钟

> **注意**：此实验仅验证了在线 LoRA 微调闭环的工程可行性。训练信号来自 self-judge（已知有 echo chamber 风险），评估任务为单轮数学 QA（不是 agent 任务）。这些是 MVP 的已知局限，新方向（Steering Module + 可验证反馈 + agent benchmark）将在下一阶段解决。

### 5.2 v1 实现计划

保留已有底座，按以下顺序新增：

**Step 1: 改造主入口**
- 将 `interact_with_feedback()` 变为主入口（已有接口：`evolution/loop.py:73`）
- 所有训练样本来自外部 verifier，移除 self-judge 依赖

**Step 2: 可验证反馈层**
```
src/pse/feedback/
├── base.py          # 统一接口: {success: bool, score: float, feedback_text: str, metadata: dict}
└── code_exec.py     # Python 代码执行 + unit test 结果
```
第一版只做 Python 代码沙箱执行 + 单元测试，不上复杂工具生态。

**Step 3: 闭源 API Agent 运行时**
```
src/pse/runtime/
└── closed_api_agent.py   # 调闭源 API → 跑 verifier → (obs, action, feedback) 送回训练 loop
```

**Step 4: 最小 Steering Module**
```
src/pse/steering/
├── schema.py        # SteeringObservation, SteeringAction 数据类型
└── module.py        # Steering module: observation → rewritten_prompt
```
训练目标：成功 episode 的 prompt rewrite 当正样本做 SFT。失败 episode 只存日志。

**Step 5: 独立评测脚本**
```
scripts/
└── eval_steering.py  # deterministic eval, 多 seed, 保存 metrics/jsonl, before/after, baseline 对比
```

**复用已有代码**：
| 已有模块 | 在 v1 中的角色 |
|---------|---------------|
| `training/trainer.py` | Steering module 的 LoRA SFT 训练 |
| `training/async_loop.py` | 后台异步训练循环 |
| `experience/replay_buffer.py` | 成功经验回放 |
| `model/base.py` | Steering module 的双引擎推理/训练 |
| `model/hot_swap.py` | LoRA 热切换 |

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
