---
title: "第 3 讲 · 零基础学习强化学习算法：PPO"
description: "RethinkFun 大模型训练系列 中文图文笔记"
---

# RethinkFun-大模型训练看这个就够了 L03：零基础学习强化学习算法：PPO

> **RethinkFun 大模型训练系列 · L03** ｜ 31 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1iz421h7gb)

## 核心结论

本节面向具备机器学习与深度学习基础但零强化学习经验的学习者，系统梳理了理解 **PPO** 算法所需的全部核心理论。文章从智能体与环境交互的基本概念出发，推导出**策略梯度（Policy Gradient）**的优化目标，并依次通过**折扣未来回报**、**基线（Baseline）**与 **Actor-Critic 架构**解决回报归因与局势偏差问题，再引入结合状态价值函数与 TD 残差 $\delta_t^V$ 的**广义优势估计（GAE）**以平衡多步采样的方差与偏差。针对 On-Policy 每次更新后样本即弃、训练效率极低的痛点，PPO 借助**重要性采样**将梯度改写为可多次复用参考策略样本的 Off-Policy 形式。为防止新旧策略分布偏离过远导致估计失效，PPO 最终通过 **KL 散度惩罚**（`Loss_ppo`）或 **Clip 概率比值截断**（`Loss_ppo2`）限制更新幅度，构成了兼具稳定性与样本效率的强化学习核心算法。

## 强化学习基础框架与核心概念 [00:00 - 05:38]

强化学习研究的是智能体如何在与环境持续交互中习得能最大化长期收益的决策策略。以经典游戏《超级玛丽》为例，整个交互循环由以下基本要素构成：

- **Environment（环境）**：运行中的游戏画面及后台程序，负责生成当前画面、根据动作切换下一状态、生成敌人与奖惩并判定结束条件。我们无需知晓环境内部实现，只能依照其规则进行交互。
- **Agent（智能体）**：观察环境并依据自身策略做出动作以获取尽可能多游戏得分的主体；强化学习的目标就是让程序自动学出这一策略。
- **State（状态）与 Observation（观测）**：**State** 是游戏的完整当前状态；**Observation** 则是 Agent 视野所能观察到的局部状态（在非全视野游戏中只是 State 的一部分）。在《超级玛丽》中可近似认为 State 等于 Observation，下文统一记为 State。
- **Action（动作）与 Action Space（动作空间）**：**Action** 是 Agent 在当前状态下做出的具体动作；**Action Space** 是所有可选动作的集合，在《超级玛丽》中为 $\{\text{left}, \text{up}, \text{right}\}$。
- **Reward（奖励）**：Agent 做出动作后环境反馈的即时奖惩（例如吃金币 $+10$、吃蘑菇 $+20$、被怪物打死 $-100$、通关 $+100$）。Reward 可直接沿用游戏分数，也可人为定义，其设计好坏会在很大程度上影响模型训练效果。

![强化学习基本框架：Agent与Environment的交互循环（以超级马里奥为例）](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0001_00-00-26.jpg)
*图：强化学习基本框架——Agent 与 Environment 的交互循环（以超级玛丽为例）*

在交互规则之上，强化学习的数学建模还依赖三个核心概念：

1. **Policy（策略函数 $\pi$）**：输入状态 $s_t$，输出动作空间上的概率分布。例如在某状态 $s_t$ 下：
   $$\pi(\text{left} \mid s_t) = 0.1,\quad \pi(\text{up} \mid s_t) = 0.2,\quad \pi(\text{right} \mid s_t) = 0.7$$
   无论是训练还是推理阶段，通常都**按该概率分布进行采样**，而非固定选取概率最大的动作，原因有两点：
   - **训练时探索**：鼓励模型尝试不同动作，从而发现更优策略；
   - **推理时保证多样性**：例如玩剪刀石头布不能每次出同一个动作，大语言模型对话时同一问题也不应每次只生成千篇一律的固定回复。
2. **Trajectory（轨迹 $\tau$）**：一连串状态与动作构成的序列 $\{s_0, a_0, s_1, a_1, \dots\}$，也称作 **Episode** 或 **Rollout**。其中下一状态 $s_{t+1}$ 取决于当前状态 $s_t$ 与动作 $a_t$，状态转移分为两种情况：
   - **确定性转移** $s_{t+1} = f(s_t, a_t)$：例如大语言模型生成文本时，当前 State 是已生成的 token 序列，Action 是生成下一个 token，拼接后即得到确定的下一状态；
   - **随机性转移** $s_{t+1} = P(\cdot \mid s_t, a_t)$：例如游戏中开宝箱，下一状态开出的宝物具有随机性。
3. **Return（回报）**：从当前时间点到游戏结束所有 Reward 的累积和。Agent 在每一步追求的不是单步 Reward 最大，而是着眼长远让 Return 最大。

![强化学习核心概念定义：Action Space、Policy、Trajectory、Return](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0002_00-03-06.jpg)
*图：强化学习核心概念定义——Action Space、Policy、Trajectory 与 Return*

## 从期望到策略梯度（Policy Gradient）与 On-Policy 训练 [05:38 - 12:09]

### 数学期望与采样近似

期望定义为每个可能结果的概率与其结果值乘积之和。例如小明考试有 $20\%$ 概率考 $80$ 分、$80\%$ 概率考 $90$ 分，得分期望为 $0.2 \times 80 + 0.8 \times 90 = 88$ 分；另一种思路是让小明重考 $n$ 次后统计平均成绩。写成一般公式即：

$$E(x)_{x \sim p(x)} = \sum_x x \cdot p(x) \approx \frac{1}{n} \sum_{i=1}^{n} x_i \quad (x_i \sim p(x))$$

当且仅当采样次数 $n \to \infty$ 时，样本均值严格等于理论期望。

![期望的定义公式及考试成绩计算示例](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0003_00-06-12.jpg)
*图：期望的定义公式、采样近似及考试成绩计算示例*

### 强化学习目标与策略梯度推导

强化学习的根本目标是训练参数为 $\theta$ 的策略神经网络 $\pi$（生成轨迹 $\tau$ 的概率分布记作 $P_\theta(\tau)$），使所有可能轨迹上的回报期望最大化：

$$E(R(\tau))_{\tau \sim P_\theta(\tau)} = \sum_\tau R(\tau) P_\theta(\tau)$$

由于环境反馈的 $R(\tau)$ 无法被直接修改，只能通过梯度上升更新策略网络参数 $\theta$。对 $\theta$ 求梯度，并利用恒等变换乘除 $P_\theta(\tau)$ 将其重新凑出期望形式，再结合采样近似与对数导数技巧（log-trick：$\nabla \log f(x) = \frac{\nabla f(x)}{f(x)}$），可完成如下推导：

$$\begin{aligned}
\nabla E(R(\tau))_{\tau \sim P_\theta(\tau)} &= \nabla \sum_\tau R(\tau) P_\theta(\tau) \\
&= \sum_\tau R(\tau) \nabla P_\theta(\tau) \\
&= \sum_\tau R(\tau) \nabla P_\theta(\tau) \frac{P_\theta(\tau)}{P_\theta(\tau)} \\
&= \sum_\tau P_\theta(\tau) R(\tau) \frac{\nabla P_\theta(\tau)}{P_\theta(\tau)} \\
&\approx \frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \frac{\nabla P_\theta(\tau^n)}{P_\theta(\tau^n)} \\
&= \frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log P_\theta(\tau^n)
\end{aligned}$$

![策略梯度推导过程及log-trick公式提示](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0005_00-08-47.jpg)
*图：策略梯度推导过程及对数导数技巧 $\nabla \log f(x) = \frac{\nabla f(x)}{f(x)}$*

进一步考虑确定性状态转移下整条轨迹的概率 $P_\theta(\tau^n)$：它等于该轨迹内每一步在状态 $s_n^t$ 下选择动作 $a_n^t$ 的概率连乘 $\prod_{t=1}^{T_n} P_\theta(a_n^t \mid s_n^t)$。由于对数内连乘等于对数连加，梯度公式最终化简为**策略梯度（Policy Gradient）**：

$$\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log \prod_{t=1}^{T_n} P_\theta(a_n^t \mid s_n^t) = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \nabla \log P_\theta(a_n^t \mid s_n^t)$$

去掉梯度算子 $\nabla$ 即得到需最大化的目标函数 $\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \log P_\theta(a_n^t \mid s_n^t)$。由于以 $e$ 为底的 $\log$ 函数单调递增，该目标具有直观的物理意义：若某条轨迹总回报 $R(\tau^n) > 0$，则增大该轨迹中各个状态下采取对应动作的概率；若 $R(\tau^n) < 0$，则减小对应动作的概率。

![策略梯度最终公式推导及对数函数图像](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0006_00-09-18.jpg)
*图：轨迹概率分解、策略梯度最终公式及自然对数函数单调性示意图*

### 策略网络训练流程与 On-Policy 瓶颈

由于深度学习优化器默认最小化损失函数，只需在目标函数前加负号即可定义训练损失：

$$\text{Loss} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \log P_\theta(a_n^t \mid s_n^t)$$

以《超级玛丽》为例，可构建卷积神经网络输入当前游戏画面 $s_n^t$，最后一层输出 3 个神经元并经 Softmax 得到 `left`、`up`、`right` 三个动作的概率 $P_\theta(a_n^t \mid s_n^t)$。实际训练时，让当前策略网络按概率采样连续玩 $N$ 局游戏获得 $N$ 条轨迹与对应回报 $R(\tau^n)$，计算一个 batch 的 Loss 更新网络参数，然后再用更新后的网络重新玩游戏采集数据，如此循环往复。

这种采集数据的策略与待更新的策略为同一模型的训练范式称为 **On-Policy（同策略）**。它的致命瓶颈在于每更新一次参数后旧数据就必须丢弃并重新采样，导致大量时间耗费在环境交互与数据采集上、训练极其缓慢——这正是后文 PPO 算法要解决的核心问题。

![强化学习策略网络输入输出及轨迹奖励映射示意图](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0007_00-11-22.jpg)
*图：策略网络输入输出结构、轨迹回报采样与损失函数对应关系*

## 策略梯度的稳定性改进：折扣回报、基线与 Actor-Critic [12:09 - 15:53]

原始策略梯度直接用整条轨迹的总回报 $R(\tau^n)$ 给每一步动作加权，存在三处明显缺陷，需逐步修正：

1. **只统计当前动作之后的未来奖励**：某一步 $t$ 做出的动作只能影响它**之后**产生的奖励，无法改变它**之前**已经发生的奖励，因此不应把过去奖励算在当前动作头上。
2. **引入时间折扣因子 $\gamma$**：当前动作对未来奖励的影响会随步数增加逐步减弱（远期奖励更多由当时的新动作决定）。因此引入衰减因子 $\gamma < 1$，将整条轨迹总回报 $R(\tau^n)$ 替换为从当前时刻 $t$ 到轨迹结束 $T_n$ 的折扣未来回报 $R_t^n$：
   $$R(\tau^n) \to \sum_{t'=t}^{T_n} \gamma^{t'-t} r_{t'}^n = R_t^n$$
   梯度公式随之更新为 $\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R_t^n \nabla \log P_\theta(a_n^t \mid s_n^t)$。
3. **引入基线（Baseline）消除好坏局势偏差**：在**好的局势**下，无论做什么动作都可能获得正回报，此时所有动作概率都会被同步提高（只是较优动作涨得稍多），导致收敛缓慢；在**坏的局势**下，所有动作都会拿到负回报，同样不利于区分相对优劣。如果在回报中减去一个与当前状态相关的基线 $B(s_n^t)$，就能使相对更好的动作获得正权值、相对较差的动作获得负权值，大幅加快训练：
   $$\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \left(R_t^n - B(s_n^t)\right) \nabla \log P_\theta(a_n^t \mid s_n^t)$$

为了准确估计基线 $B(s_n^t)$，需要额外引入一个神经网络，由此构成 **Actor-Critic 算法**框架：负责执行动作的策略网络称为 **Actor**（犹如体操运动员），负责评估状态与动作好坏的打分网络称为 **Critic**（犹如裁判）。

![强化学习策略梯度公式推导及基线函数对优势估计的柱状图对比](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0010_00-15-30.jpg)
*图：折扣未来回报 $R_t^n$ 与基线 $B(s_n^t)$ 的公式演进及好坏局势下的动作权重对比*

## 价值函数、优势函数与广义优势估计（GAE） [15:53 - 22:57]

### 动作价值、状态价值与优势函数

即使改用折扣回报 $R_t^n$，它依然来自单条轨迹的随机采样；单次采样方差极大，而通过无限次采样来逼近真实期望又难以实现。为此引入两个期望估值函数与优势函数：

- **动作价值函数（Action Value Function）$Q_\theta(s, a)$**：在状态 $s$ 下做出动作 $a$ 后预期获得的回报。
- **状态价值函数（State Value Function）$V_\theta(s)$**：在状态 $s$ 下遵循当前策略（无论最终选哪个动作）预期获得的回报，即状态本身的平均价值。
- **优势函数（Advantage Function）$A_\theta(s, a)$**：在状态 $s$ 下做出特定动作 $a$ 相对于该状态期望平均回报的超额优势，恰好对应前文 $R_t^n - B(s_n^t)$ 的思想：
  $$A_\theta(s, a) = Q_\theta(s, a) - V_\theta(s)$$

利用一步状态转移关系，在状态 $s_t$ 执行动作 $a$ 会获得固定即时奖励 $r_t$ 并转移到下一状态 $s_{t+1}$，因此有 $Q_\theta(s_t, a) = r_t + \gamma V_\theta(s_{t+1})$。将其代入优势函数可得：

$$A_\theta(s_t, a) = r_t + \gamma V_\theta(s_{t+1}) - V_\theta(s_t)$$

这一步代换将原本需要同时训练 $Q_\theta$ 和 $V_\theta$ 两个价值网络，简化为**只需训练一个状态价值网络 $V_\theta(s)$**。

### 多步采样展开与偏差-方差权衡

对后续步骤的动作与奖励继续进行采样（$V_\theta(s_{t+1}) \approx r_{t+1} + \gamma V_\theta(s_{t+2})$），可以得到不同采样步数的优势估计：

$$\begin{aligned}
A_\theta^1(s_t, a) &= r_t + \gamma V_\theta(s_{t+1}) - V_\theta(s_t) \\
A_\theta^2(s_t, a) &= r_t + \gamma r_{t+1} + \gamma^2 V_\theta(s_{t+2}) - V_\theta(s_t) \\
A_\theta^3(s_t, a) &= r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \gamma^3 V_\theta(s_{t+3}) - V_\theta(s_t) \\
&\;\;\vdots \\
A_\theta^T(s_t, a) &= r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \gamma^3 r_{t+3} + \dots + \gamma^T r_T - V_\theta(s_t)
\end{aligned}$$

多步估计存在明显的**偏差-方差权衡**：
- **采样步数越多**：对环境真实奖励依赖越大，**方差越大**，但减少了估值网络的误差累积，**偏差越小**；
- **采样步数越少**：更多部分由 $V_\theta$ 直接估算期望，**方差越小**，但价值函数估算不准带来的**系统偏差越大**。

![多步优势函数的展开公式及偏差-方差权衡示意图](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0012_00-20-09.jpg)
*图：多步优势函数展开及步数选择对偏差与方差的影响*

### TD 残差与广义优势估计（GAE）

为使表达式更简洁，定义第 $t$ 步的 **TD 残差 $\delta_t^V$**，表示在 $t$ 时刻执行特定动作带来的单步优势：

$$\delta_t^V = r_t + \gamma V_\theta(s_{t+1}) - V_\theta(s_t)$$

用 $\delta^V$ 改写各步优势函数，各中间项恰好两两抵消：

$$A_\theta^1(s_t, a) = \delta_t^V, \quad A_\theta^2(s_t, a) = \delta_t^V + \gamma \delta_{t+1}^V, \quad A_\theta^3(s_t, a) = \delta_t^V + \gamma \delta_{t+1}^V + \gamma^2 \delta_{t+2}^V$$

![基于TD残差δ的优势函数递推展开公式](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0013_00-20-40.jpg)
*图：基于 TD 残差 $\delta^V$ 的多步优势函数递推化简*

面对采样几步的选择困境，**GAE（Generalized Advantage Estimation，广义优势估计）**的思路是「全都要」——为 1 步、2 步、3 步乃至无穷步优势估计分配以超参数 $\lambda$ 指数衰减的权重并求和（例如 $\lambda = 0.9$ 时，各步权重依次为 $0.1, 0.09, 0.081, \dots$）：

$$A_\theta^{GAE}(s_t, a) = (1 - \lambda)\left(A_\theta^1 + \lambda A_\theta^2 + \lambda^2 A_\theta^3 + \dots\right)$$

![广义优势估计（GAE）的数学公式及λ=0.9时的展开示例](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0014_00-21-11.jpg)
*图：广义优势估计（GAE）加权组合公式及 $\lambda=0.9$ 展开示例*

将 $\delta_{t+b}^V$ 代入并利用等比数列求和公式化简，最终得到平衡了偏差与方差的 GAE 紧凑表达式与策略梯度优化目标：

$$A_\theta^{GAE}(s_t, a) = \sum_{b=0}^{\infty} (\gamma \lambda)^b \delta_{t+b}^V$$

$$\text{优化目标（最大化）：}\quad \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta^{GAE}(s_n^t, a_n^t) \nabla \log P_\theta(a_n^t \mid s_n^t)$$

在具体网络实现上，状态价值函数（Critic）通常与策略网络（Actor）共享主干网络参数，仅在最后一层分开——价值网络只需输出一个标量值表示当前状态的价值 $V_\theta(s)$。训练价值网络时，直接统计当前步至轨迹结束所有奖励按 $\gamma$ 衰减的累积和作为拟合目标（label）即可。

![GAE的无穷级数求和公式及策略梯度损失函数公式](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0015_00-22-13.jpg)
*图：GAE 无穷级数闭式表达式与结合 GAE 后的策略梯度优化目标*

## PPO 算法核心：Off-Policy、重要性采样与概率约束 [22:57 - 31:00]

### On-Policy 与 Off-Policy 对比

针对 On-Policy 样本无法复用导致训练极慢的问题，若能使用独立的**参考模型（旧策略）**采集数据，并让待训练模型利用同一批数据反复更新多次，即可显著提升训练效率，这种范式称为 **Off-Policy（异策略）**。

![On Policy与Off Policy的对比流程图](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0016_00-23-15.jpg)
*图：On-Policy 与 Off-Policy 训练采集流程图对比*

可以用「老师教育小明」的例子直观理解两者差异：
- **On-Policy**：老师表扬或批评小明，小明根据反馈调整自己的言行策略。
- **Off-Policy**：其他同学也可以旁听老师对小明的表扬或批评来调整自己的行为，但调整幅度必须结合自己与小明的概率差异——比如老师批评小明上课玩手机，若你玩手机的概率是小明的 $2$ 倍，就应该以小明的 $2$ 倍力度改正；若概率比小明低，则相应少调整一些。

### 重要性采样（Importance Sampling）

将上述直觉转化为严格数学工具即为**重要性采样**。若要计算 $f(x)$ 在分布 $p(x)$ 下的期望，却只希望从分布 $q(x)$ 中采样，可通过同乘同除 $q(x)$ 改写期望形式：

$$\begin{aligned}
E(f(x))_{x \sim p(x)} &= \sum_x f(x) \cdot p(x) \\
&= \sum_x f(x) \cdot p(x) \frac{q(x)}{q(x)} \\
&= \sum_x f(x) \frac{p(x)}{q(x)} \cdot q(x)
\end{aligned}$$

由此只需从 $q(x)$ 中采样 $n$ 条样本计算 $f(x)\frac{p(x)}{q(x)}$ 的均值，即可等效估计 $p(x)$ 分布下 $f(x)$ 的期望。

![重要性采样的数学推导公式](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0017_00-25-19.jpg)
*图：重要性采样的数学变换推导*

### Off-Policy 策略梯度化简

将重要性采样引入 GAE 策略梯度中：用参考策略 $\theta'$ 采样并计算其对应的优势函数 $A_{\theta'}^{GAE}(s_n^t, a_n^t)$，乘以新旧策略概率比值 $\frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)}$ 来更新目标策略 $\theta$，再利用对数导数技巧 $\nabla \log f(x) = \frac{\nabla f(x)}{f(x)}$ 消去分子分母的 $P_\theta$：

$$\begin{aligned}
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta^{GAE}(s_n^t, a_n^t) \nabla \log P_\theta(a_n^t \mid s_n^t) &= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{GAE}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} \nabla \log P_\theta(a_n^t \mid s_n^t) \\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{GAE}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} \frac{\nabla P_\theta(a_n^t \mid s_n^t)}{P_\theta(a_n^t \mid s_n^t)} \\
&= \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{GAE}(s_n^t, a_n^t) \frac{\nabla P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)}
\end{aligned}$$

去掉梯度算子 $\nabla$ 并在最前面加上负号，即可将原本一次性使用的采样数据变为可多次复用的训练损失函数。

![策略梯度公式的完整推导过程，利用对数导数技巧化简](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0019_00-27-23.jpg)
*图：结合重要性采样与对数导数技巧的 Off-Policy 策略梯度化简过程*

### 新旧策略分布约束：KL 散度与 PPO2 Clip 机制

Off-Policy 重要性采样存在一个前提限制：**参考策略 $\theta'$ 与待训练策略 $\theta$ 的动作概率分布不能相差太大**。仍用师生例子类比：如果一位好学生去听老师对经常交白卷的差生的批评（「考试不要交白卷」）或表扬（「这节课没听讲但没骂老师」），这些反馈对好学生毫无价值，因为好学生交白卷和骂老师的概率本就是 $0$；只有参考与自身水平相近的对象才有指导意义。

为此，PPO 提出了两种限制策略更新幅度的损失函数形式：

1. **PPO（KL 散度惩罚，`Loss_ppo`）**：利用量化两个概率分布差异的 KL 散度（两分布完全一致时 KL 为 $0$，差异越大 KL 越大）作为正则项，并用超参数 $\beta$ 调节约束强度：
   $$\text{Loss}_{ppo} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta'}^{GAE}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)} + \beta \, KL(P_\theta, P_{\theta'})$$
2. **PPO2（Clip 截断机制，`Loss_ppo2`）**：用截断函数 $\mathrm{clip}$ 替代 KL 散度，并对原始项与截断项取最小值 $\min$：
   $$\text{Loss}_{ppo2} = -\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \min\left(A_{\theta'}^{GAE}(s_n^t, a_n^t) \frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)},\ \mathrm{clip}\left(\frac{P_\theta(a_n^t \mid s_n^t)}{P_{\theta'}(a_n^t \mid s_n^t)}, 1-\varepsilon, 1+\varepsilon\right) A_{\theta'}^{GAE}(s_n^t, a_n^t)\right)$$
   - 其中 $\mathrm{clip}$ 函数将概率比值 $\frac{P_\theta}{P_{\theta'}}$ 限制在 $[1-\varepsilon, 1+\varepsilon]$ 区间内：在区间内返回原值，小于 $1-\varepsilon$ 则返回 $1-\varepsilon$，大于 $1+\varepsilon$ 则返回 $1+\varepsilon$。
   - 以 $\varepsilon = 0.2$ 为例：当优势 $A_{\theta'}^{GAE} > 0$ 时，优化方向是增大 $P_\theta$，但增大到 $1.2 P_{\theta'}$ 后即被截断，不再继续放大；当优势 $A_{\theta'}^{GAE} < 0$ 时，优化方向是减小 $P_\theta$，但减小到 $0.8 P_{\theta'}$ 后同样停止继续惩罚，从而稳健地防止新旧策略偏离过大。

![PPO损失函数公式及其引入Clip机制后的变体Loss_ppo2](/coursenotes/rethinkfun-llm-training/l03-ppo-rl/kf_0020_00-29-27.jpg)
*图：PPO 损失函数（`Loss_ppo` KL 散度约束与 `Loss_ppo2` Clip 截断变体）*

视频最后预告，下一期将深入 Hugging Face 强化学习源码，讲解如何将 PPO 算法实际应用于大语言模型的强化学习训练。

## 要点回顾

- **基础建模**：强化学习通过 Agent 与 Environment 交互采集 Trajectory $\{s_0, a_0, \dots\}$，以概率分布形式学习 Policy $\pi$（兼顾探索与输出多样性），并追求长期累积 Return 最大化。
- **策略梯度（PG）**：利用 log-trick 将回报期望梯度转化为采样均值形式 $\frac{1}{N}\sum\sum R(\tau^n)\nabla \log P_\theta(a_n^t \mid s_n^t)$，通过正回报提高概率、负回报降低概率来更新策略网络。
- **Actor-Critic 与 GAE**：用折扣未来回报 $R_t^n$ 替代整条轨迹回报并减去状态基线 $B(s_n^t)$；进一步利用 $V_\theta(s)$ 估算优势函数 $A_\theta$，结合 TD 残差 $\delta_t^V$ 与系数 $\lambda$ 构造 GAE（$A_\theta^{GAE} = \sum_{b=0}^{\infty}(\gamma\lambda)^b\delta_{t+b}^V$），同时平衡多步估计的偏差与方差。
- **重要性采样实现 Off-Policy**：用参考策略 $\theta'$ 采集样本并计算优势 $A_{\theta'}^{GAE}$，配合概率比 $\frac{P_\theta}{P_{\theta'}}$ 让同一批数据可多次复用训练，打破 On-Policy 的采样效率瓶颈。
- **PPO 约束更新**：为保证重要性采样有效，必须限制 $P_\theta$ 与 $P_{\theta'}$ 差异过远——`Loss_ppo` 采用显式 KL 散度惩罚 $\beta \, KL(P_\theta, P_{\theta'})$，`Loss_ppo2` 则通过 $\mathrm{clip}(\frac{P_\theta}{P_{\theta'}}, 1-\varepsilon, 1+\varepsilon)$ 与 $\min$ 截断实现稳定更新。

## 视频来源

https://www.bilibili.com/video/BV1iz421h7gb
