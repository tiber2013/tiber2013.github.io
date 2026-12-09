---
title: "第 20 讲 · Princeton Intro to Robotics (Fall 2026) | Lecture 20: Reinforcement Learning 笔记"
description: "Princeton 机器人学导论（Fall 2026） 中文图文笔记"
---

# Princeton Intro to Robotics (Fall 2026) | Lecture 20: Reinforcement Learning 笔记

> **Princeton 机器人学导论（Fall 2026） · L20** ｜ 77 分钟 ｜ [原视频](https://www.youtube.com/watch?v=JuEKtDxZTUs)

## 核心结论

本节课从模仿学习的局限出发，引出强化学习（Reinforcement Learning, RL）的“试错学习”范式：智能体通过与环境交互获得奖励，并直接优化策略。课程重点推导了无模型（model-free）的策略梯度（policy gradient）方法，核心是“策略梯度 log 技巧”，它把对未知动力学的梯度转化为对策略网络可计算的梯度。工程实践上，讲者以 PPO 和足式机器人运动控制为案例，说明快速 GPU 仿真、课程式训练、奖励塑形和域随机化是 sim-to-real 成功的关键配方。

## 一、机器人学习分类与模仿学习的瓶颈 [00:02 - 03:48]

课程开始回顾机器人学习分类：一类是模仿学习（imitation learning），从专家演示中学习，包括行为克隆（behavior cloning）和逆强化学习（inverse reinforcement learning）；另一类是强化学习，通过试错学习。RL 又可分成无模型 RL 和基于模型 RL，这里的“模型”特指动力学模型：是否显式预测动作后果。本节课主要讲无模型 RL，尤其是策略梯度方法；下一讲会涉及世界模型（world models）。

![机器人学习分类图：模仿学习（行为克隆、逆强化学习）与强化学习（无模型、基于模型）的层级结构](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0001_00-01-17.jpg)
图注：机器人学习分类图，模仿学习包含行为克隆与逆强化学习，强化学习包含无模型与基于模型两类。

模仿学习有两个根本问题。第一，策略性能受限于专家演示的水平，无法超越专家；第二，有些演示很难获得。讲者以人形机器人行走为例：用人形机器人做遥操作本身就要求操作者已经会让机器人不摔倒，存在“鸡生蛋、蛋生鸡”的困难。RL 想解决的就是：能否在没有显式人类监督的情况下，自动发现策略或控制器。

## 二、强化学习：试错学习与典型应用 [04:02 - 12:22]

讲者用倒车入库的汽车例子说明 RL 的基本循环：汽车初始策略很随机，在仿真中不断碰撞；奖励与离目标停车位的距离有关，碰撞则有惩罚。第 6 次尝试时汽车行为还很荒谬；1 万次、2 万次尝试后逐渐朝目标移动；约 10 万次尝试后开始能避障并完成类似 K  turn 的机动；最终在数十万次 episode 量级后，能够从不同初始位置可靠地停入目标位。这个例子说明 RL 是试错学习：策略在交互中变好，但样本需求可能非常大。

![强化学习中智能体与环境交互的状态、控制输入和成本循环示意图](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0002_00-05-54.jpg)
图注：RL 中智能体在状态 $x_t$ 下给出控制输入 $u_t$，环境转移到新状态 $x_{t+1}$ 并给出成本 $c_t$；学习目标是状态/传感测量到动作的策略。

在深度 RL 中，策略通常用神经网络参数化，输入是观测，输出是动作；目标是通过调整网络参数来最大化期望累积奖励（或在最优控制语境下最小化成本）。讲者提到 RL 的思想可追溯到 20 世纪 80 年代的时间差分学习（temporal difference learning），近十余年因 DeepMind 的 Atari 游戏工作而复兴。AlphaGo 是更偏基于模型的案例，因为围棋动力学已知、状态无不确定性。机器人领域则有 Google Arm Farm：多台机械臂持续试错学习抓取和放置，甚至处理可变形物体；RL 还能产生难以手工设计的“涌现行为”，例如先把聚集物体拨开再抓取。

![强化学习主题幻灯片，展示Nature杂志封面，标题为'ALL SYSTEMS GO'，内容关于AlphaGo击败人类围棋冠军](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0003_00-08-13.jpg)
图注：AlphaGo 登上 Nature 封面的幻灯片；讲者用它说明 RL 在公众视野中的突破，并指出围棋动力学已知，因此 AlphaGo 更偏基于模型的方法。

## 三、RL 与监督学习的区别及在机器人中的定位 [12:29 - 17:19]

RL 通常比监督学习困难得多。监督学习的数据由外部提供，智能体不控制数据采集；RL 中智能体自己通过试错收集数据，当前动作会显著影响未来看到的数据。因此算法必须显式或隐式地推理动力学：现在一个坏动作可能导致未来坏结果。更根本的挑战是信用分配（credit assignment）：观察到坏结果时，要判断过去哪一步动作导致了它；坏决策可能很久之后才显现，且可能已无法挽回。

![强化学习与监督学习对比的幻灯片，列出RL的三大特点：试错收集数据、动态影响、信用分配](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0005_00-14-02.jpg)
图注：RL 与监督学习对比幻灯片，列出 RL 的三个特点：试错收集数据、动作影响未来数据、需要解决信用分配。

课堂提问问到：RL 是建立在已有控制器之上，还是从零寻找控制器？讲者回答取决于应用。当前操作领域的常见做法是先用模仿学习/行为克隆在大规模遥操作数据上训练通用策略，再用 RL 在特定任务上微调，把成功率从约 95% 提升到 99% 或满足吞吐要求；而足式运动控制通常在仿真中从零训练，因为仿真快、不受真实世界采样速度限制。RL 的力量在于发现难以手工设计的策略，深度 RL 还能原生处理视觉等高维输入；但试错学习必须有安全落地方式：要么在仿真中做，要么在真实世界中具备安全保证。

## 四、MDP 形式化与目标函数 [17:25 - 25:52]

RL 通常用马尔可夫决策过程（Markov Decision Process, MDP）形式化。状态记为 $s_t$，对应控制课程中的 $x_t$；动作或控制输入记为 $a_t$。一个 MDP 由以下要素指定：

- 状态空间 $\mathcal S$；
- 动作空间 $\mathcal A$；
- 动力学 $p(s_{t+1}\mid s_t,a_t)$；
- 初始状态分布 $p(s_0)$；
- 奖励函数 $ S\times\mathcal A\to\mathbb R$，即 $r(s_t,a_t)$。

这些动力学不假设已知：基于模型的方法会学习或近似它，无模型方法则直接学策略。目标是找策略（控制器），在给定时间范围上最大化期望奖励：

$$
\max_\pi \sum_{t=0}^{T}\mathbb E\left[r(s_t,a_t)\right]
$$

折扣版本为：

$$
\max_\pi \sum_{t=0}^{T}\mathbb E\left[\gamma^t r(s_t,a_t)\right],\qquad \gamma\in(0,1]
$$

![MDPs的目标定义：最大化期望回报的优化公式及折扣版本](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0006_00-21-42.jpg)
图注：MDP 目标函数幻灯片：策略 $\pi(a_t\mid s_t)$ 将状态映射为动作分布，目标是最大化期望累积奖励，并给出折扣版本。

课程选择随机策略 $\pi(a_t\mid s_t)$：对每个状态输出动作分布，运行时从中采样动作。虽然对任意 MDP 都存在确定性最优策略，但随机策略让算法推导更方便。折扣因子 $\gamma$ 用于避免无限时间范围下奖励求和发散，并让算法更关注近期奖励：$t$ 小则 $\gamma^t$ 大，$t$ 大则 $\gamma^t$ 小。

实际中机器人往往不知道精确状态，因此有部分可观测马尔可夫决策过程（Partially Observable Markov Decision Process, POMDP）：观测模型为 $p(o_t\mid s_t)$，类似贝叶斯滤波中的传感器模型。RL 中常忽略 MDP 与 POMDP 的区别，直接把状态和观测视为等价，例如把相机图像序列当作状态，并假设其转移近似马尔可夫。讲者也指出这与 LQR 的设置相似，区别是不再假设已知动力学和代价函数，而是通过交互或仿真改进策略。

![POMDP（部分可观测马尔可夫决策过程）幻灯片，包含观测公式和RL中状态与观测的区分说明](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0007_00-24-15.jpg)
图注：POMDP 幻灯片：观测由 $p(o_t\mid s_t)$ 生成；RL 中常把状态与观测等同，例如把相机图像序列当作状态。

## 五、策略梯度的总体框架 [26:47 - 35:59]

策略梯度算法的高层结构是：初始化策略 $\pi_\theta$（例如权重为 $\theta$ 的神经网络）；与环境交互，估计期望累积奖励对 $\theta$ 的梯度；沿梯度方向更新策略。用公式写就是：

$$
\theta \leftarrow \theta + \lambda \nabla_\theta J(\theta)
$$

其中 $\lambda$ 是学习率，$J(\theta)$ 是策略 $\pi_\theta$ 的期望累积奖励。

![黑板上手写Policy Gradient算法步骤：初始化策略π_θ（神经网络权重θ）及估计梯度](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0008_00-28-05.jpg)
图注：黑板上的策略梯度算法框架：初始化策略 $\pi_\theta$（神经网络权重 $\theta$），然后估计梯度并更新。

形式化地，令轨迹为

$$
\tau=(s_0,a_0,s_1,a_1,\dots,s_T,a_T),
$$

目标是

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta(\tau)}\left[\sum_{t=0}^{T}r(s_t,a_t)\right],
$$

并寻找

$$
\theta^\star=\arg\max_\theta J(\theta).
$$

这里期望有两个随机性来源：动力学的随机性，以及随机策略本身。轨迹 $\tau$ 从 $p_\theta(\tau)$ 中采样；策略梯度方法要估计 $\nabla_\theta J(\theta)$，然后做梯度上升。讲者用示意图说明：高奖励轨迹对应的动作应被提高概率，低奖励轨迹对应的动作应被降低概率。

![强化学习目标函数及轨迹定义，包含策略采样和轨迹符号表示](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0010_00-34-28.jpg)
图注：目标函数写成轨迹期望形式，轨迹 $\tau$ 由状态-动作序列组成；策略梯度希望提高高奖励轨迹中动作的概率。

## 六、为什么有限差分不可行 [36:00 - 40:48]

最直接的想法是用蒙特卡洛估计 $J(\theta)$：

$$
J(\theta)\approx \frac1N\sum_{i=1}^{N}\sum_{t=0}^{T}r(s_{t,i},a_{t,i}),
$$

其中 $i$ 索引第 $i$ 条轨迹/episode。然后通过有限差分（finite differences）估计梯度：对每个策略参数维度加一个小扰动 $\epsilon$，分别执行策略，观察累积奖励变化，从而数值估计该维度梯度。

![最优策略定义及目标函数J(θ)的蒙特卡洛估计方法](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0011_00-38-18.jpg)
图注：目标函数 $J(\theta)$ 的蒙特卡洛估计，以及“通过有限差分数值估计梯度”的板书；讲者随后指出这在神经网络策略下不可行。

问题在于策略参数维度。若策略是神经网络，参数可能有数百万、数亿甚至数十亿个；有限差分需要对每个维度分别扰动并 rollout，计算量完全不可行。因此需要更优雅、样本效率更高的梯度估计方法，这就是策略梯度方法的核心。

## 七、策略梯度 log 技巧与轨迹概率分解 [41:02 - 56:05]

把 $J(\theta)$ 写成积分：

$$
J(\theta)=\int p_\theta(\tau)R(\tau)\,d\tau,
\qquad
R(\tau)=\sum_{t=0}^{T}r(s_t,a_t).
$$

直接求梯度会碰到 $\nabla_\theta p_\theta(\tau)$，而 $p_\theta(\tau)$ 同时包含未知动力学和策略，难以计算。关键恒等式是“策略梯度 log 技巧”（policy gradient log trick，也称 REINFORCE trick）：

$$
\nabla_\theta p_\theta(\tau)
=p_\theta(\tau)\frac{\nabla_\theta p_\theta(\tau)}{p_\theta(\tau)}
=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau).
$$

![黑板上展示了策略梯度技巧（Policy gradient trick）的推导公式](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0012_00-44-40.jpg)
图注：黑板上的策略梯度 log 技巧：$\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)$，这是整个推导的关键代数恒等式。

于是

$$
\nabla_\theta J(\theta)
=\int \nabla_\theta p_\theta(\tau)R(\tau)\,d\tau
=\int p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)R(\tau)\,d\tau,
$$

即

$$
\nabla_\theta J(\theta)
=\mathbb E_{\tau\sim p_\theta(\tau)}
\left[\nabla_\theta\log p_\theta(\tau)R(\tau)\right].
$$

接下来分解 $p_\theta(\tau)$。按官方 notes 的写法：

$$
p_\theta(\tau)
=p(s_0)\prod_{t=0}^{T}\pi_\theta(a_t\mid s_t)p(s_{t+1}\mid s_t,a_t).
$$

课堂上学生指出索引问题后，讲者把动态项修正为 $p(s_t\mid s_{t-1},a_{t-1})$ 的形式；这只是索引平移，不影响核心结论。取对数后，乘积变成求和：

$$
\log p_\theta(\tau)
=\log p(s_0)
+\sum_{t=0}^{T}\left[\log\pi_\theta(a_t\mid s_t)
+\log p(s_{t+1}\mid s_t,a_t)\right].
$$

![策略梯度推导中的轨迹概率分解与目标函数梯度公式](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0014_00-51-03.jpg)
图注：轨迹概率分解与策略梯度目标：$p_\theta(\tau)$ 由初始分布、策略项和动力学项相乘得到，梯度中最终只保留策略项。

对 $\theta$ 求梯度时，初始状态分布 $p(s_0)$ 与动力学 $p(s_{t+1}\mid s_t,a_t)$ 都不依赖 $\theta$，因此它们的梯度为零，只剩下：

$$
\nabla_\theta\log p_\theta(\tau)
=\sum_{t=0}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

代回期望：

$$
\nabla_\theta J(\theta)
=\mathbb E_{\tau\sim p_\theta(\tau)}
\left[
\left(\sum_{t=0}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right)
R(\tau)
\right].
$$

![策略梯度定理的完整推导结果与对数概率梯度展开](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0016_00-58-43.jpg)
图注：策略梯度定理的完整结果：对数轨迹概率的梯度只剩策略网络项，动力学项被消去，因此无需对动力学建模。

这就是策略梯度的妙处：原本需要对未知动力学求梯度，现在只需要对策略网络求梯度 $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$，这是神经网络反向传播可以显式计算的东西。代价是期望仍要对轨迹采样，但可以用蒙特卡洛近似。

## 八、REINFORCE 算法与步长/PPO [56:05 - 64:22]

用 $N$ 条 rollout 近似期望，得到 REINFORCE 策略梯度算法：

$$
\nabla_\theta J(\theta)
\approx
\frac1N\sum_{i=1}^{N}
\left(
\sum_{t=0}^{T}\nabla_\theta\log\pi_\theta(a_{t,i}\mid s_{t,i})
\right)
\left(
\sum_{t=0}^{T}r(s_{t,i},a_{t,i})
\right).
$$

算法步骤：

1. 用当前策略 $\pi_\theta$ 采样 $N$ 条轨迹 $\{\tau_i\}_{i=1}^N$；
2. 用上式估计 $\nabla_\theta J(\theta)$；
3. 更新 $\theta\leftarrow\theta+\lambda\nabla_\theta J(\theta)$；
4. 重复直到收敛。

![黑板上展示了目标函数最大化、奖励累加公式以及估计梯度的目标](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0013_00-48-30.jpg)
图注：黑板上整理出的目标：最大化 $J(\theta)$，用采样轨迹的奖励和估计梯度；REINFORCE 就是把该估计代入梯度上升。

讲者特别强调步长 $\lambda$ 的重要性。在监督学习中学习率重要，但在 RL 中更关键：步长过大会导致策略更新过猛，得到很差的策略；差策略会产生差数据，例如所有轨迹奖励都很低，然后可能无法恢复。实践中常用近端策略优化（Proximal Policy Optimization, PPO）：它控制每步策略更新的幅度，对过大的更新进行裁剪，使更新有界。PPO 在机器人领域尤其常用。

## 九、PPO 在足式运动控制中的案例 [64:31 - 66:28]

讲者以双足机器人参数化运动控制的 PPO 工作为案例。早期（约 2020 年）的演示已经能走，但还不够惊艳；约 2022 年之后进展迅速。整体流程是：在仿真中做策略梯度更新，随机化大量参数，然后把学习到的策略部署到真实机器人上。

![PPO用于双足机器人运动控制的伯克利研究论文展示](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0017_01-04-43.jpg)
图注：PPO 用于双足机器人运动控制的论文幻灯片；讲者以此说明策略梯度在足式运动中的典型应用。

这类任务无法在真实世界直接做数百万次摔倒试验，因此必须在仿真中训练。接下来几个工程要素决定了它能否真正落地。

## 十、快速仿真与课程式训练 [66:00 - 68:24]

第一要素是快速仿真。传统机器人仿真器不利用 GPU；这项工作使用 NVIDIA Isaac Gym，用 GPU 并行仿真数千个机器人，从而并行产生大量 rollout，快速估计策略梯度并更新。这样训练时间从不可行变为分钟级。

![使用NVIDIA Isaac Gym进行快速并行机器人仿真的介绍](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0018_01-07-39.jpg)
图注：快速仿真幻灯片：NVIDIA Isaac Gym 用 GPU 并行仿真数千个机器人，为 PPO 提供大量并行 rollout。

第二要素是课程式训练（curriculum-based training）。复杂任务直接学很难，因此先让机器人学平地行走，再逐步增加地形不平整度，持续提高难度。直觉是：学会简单任务后，策略更容易适应稍难任务，最终能处理复杂地形；若一开始就训练困难地形，RL 算法可能学不动。

![大规模并行仿真中机器人在递增复杂度地形上训练的场景](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0004_00-11-31.jpg)
图注：课程式训练示意图：创建复杂度递增的地形，让机器人从简单地形逐步过渡到复杂地形。

## 十一、奖励塑形与域随机化 [68:24 - 72:28]

第三要素是奖励塑形（reward shaping）。原则上策略梯度可以处理稀疏奖励：成功给 1，失败给 0。但稀疏奖励效率极低，机器人只有成功时才收到信号。更有效的是密集/非稀疏奖励：只要有一点进展就给奖励，不必等到 episode 结束。该论文的奖励由 9 个加权项组合而成。讲者指出，仔细调节奖励不仅影响学习速度，也影响运动是否自然；稀疏奖励可能学出各种“古怪”的移动方式。

第四要素、也是最重要的实现点是 sim-to-real 迁移。仿真与真实存在差距，常用方法是域随机化（domain randomization）：在仿真中随机化摩擦、质量、惯量、碰撞参数等；该论文还随机化摩擦、传感器噪声和随机推扰。其直觉是：如果策略对仿真中大量随机变化都鲁棒，而真实世界可看作这些参数的一个实例，那么策略也有望在真实世界工作。训练后的策略可以零样本（zero-shot）部署到真实机器人，无需额外微调。

![Sim-to-real transfer真实环境中四足机器人策略测试场景](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0019_01-12-01.jpg)
图注：sim-to-real 迁移：在真实机器人上测试仿真中训练的策略；域随机化让策略对仿真参数变化鲁棒，从而提高真实迁移成功率。

## 十二、从运动控制到操作与 VLA [72:28 - 75:44]

讲者展示 NVIDIA Sonic 的近期演示：可以用不考虑动力学的简单运动学规划器给出路点，RL 策略作为跟踪控制器跟踪这些路点；也可以实时跟踪人类演示的动作；还可以由视觉-语言-动作模型（Vision-Language-Action, VLA）给出夹爪路点，RL 负责全身控制，让机器人移动身体把夹爪带到目标位置完成抓取或操作。这说明 RL 策略可以成为底层全身控制器，与上层规划/VLA 组合。

![OpenAI的Rubik's Cube机器人手持魔方的特写画面](/coursenotes/princeton-robotics-2026/l20-reinforcement-learning/kf_0020_01-15-18.jpg)
图注：OpenAI 的魔方机器人特写；讲者用它说明操作任务也尝试过“仿真训练 + 域随机化 + 真机部署”的类似流程，但操作比运动控制更难。

操作任务比运动控制更难迁移。运动控制的接触动力学相对简单；操作中物体几何形状多变、摩擦等动力学参数多变，可变形物体又长期难以仿真。OpenAI 在 2018—2019 年用类似流程做过魔方和灵巧手演示，但操作领域尚未像足式运动那样普遍成功。讲者总结：RL 在仿真中加域随机化的配方在运动控制上已成为当前主流，人们仍在努力把它推广到操作。

## 十三、延伸阅读

讲者推荐：Sutton 与 Barto 的经典教材《Reinforcement Learning: An Introduction》；课程参考书《Principles of Robot Autonomy》第 18 章；以及春季课程 COS 435: Intro to Reinforcement Learning，可系统学习 RL 理论与算法。

## 十四、要点回顾

- 模仿学习受限于专家水平且演示难获取；RL 通过试错自动发现策略。
- MDP 由状态空间、动作空间、动力学、初始分布和奖励函数定义；目标是最大化期望累积奖励，常用折扣因子。
- 随机策略 $\pi_\theta(a_t\mid s_t)$ 便于算法推导；实际运行时从策略分布采样动作。
- 有限差分估计梯度对神经网络策略不可行，因为参数量巨大。
- 策略梯度 log 技巧把 $\nabla_\theta p_\theta(\tau)$ 变成 $p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)$。
- 轨迹概率分解并取对数后，对 $\theta$ 求梯度只剩策略项，动力学项消失。
- REINFORCE 用采样轨迹估计梯度：$\nabla_\theta J\approx\frac1N\sum_i(\sum_t\nabla_\theta\log\pi_\theta)(\sum_t r)$。
- 步长过大会导致差策略和差数据，PPO 通过裁剪控制更新幅度。
- 足式运动落地四要素：GPU 快速仿真、课程式训练、奖励塑形、域随机化。
- 操作任务因接触、物体几何、摩擦和可变形物体仿真困难，sim-to-real 仍更具挑战。

## 视频来源

https://www.youtube.com/watch?v=JuEKtDxZTUs
