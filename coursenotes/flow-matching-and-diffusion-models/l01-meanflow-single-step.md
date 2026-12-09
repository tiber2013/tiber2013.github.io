---
title: "第 1 讲 · 单步生成模型的兴起（MeanFlow）"
description: "Flow Matching 与扩散模型专题合集 中文图文笔记"
---

# Flow Matching and Diffusion Models L01：单步生成模型的兴起（MeanFlow）

> **Flow Matching 与扩散模型专题合集 · L01** ｜ 10 分钟 ｜ [原视频](https://www.youtube.com/watch?v=swKdn-qT47Q)

## 核心结论

扩散模型与基于流的模型（Flow-based models）通过学习随时间变化的速度场，将先验噪声分布变换为复杂的数据分布，但在实际弯曲的速度场中，推理通常需要借助欧拉法（Euler Method）或 RK2/RK4 等常微分方程（ODE）求解器进行多步迭代采样，存在计算开销与生成精度的权衡。**MeanFlow** 提出不再预测特定时刻的瞬时速度 $v_\theta(z_t, t)$，而是直接建模任意时间区间 $[t_{\mathrm{start}}, t_{\mathrm{end}}]$ 内的**平均速度** $u_\theta(z_t, t_{\mathrm{end}}, t_{\mathrm{start}})$，从而在推理时仅需一次前向传播（设 $t_{\mathrm{start}}=0, t_{\mathrm{end}}=1$）即可完成单步样本生成。为解决平均速度积分定义难以直接作为训练目标的问题，MeanFlow 通过对积分等式求时间导数推导出 **MeanFlow 恒等式**，并利用雅可比-向量积（Jacobian-Vector Product, JVP）在不显式构造完整雅可比矩阵的前提下高效计算全导数。最终模型仅通过带停止梯度（stop-gradient）的简单均方回归损失即可从头训练，无需预训练、知识蒸馏或课程学习等复杂训练技巧，并在单步生成任务中展现出优越的 FID 与训练计算效率表现。

## 生成建模核心任务与流模型基础 [00:00 - 01:18]

扩散模型（Diffusion models）和基于流的模型（Flow-based models）是当前生成式 AI 的核心基础技术，广泛应用于图像、视频、文本以及蛋白质三维结构（如片头展示的 AlphaFold3 预测的 PDB 7PNM 结构）等生成任务中。

![PDB编号7PNM的蛋白质三维结构模型，灰色部分为真实结构基准](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0001_00-00-11.jpg)
*图：PDB 编号 7PNM 的蛋白质三维结构模型（Credit: AlphaFold3），灰色部分为真实结构基准，展示了生成式模型在结构生物学中的应用。*

从概率分布的视角看，生成建模的核心目标是**将一个易于采样的先验分布 $P_{\mathrm{prior}}(\epsilon)$ 变换为目标数据分布 $P_{\mathrm{data}}(x)$**。现实中的数据分布往往非常复杂，我们通常只拥有从中采集到的样本，而无法直接写出其概率密度解析形式。

![先验分布与数据分布的对比图](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0002_00-00-39.jpg)
*图：先验分布 $P_{\mathrm{prior}}(\epsilon)$（左，等高线与采样点）与复杂数据分布 $P_{\mathrm{data}}(x)$（右，散点）的直观对比。*

为了刻画从先验分布到数据分布的连续变换过程，流模型引入了一个**随时间变化的速度场（time-varying velocity field）**，也称为**流（flow）**。**Flow Matching（流匹配）** 的核心思想就是训练一个神经网络 $v_\theta$ 来学习这个速度场：给定任意时刻 $t \in [0, 1]$ 以及空间中的当前状态 $z_t$，模型预测该位置在该时刻对应的瞬时速度矢量 $v_t = v_\theta(z_t, t)$。训练完成后，从先验分布采样初始噪声点，沿着模型预测的速度矢量方向移动，即可逐步生成新的数据样本。

![流模型在t=0.96时刻的生成过程示意图，展示先验分布到数据分布的映射](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0004_00-01-19.jpg)
*图：流模型在 $t = 0.96$ 时刻的推理架构与生成过程示意图，模型 $v_\theta$ 接收状态 $z_t$ 与时间 $t$，输出瞬时速度 $v_t$，驱动先验分布点云向数据分布映射。*

## 条件流匹配（Conditional Flow Matching）训练原理 [01:18 - 02:39]

直接学习真实边缘速度场面临一个根本障碍：在训练前我们并不知道完整的时变速度场 $v(z_t, t)$ 长什么样。然而，如果仅针对一对样本构建**条件速度场（conditional velocity field）**，问题就会变得非常容易：

1. **构造直线条件路径**：分别从先验分布中采样噪声 $\epsilon \sim P_{\mathrm{prior}}$，从数据分布中采样数据样本 $x \sim P_{\mathrm{data}}$，用一条直线连接这两点。
2. **定义线性插值与条件速度**：路径上时刻 $t$ 的插值状态 $z_t$ 可以表示为噪声 $\epsilon$ 与数据 $x$ 的线性组合：

   $$z_t = t x + (1 - t)\epsilon$$

   该直线路径上任意位置的条件速度矢量恒定为：

   $$v(z_t, t) = x - \epsilon$$

![流模型中先验样本到数据样本的线性插值路径示意图](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0005_00-01-38.jpg)
*图：单个先验样本 $\epsilon \sim P_{\mathrm{prior}}$ 到数据样本 $x \sim P_{\mathrm{data}}$ 的直线条件路径示意图。*

通过在训练过程中不断随机抽取 $(\epsilon, x)$ 样本对，我们可以生成大量从先验分布指向数据分布的条件路径和速度矢量监督信号，用于训练神经网络 $v_\theta$。在空间同一点 $z_t$ 上，可能会穿过来自不同 $(\epsilon, x)$ 对的多条条件路径与不同的条件速度 $v_t$；但**最小化条件流匹配损失在数学上等价于最小化原始流匹配损失**——在所有样本对取期望的意义下，流模型 $v_\theta$ 学到的正是整体的边缘速度场（marginal velocity field）。

![流模型示意图，展示先验分布到数据分布的映射及Flow model结构](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0007_00-02-27.jpg)
*图：多组 $(\epsilon, x)$ 样本对构成的条件路径网络及路径上各点 $z_t$ 对应的条件速度矢量 $v_t$。*

## 推理采样与多步 ODE 求解瓶颈 [02:39 - 04:03]

使用训练好的流模型将噪声样本 $z_0$ 变换为数据样本 $z_1$ 时，路径形态决定了推理所需的步数：

- **理想直线轨迹**：如果从 $z_0$ 到 $z_1$ 的生成路径恰好是一条直线，那么只需在 $t=0$ 时刻评估一次模型得到预测速度 $v_0 = v_\theta(z_0, t=0)$，随后直接沿该速度单步更新即可到达终点：

  $$z_1 = z_0 + (1 - 0)v_0$$

![流模型从t=0到t=1的直线轨迹预测示意图](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0008_00-02-57.jpg)
*图：直线轨迹假设下的流模型单步预测过程（$v_0 = v_\theta(z_0, t=0)$，$z_1 = z_0 + (1-0)v_0$）。*

- **现实弯曲轨迹与 ODE 描述**：在一般数据分布下，边缘速度场往往是弯曲的。此时粒子位置 $z_t$ 随时间的变化遵循常微分方程（Ordinary Differential Equation, ODE）：

  $$\frac{\mathrm{d}z_t}{\mathrm{d}t} = v_\theta(z_t, t)$$

  从 $t=0$ 到 $t=1$ 的精确解需要沿轨迹对预测速度进行连续积分：

  $$z_1 = z_0 + \int_0^1 v_\theta(z_\tau, \tau)\,\mathrm{d}\tau$$

![流模型的常微分方程(ODE)定义及轨迹示意图](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0009_00-03-17.jpg)
*图：弯曲速度场轨迹及其对应的常微分方程定义 $\frac{\mathrm{d}z_t}{\mathrm{d}t} = v_\theta(z_t, t)$（图中展示 $t=0.86$ 处的切线速度 $v_\theta(z_{0.86}, t=0.86)$）。*

在实际推理中，必须把连续积分离散化为有限步长进行数值求解。以最直观的**欧拉方法（Euler Method）**为例，其离散更新公式为：

$$z_{t_{i+1}} = z_{t_i} + (t_{i+1} - t_i)\,v_\theta(z_{t_i}, t_i)$$

当步长过大时，离散折线会明显偏离真实的弯曲积分轨迹，导致生成质量显著下降；而要获得精确逼近就必须使用更小的步长。尽管存在 RK2、RK4 等高阶 ODE 求解器，它们同样受限于**计算开销与求解精度之间的权衡**。这正是传统流模型与扩散模型通常需要多步迭代采样才能生成高质量样本的根本原因。

![使用欧拉方法（Euler Method）求解流模型ODE的示意图，展示了离散化路径逼近](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0010_00-03-46.jpg)
*图：欧拉方法（绿色折线）在较大步长下对真实弯曲 ODE 轨迹（橙色曲线）的离散逼近偏差，以及对应的 ODE 积分解与欧拉更新公式。*

## MeanFlow 核心思想：用平均速度实现单步生成 [04:03 - 05:04]

为了突破迭代采样的限制、实现单步生成，**MeanFlow** 改变了模型所预测的物理量：

- **Flow model**：输入 $(z_t, t)$，预测时刻 $t$ 的**瞬时速度（Instantaneous velocity）** $v_\theta(z_t, t)$。
- **MeanFlow model**：输入 $(z_t, t_{\mathrm{end}}, t_{\mathrm{start}})$，直接预测任意时间区间 $[t_{\mathrm{start}}, t_{\mathrm{end}}]$ 内的**平均速度（Average velocity）** $u_\theta(z_t, t_{\mathrm{end}}, t_{\mathrm{start}})$。

从物理与微积分定义上看，区间 $[t_{\mathrm{start}}, t_{\mathrm{end}}]$ 内的平均速度等于起点 $z_{t_{\mathrm{start}}}$ 到终点 $z_{t_{\mathrm{end}}}$ 的总位移除以时间跨度，也就是瞬时速度在该区间上的时间平均：

$$u(z_t, t_{\mathrm{end}}, t_{\mathrm{start}}) = \frac{1}{t_{\mathrm{end}} - t_{\mathrm{start}}} \int_{t_{\mathrm{start}}}^{t_{\mathrm{end}}} v(z_\tau, \tau)\,\mathrm{d}\tau$$

一旦拥有了能够准确预测平均速度的模型 $u_\theta$，推理生成就会变得极其简洁：令起始状态 $z_t = z_0$ 为采样的先验噪声，设置 $t_{\mathrm{start}} = 0$、$t_{\mathrm{end}} = 1$，模型直接给出从噪声到数据的全局平均速度，**仅需运行一次神经网络**即可一步到位生成目标样本：

$$z_1 = z_0 + u_\theta(z_0, t_{\mathrm{end}} = 1, t_{\mathrm{start}} = 0)$$

![Flow model与MeanFlow模型结构对比及平均速度积分公式](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0012_00-04-45.jpg)
*图：Flow model（预测瞬时速度）与 MeanFlow model（预测平均速度）的架构对比，以及平均速度积分定义与单步生成公式。*

## MeanFlow 恒等式（MeanFlow Identity）推导 [05:04 - 06:47]

虽然单步推理非常优雅，但关键问题在于：**如何训练 MeanFlow 模型？** 平均速度的定义式右端包含瞬时速度在区间 $[t_{\mathrm{start}}, t_{\mathrm{end}}]$ 上的积分，难以在训练时直接构造真实标签 $u_{\mathrm{target}}$。为此，需要通过微分变换推导出平均速度与瞬时速度之间的局部关系——**MeanFlow 恒等式**。

![MeanFlow模型训练目标公式推导及u_target对比](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0013_00-05-24.jpg)
*图：MeanFlow 训练架构（预测输出 $u$ 与目标 $u_{\mathrm{target}}$ 构成损失）以及将平均速度定义移项去分母后的积分等式。*

1. **简化记号并去分母**：将起始时间 $t_{\mathrm{start}}$ 简记为 $t$，将时间区间长度 $(t_{\mathrm{end}} - t)$ 乘到等式左侧：

   $$(t_{\mathrm{end}} - t)\,u(z_t, t_{\mathrm{end}}, t) = \int_{t}^{t_{\mathrm{end}}} v(z_\tau, \tau)\,\mathrm{d}\tau$$

2. **两端同时对 $t$ 求导**：
   - 对于等式右端，由于 $t$ 是积分下限，根据**微积分基本定理（Fundamental Theorem of Calculus）**，对 $t$ 求导的结果带有负号，恰好消去积分号得到 $-v(z_t, t)$：

     $$\frac{\mathrm{d}}{\mathrm{d}t}\Big[(t_{\mathrm{end}} - t)\,u(z_t, t_{\mathrm{end}}, t)\Big] = -v(z_t, t)$$

   - 对于等式左端，按减法拆分为两项：

     $$\frac{\mathrm{d}}{\mathrm{d}t}\Big[t_{\mathrm{end}}\,u(z_t, t_{\mathrm{end}}, t)\Big] - \frac{\mathrm{d}}{\mathrm{d}t}\Big[t\,u(z_t, t_{\mathrm{end}}, t)\Big]$$

![MeanFlow模型公式的乘积法则展开推导](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0014_00-05-54.jpg)
*图：对积分等式两端关于时间 $t$ 求导，右端化简为 $-v(z_t, t)$，左端拆分为含 $t_{\mathrm{end}}$ 与含 $t$ 的两项时间导数。*

3. **应用乘积法则并整理**：假设终止时间 $t_{\mathrm{end}}$ 不依赖于 $t$，则第一项中的 $t_{\mathrm{end}}$ 可以直接提到导数符号之外，记为 $t_{\mathrm{end}}\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t)$；第二项是两个关于 $t$ 的函数乘积，根据微积分中的**乘积法则（Product rule）** $\frac{\mathrm{d}}{\mathrm{d}t}(f(t)g(t)) = f(t)\frac{\mathrm{d}}{\mathrm{d}t}g(t) + g(t)\frac{\mathrm{d}}{\mathrm{d}t}f(t)$，展开得到：

   $$\frac{\mathrm{d}}{\mathrm{d}t}\Big[t\,u(z_t, t_{\mathrm{end}}, t)\Big] = t\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t) + u(z_t, t_{\mathrm{end}}, t)$$

   合并两项后有：

   $$(t_{\mathrm{end}} - t)\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t) - u(z_t, t_{\mathrm{end}}, t) = -v(z_t, t)$$

   将 $u(z_t, t_{\mathrm{end}}, t)$ 与 $-v(z_t, t)$ 移项，即可得到核心的 **MeanFlow 恒等式（MeanFlow Identity）**：

   $$u(z_t, t_{\mathrm{end}}, t) = v(z_t, t) + (t_{\mathrm{end}} - t)\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t)$$

该恒等式明确建立了**平均速度**、**瞬时速度**以及平均速度自身的**时间导数**三者之间的精确关系，从而彻底消除了显式积分项。

![MeanFlow模型架构图及平均速度、瞬时速度、时间导数的关系公式](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0016_00-06-53.jpg)
*图：MeanFlow 恒等式及其各项物理含义（Average velocity、Instantaneous velocity 与 Time derivative / Total derivative）。*

## 全导数分解与 JVP 高效计算 [06:47 - 08:33]

MeanFlow 恒等式右端包含全导数（Total derivative）项 $\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t)$。由于函数 $u$ 的输入变量 $z_t$、$t_{\mathrm{end}}$ 与 $t$ 本身随时间 $t$ 变化（或定义为时间函数），根据多元复合函数链式法则，全导数可展开为三个输入分量偏导数的加权和：

$$\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t) = \frac{\mathrm{d}z_t}{\mathrm{d}t}\partial_z u + \frac{\mathrm{d}t_{\mathrm{end}}}{\mathrm{d}t}\partial_{t_{\mathrm{end}}} u + \frac{\mathrm{d}t}{\mathrm{d}t}\partial_t u$$

逐项代入其对时间 $t$ 的变化率：
- 第一项 $\frac{\mathrm{d}z_t}{\mathrm{d}t}$ 即状态随时间的变化率，也就是瞬时速度 $v(z_t, t)$；
- 第二项 $\frac{\mathrm{d}t_{\mathrm{end}}}{\mathrm{d}t} = 0$（假定 $t_{\mathrm{end}}$ 独立于 $t$）；
- 第三项 $\frac{\mathrm{d}t}{\mathrm{d}t} = 1$。

由此可将全导数写成雅可比矩阵（Jacobian matrix）与方向向量乘积的形式：

$$\frac{\mathrm{d}}{\mathrm{d}t}u(z_t, t_{\mathrm{end}}, t) = \begin{bmatrix} \partial_z u & \partial_{t_{\mathrm{end}}} u & \partial_t u \end{bmatrix} \begin{bmatrix} v(z_t, t) & 0 & 1 \end{bmatrix}^\top$$

其中雅可比矩阵 $J_u \in \mathbb{R}^{d \times (d+2)}$（$d$ 为数据维度），右端切向量维度为 $\mathbb{R}^{(d+2) \times 1}$。在二维玩具示例中 $d=2$ 看似很小，但对于图像或视频生成任务，$d$ 可能高达数百万维，直接计算并存储完整的 $d \times (d+2)$ 雅可比矩阵会带来巨大的内存开销。然而，这里我们只关心输出沿着特定方向 $\begin{bmatrix} v(z_t, t) & 0 & 1 \end{bmatrix}^\top$ 的变化率，因此可以直接通过 **雅可比-向量积（Jacobian-Vector Product, JVP）** 在**不显式物化（materialize）完整雅可比矩阵**的情况下高效算出该全导数。

![MeanFlow模型全导数公式的Jacobian-vector product (JVP) 形式](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0018_00-08-11.jpg)
*图：将全导数表示为 Jacobian-Vector Product（JVP）矩阵向量乘积形式及各矩阵维度标注。*

## MeanFlow 训练流程、损失函数与实验表现 [08:25 - 09:49]

将全导数的展开结果 $v(z_t, t)\partial_z u_\theta + \partial_t u_\theta$ 代回 MeanFlow 恒等式，即可构造出训练神经网络 $u_\theta$ 所需的目标速度场 $u_{\mathrm{target}}$：

$$u_{\mathrm{target}} = v(z_t, t) + (t_{\mathrm{end}} - t)\Big(v(z_t, t)\partial_z u_\theta + \partial_t u_\theta\Big)$$

与流匹配类似，MeanFlow 在训练中同样使用单样本对构造的条件速度场 $v(z_t, t) = x - \epsilon$ 替代未知的边缘瞬时速度。完整的单步训练迭代流程如下：

1. 在 $[0, 1]$ 之间随机采样一对时间 $t$ 和 $t_{\mathrm{end}}$；
2. 从先验分布采样噪声 $\epsilon \sim P_{\mathrm{prior}}$，从数据分布采样真实数据 $x \sim P_{\mathrm{data}}$；
3. 计算线性插值样本 $z_t = t x + (1 - t)\epsilon$，并得到对应的条件瞬时速度 $v(z_t, t) = x - \epsilon$；
4. 结合模型当前偏导数通过 JVP 计算 $u_{\mathrm{target}}$，使用简单的均方回归损失函数优化模型参数 $\theta$：

$$L(\theta) = \mathbb{E}\left[\left\| u_\theta(z_t, t_{\mathrm{end}}, t) - \mathrm{sg}(u_{\mathrm{target}}) \right\|_2^2\right]$$

其中 $\mathrm{sg}(\cdot)$ 表示 **stop-gradient（停止梯度）** 操作，用于阻止梯度回传穿过 $u_{\mathrm{target}}$ 中的偏导项，从而避免高阶梯度的计算开销。

![MeanFlow条件速度场公式及最终损失函数L(θ)](/coursenotes/flow-matching-and-diffusion-models/l01-meanflow-single-step/kf_0020_00-09-01.jpg)
*图：MeanFlow 完整的训练采样公式、条件速度表达式 $v(z_t, t) = x - \epsilon$ 以及带 stop-gradient 的最终回归损失函数 $L(\theta)$。*

在实验对比中（视频以训练计算量 Training Compute 为横轴、衡量生成样本真实度的 FID 分数为纵轴——越低越好，圆圈大小代表模型规模），MeanFlow 相比其他单步扩散模型或基于流的方法取得了非常有前景的结果。尤为关键的是，**该方法不需要预训练（pre-training）、蒸馏（distillation）或课程学习（curriculum training）等任何复杂训练技巧**，即可直接训练出高质量的单步生成模型。

## 要点回顾

- **Flow Matching 基础**：通过神经网络 $v_\theta(z_t, t)$ 学习将先验分布 $P_{\mathrm{prior}}(\epsilon)$ 映射到数据分布 $P_{\mathrm{data}}(x)$ 的时变速度场；训练时借助 $(\epsilon, x)$ 直线插值 $z_t = tx + (1-t)\epsilon$ 与条件速度 $v(z_t, t) = x - \epsilon$ 逼近边缘速度场。
- **多步求解瓶颈**：当真实速度场弯曲时，推理需积分求解 ODE $\frac{\mathrm{d}z_t}{\mathrm{d}t} = v_\theta(z_t, t)$；欧拉法及 RK2/RK4 等数值求解器在步长与精度之间存在权衡，必须多步迭代。
- **MeanFlow 单步机制**：将预测对象从瞬时速度改为区间平均速度 $u_\theta(z_t, t_{\mathrm{end}}, t_{\mathrm{start}}) = \frac{1}{t_{\mathrm{end}}-t_{\mathrm{start}}}\int_{t_{\mathrm{start}}}^{t_{\mathrm{end}}} v(z_\tau, \tau)\,\mathrm{d}\tau$，推理时仅凭一次前向计算 $z_1 = z_0 + u_\theta(z_0, 1, 0)$ 即可完成生成。
- **MeanFlow 恒等式与 JVP**：对积分等式求时间导数消去积分号，得到 $u = v + (t_{\mathrm{end}} - t)\frac{\mathrm{d}u}{\mathrm{d}t}$；全导数 $\frac{\mathrm{d}u}{\mathrm{d}t} = v(z_t, t)\partial_z u + \partial_t u$ 可写成 Jacobian 与方向向量 $[v(z_t, t), 0, 1]^\top$ 的乘积，通过 JVP 计算而无需显式存储高维雅可比矩阵。
- **简洁高效的训练**：利用条件速度 $v(z_t, t) = x - \epsilon$ 构造 $u_{\mathrm{target}}$ 并施加 stop-gradient 回归损失 $L(\theta) = \mathbb{E}[\|u_\theta(z_t, t_{\mathrm{end}}, t) - \mathrm{sg}(u_{\mathrm{target}})\|_2^2]$，无需蒸馏、预训练或课程学习即可取得优异的单步生成性能。

## 视频来源

https://www.youtube.com/watch?v=swKdn-qT47Q
