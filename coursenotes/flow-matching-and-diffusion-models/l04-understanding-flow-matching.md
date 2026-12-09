---
title: "第 4 讲 · 从归一化流到流匹配（How I Understand Flow Matching）"
description: "Flow Matching 与扩散模型专题合集 中文图文笔记"
---

# Flow Matching and Diffusion Models L04：从归一化流到流匹配（How I Understand Flow Matching）

> **Flow Matching 与扩散模型专题合集 · L04** ｜ 16 分钟 ｜ [原视频](https://www.youtube.com/watch?v=DDq_pIfHqLs)

## 核心结论

生成模型的本质是将易于采样的简单基础分布（如高斯分布）逐步映射为复杂的真实数据分布，而基于流（flow-based）的方法通过可逆变换与概率密度追踪来实现样本生成与似然评估。离散时间归一化流（Normalizing Flows）依赖变量变换公式进行最大似然训练，必须在耦合层、自回归流与残差流之间权衡可逆性、雅可比行列式计算复杂度与模型表达能力。将其推广至连续时间极限后，离散迭代化为神经常微分方程（Neural ODE）驱动的连续归一化流（CNF），密度演化遵循连续性方程，但最大似然训练因需频繁调用 ODE 求解器而难以扩展到大规模数据集。流匹配（Flow Matching）通过直接对时变向量场做简单的 $L_2$ 回归，并借助条件流匹配（CFM）构造可解析求得的轨迹与梯度等价目标，从而完全绕开训练期 ODE 积分，在保留扩散模型核心思想的同时去除了固定前向加噪过程的限制。

---

## 生成模型核心目标与变量变换公式 [00:00 - 04:00]

将一团简单的橡皮泥通过挤压、按压、拉伸、揉搓和扭转，可以塑造成任意复杂的形状——这正是基于流（flow-based）的生成模型的核心直觉。面对一组图像数据集 $\{x^1, x^2, \dots, x^m\}$，我们希望学习真实数据分布以生成新样本或评估样本似然，但真实分布形式未知，手头只有采样样本；而诸如高斯分布等基础分布 $p_{\text{base}}(z)$ 既容易采样又便于直接计算似然。因此，目标就是训练一个生成器 $G_\theta$，将基础分布 $p_{\text{base}}(z)$ 变换为模型分布 $p_\theta(x)$。

![生成对抗网络或生成模型的基本流程图，展示从基础分布到生成器的映射](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0002_00-01-06.jpg)
*图：生成器 $G_\theta$ 将简单基础分布 $p_{\text{base}}(z)$ 映射到复杂数据分布 $p_\theta(x)$（数据集样本为 $\{x^1, x^2, \dots, x^m\}$）。*

训练 $G_\theta$ 的经典方式是**最大似然估计（Maximum Likelihood）**，这等价于最小化模型分布与真实数据分布之间的 KL 散度：

$$
L(\theta) = \frac{1}{m} \sum_{i=1}^{m} \log p_\theta(x^i)
$$

若生成器 $G$ 可逆，给定数据样本 $x$ 就能反推出对应的噪声 $z = G^{-1}(x)$。然而，不能直接令 $p(x') = p_{\text{base}}(z')$，因为映射会改变局部空间的尺度与体积，必须满足局部概率质量守恒：

1. **一维空间直观推导**：设 $p_{\text{base}}(z)$ 是 $[0, 1]$ 上的均匀分布，若生成器将 $z$ 均匀拉伸 2 倍，由于微元区域所包含的概率（面积）必须保持不变，变换后的密度就降为原来的一半。对任意一维密度函数，需乘以局部拉伸/压缩比例因子（取绝对值是因为正反方向映射产生相同的密度贡献）：

$$
p(x') = p_{\text{base}}(z') \left|\frac{\partial z}{\partial x}\right|
$$

![生成模型中概率密度变换的雅可比行列式公式推导](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0003_00-02-11.jpg)
*图：一维情形下，局部区间 $\Delta z$ 经 $x = G(z)$ 映射到 $\Delta x$ 时，面积（概率质量）守恒决定了密度缩放因子 $|\partial z / \partial x|$。*

2. **二维与高维推广**：在二维情形中，点 $z'$ 附近的微小矩形 $\Delta z_1 \Delta z_2$ 经映射后变为由位移向量 $(\Delta x_{11}, \Delta x_{12})$ 与 $(\Delta x_{21}, \Delta x_{22})$ 张成的平行四边形，其面积等于矩阵行列式的绝对值。由微元概率相等可得：

$$
p_{\text{base}}(z')\,\Delta z_1 \Delta z_2 = p(x') \left|\det\begin{bmatrix} \Delta x_{11} & \Delta x_{21} \\ \Delta x_{12} & \Delta x_{22} \end{bmatrix}\right|
$$

将 $\Delta z_1 \Delta z_2$ 移项并吸收进矩阵内部取极限，即得到由偏导数构成的**雅可比矩阵（Jacobian matrix）**（由于行列式在矩阵转置下保持不变）。将其移到等号右侧并用逆变换的雅可比矩阵 $J_{G^{-1}}$ 表示倒数，便得到**变量变换公式（Change-of-Variable Formula）**：

$$
p(x') = p_{\text{base}}(z') \left|\det\left[J_{G^{-1}}\right]\right|
$$

![生成模型原理：包含变量变换公式、雅可比行列式概率密度公式及生成器结构图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0004_00-02-44.jpg)
*图：二维空间中基础分布微元面积 $\Delta z_1 \Delta z_2$ 与变换后平行四边形微元面积行列式之间的概率守恒关系。*

![变量替换公式与单生成器流模型示意图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0005_00-03-17.jpg)
*图：变量变换公式（Change-of-Variable Formula）$p(x') = p_{\text{base}}(z')|\det[J_{G^{-1}}]|$。*

将其代入对数似然公式，可得单个样本的对数似然表达式：

$$
\log p_\theta(x^i) = \log p_{\text{base}}(z^i) + \log \left|\det\left[J_{G^{-1}}\right]\right|, \quad z^i = G^{-1}(x^i)
$$

由此引出设计归一化流模型的**两个核心问题**：
1. **可逆性**：生成器 $G$ 必须可逆，以便给定 $x^i$ 求得 $z^i = G^{-1}(x^i)$；
2. **行列式可计算性**：必须能够高效计算雅可比行列式 $|\det[J_{G^{-1}}]|$（或 $|\det[J_G]|$）。

由于单一生成器难以完成从高斯分布到复杂图像分布的剧烈变换，实践中通常将 $K$ 个可逆层 $G_1, G_2, \dots, G_K$ 串联复合，逐步塑造目标分布；此时总似然计算只需将每一层对应的雅可比行列式逐项相乘（取对数后逐层相加）。

---

## 离散时间归一化流：可逆性与雅可比计算的权衡 [04:01 - 09:05]

围绕“是否可逆”与“能否高效计算雅可比行列式”这两个核心问题，离散时间归一化流演化出了三类代表性架构。

### 仿射耦合层（Affine Coupling Layer） [04:01 - 05:57]

代表工作为 NICE 与 RealNVP（2016）。其前向流程将输入向量 $z \in \mathbb{R}^D$ 划分为互不相交的两部分 $z_{i \le d}$ 与 $z_{i > d}$：前 $d$ 维直接恒等复制（$x_{i \le d} = z_{i \le d}$），同时将 $z_{1:d}$ 送入一个神经网络 $\mathrm{NN}(\cdot)$，预测尺度向量 $s_{i > d}$ 和平移向量 $t_{i > d}$，对后半部分做逐元素乘法与加法（$x_{i > d} = z_{i > d} \odot s_{i > d} + t_{i > d}$），最后将两部分拼接（concat）为输出 $x$。

- **可逆性**：给定输出 $x$，先直接复制前半部分得 $z_{i \le d} = x_{i \le d}$；再将其输入同一神经网络算得相同的 $s_{i > d}$ 与 $t_{i > d}$，即可解析反推出后半部分：

$$
z_{i \le d} = x_{i \le d}, \qquad z_{i > d} = \frac{x_{i > d} - t_{i > d}}{s_{i > d}}
$$

这一设计的精妙之处在于：内部神经网络 $\mathrm{NN}(\cdot)$ 可以任意复杂，其本身**完全不需要可逆**。

- **雅可比行列式**：耦合层的雅可比矩阵 $J_G$ 呈分块下三角结构——左上角为单位阵 $I$（恒等映射），右上角为零矩阵 $0$（前 $d$ 维输出与后半输入无关），左下角虽涉及复杂神经网络的导数，但在下三角结构下**完全不影响行列式的值**，右下角则是仅由逐元素仿射变换产生的对角阵 $D$。因此行列式就是所有缩放因子的乘积：

$$
|\det[J_G]| = s_{d+1}\, s_{d+2} \cdots s_D
$$

![仿射耦合层原理图及雅可比行列式分块矩阵结构](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0007_00-05-12.jpg)
*图：仿射耦合层架构、解析求逆公式及分块下三角雅可比矩阵结构（NICE; RealNVP）。*

- **维度混合机制**：在堆叠多层耦合层时，必须交替改变拆分方式以保证所有维度都能被更新。RealNVP（2016）提出了空间棋盘格掩码（spatial checkerboard pattern masking）与通道掩码（channel-wise masking）；随后 Glow（2018）提出用**可逆 $1 \times 1$ 卷积**（例如作用于通道维度的可逆矩阵 $W_{4 \times 4}$）取代固定置换操作，在实验曲线上取得了更低的负对数似然（NLL），并能够生成更高分辨率的人脸样本。

### 自回归流（Autoregressive Flow） [05:58 - 06:57]

代表工作包括 Kingma 等（2016）与 Papamakarios 等（2017）。在生成第 $i$ 个位置的输出 $x_i$ 时，先利用第 $i$ 维之前的输入子向量计算条件向量 $h_i = c_i(z_{1:i-1})$，再通过一个可逆变换函数 $\tau$ 将 $z_i$ 映射为 $x_i = \tau(z_i, h_i)$。（需注意：此处文献中的“Transformer $\tau$”仅指变量变换函数，与大语言模型中的 Transformer 架构毫无关系。）

- **可逆性**：只要单变量函数 $\tau$ 可逆，给定 $x$ 就能根据已恢复的前序维度反推 $z_i$，但该求逆过程必须是**串行（sequential）**的；而从 $z$ 到 $x$ 的前向采样/变换过程则容易并行化。
- **雅可比行列式**：由于第 $i$ 维输出仅依赖于前 $i$ 维输入，雅可比矩阵天然为**下三角矩阵**。因此计算行列式时无需构造完整雅可比矩阵，只需计算主对角线上的偏导数并连乘即可。

![自回归流(Autoregressive flow)的变量映射关系示意图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0008_00-06-01.jpg)
*图：自回归流（Autoregressive Flow）的变量逐维依赖与映射示意（Kingma et al. 2016; Papamakarios et al. 2017）。*

![耦合块（Coupling blocks）的Jacobian矩阵结构可视化](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0009_00-06-50.jpg)
*图：耦合块（NICE / Real NVP / Glow）雅可比矩阵呈现的“下三角 + 结构化”特征可视化（Image credit: Ricky T. Q. Chen）。*

无论耦合层还是自回归流，为了使雅可比行列式可计算，都在某种程度上把雅可比限制成了下三角等结构化形式，从而**牺牲了模型的表达能力**。

### 残差流（Residual Flows） [06:58 - 09:05]

为了获得**自由形式（free-form）的雅可比矩阵**，残差流（iResNet [Behrmann et al. 2019]; Residual Flow [Chen et al. 2019]）直接采用简单的残差层结构：将输入 $z$ 经过神经网络 $u$ 后与原输入相加：

$$
x = G(z) = z + u(z)
$$

- **可逆性**：一般形式的残差层并不可逆，但若约束 $u$ 为**压缩映射（contractive mapping）**——即任意两点经映射后的距离严格小于映射前的距离——根据**巴拿赫不动点定理（Banach fixed-point theorem）**，映射存在唯一不动点 $z_*$。将求逆问题构造为寻找映射 $z \mapsto x - u(z)$ 的不动点，由于其存在且唯一，不仅保证了残差层 $G$ 可逆，还直接给出了数值求逆的迭代算法：

$$
z_{k+1} = x - u(z_k)
$$

![残差流幻灯片，补充了压缩映射（u: Constractive map）和巴拿赫不动点定理（Banach fixed-point theorem）的条件公式 z* = u(z*)。](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0010_00-07-39.jpg)
*图：残差流通过限制 $u$ 为压缩映射，依据巴拿赫不动点定理保证残差层 $x = z + u(z)$ 存在唯一逆映射。*

- **雅可比行列式**：通过幂级数展开，对数雅可比行列式可写作神经网络雅可比矩阵 $J_u$ 各阶幂次的矩阵迹（Trace）的无穷级数：

$$
\log |\det[J_G]| = \sum_{k=1}^{\infty} \alpha_k \operatorname{Trace}\{J_u^k\}
$$

面对矩阵求迹与无穷级数求和这两重困难，残差流结合了两个关键计算技巧：
1. **Hutchinson 迹估计器（Hutchinson trace estimator）**：为矩阵 $A$ 引入单位矩阵 $I$，并将其改写为零均值、单位协方差的随机高斯向量 $v$ 的协方差矩阵 $\mathbb{E}_v[v v^\top]$；由期望的线性性质整理可得：

$$
\operatorname{Trace}\{A\} = \operatorname{Trace}\{A I\} = \mathbb{E}_v\big[v^\top A v\big]
$$

从而可用蒙特卡洛采样高效估计矩阵的迹，避开显式构造完整雅可比矩阵。
2. **无穷级数的无偏估计**：通过随机采样有限项并对所选有限项进行重新加权（reweighting），在训练时即可获得上述无穷级数的无偏估计。

![残差流（Residual flows）的可逆性算法与 Hutchinson 迹估计器原理图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0011_00-08-29.jpg)
*图：残差流的迭代求逆算法 $z_{k+1} = x - u(z_k)$、对数行列式幂级数展开与 Hutchinson 迹估计器。*

### 三类离散流模型对比

| 模型类型 | 代表方法 | 核心变换结构 | 可逆性机制 | 雅可比结构与行列式计算 | 主要局限 |
|---|---|---|---|---|---|
| 仿射耦合层 | NICE、RealNVP、Glow | 拆分维度，一半直通、一半仿射变换 | 解析求逆，内部网络无需可逆 | 分块下三角，仅需缩放因子连乘 | 需靠掩码或 $1 \times 1$ 卷积交替混洗，结构受限 |
| 自回归流 | Kingma et al. 2016; Papamakarios et al. 2017 | 第 $i$ 维由前 $i-1$ 维生成条件并经 $\tau$ 变换 | 要求 $\tau$ 可逆，求逆需串行执行 | 下三角矩阵，主对角线梯度连乘 | 求逆串行且结构受限于三角依赖 |
| 残差流 | iResNet、Residual Flow | $x = z + u(z)$ | 约束 $u$ 为压缩映射，不动点迭代求逆 | 自由形式雅可比，靠迹展开、Hutchinson 估计与重加权采样估计 | 需满足压缩映射约束并执行迭代与级数估计 |

---

## 连续归一化流与神经常微分方程 [09:05 - 11:39]

仔细观察残差流的多步演化过程：它通过 $K$ 个残差层 $G_1, G_2, \dots, G_K$ 逐步把简单分布 $p_{\text{base}}(z)$ 推进到复杂数据分布 $p_\theta(x)$，每一步更新可写成：

$$
x_{k+1} = x_k + \delta\, u(x_k)
$$

将 $x_k$ 移到左侧构造导数形式，当层数 $K \to \infty$（步长趋于无穷小）时，离散的多步残差流就自然过渡为**常微分方程（ODE）**，描述样本位置随连续时间 $t$ 的变化遵循一个向量场：

$$
\frac{\mathrm{d}x_t}{\mathrm{d}t} = u_t(x_t, \theta)
$$

用参数为 $\theta$ 的神经网络来表示这个**时变向量场（time-varying vector field）** $u_t(x_t, \theta)$，便构成了**神经常微分方程（Neural Ordinary Differential Equation）**，即连续归一化流（Continuous Normalizing Flows, CNF）。该向量场在时间 $t \in [0, 1]$ 内连续地将基础分布推进为目标分布。

![残差流的完整多步变换流程图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0012_00-09-18.jpg)
*图：残差流通过 $K$ 步迭代 $x_{k+1} = x_k + \delta u(x_k)$ 将基础分布逐步映射为目标分布，取连续极限即得 CNF。*

理解了样本位置如何随向量场移动后，为了使用最大似然训练 CNF，必须回答：**某固定位置 $x'$ 处的概率密度 $p_t(x')$ 随时间如何变化？**

以一维空间为例：若在时刻 $t$ 位置 $x'$ 的概率密度为 $p_t(x')$，而到时刻 $t + \epsilon$ 时密度下降为 $p_{t+\epsilon}(x')$，这说明向量场在 $x'$ 处把样本向外推离了该位置。向量场在该局部的“流出程度（local outgoingness）”由其空间导数 $\frac{\mathrm{d}}{\mathrm{d}x} u_t(x', \theta)$ 度量（若向量场流入该位置则空间导数为负，流出为正）。由质量守恒可知，密度的时间变化率与局部净通量之和必为零：

$$
\frac{\mathrm{d}p_t(x_t)}{\mathrm{d}t} + \frac{\mathrm{d}}{\mathrm{d}x}\big(p_t(x_t)\, u_t(x_t)\big) = 0
$$

推广至高维空间，将一维空间导数替换为散度算子 $\operatorname{div}$，便得到描述密度演化的**连续性方程 / 输运方程（Continuity equation / Transport equation）**：

$$
\frac{\mathrm{d}p_t(x_t)}{\mathrm{d}t} = -\operatorname{div}\big(p_t(x_t)\, u_t(x_t)\big)
$$

![向量场导致的密度变化机制示意图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0014_00-10-40.jpg)
*图：向量场局部“流出程度” $\frac{\mathrm{d}}{\mathrm{d}x}u_t(x', \theta)$ 引起位置 $x'$ 处概率密度从 $p_t(x')$ 降至 $p_{t+\epsilon}(x')$ 的物理机制。*

连续性方程虽然赋予了 CNF 通过最大似然训练的理论工具，但评估局部对数似然需要在时间维度上借助 **ODE 求解器（ODE solver）** 对向量场进行积分。这使得最大似然训练在面对大数据集或高分辨率图像时计算开销极高，严重限制了可扩展性。

---

## 流匹配与条件流匹配（FM & CFM） [11:43 - 15:10]

### 从匹配密度到直接匹配“流” [11:43 - 12:30]

重新审视连续性方程可以发现：时变向量场 $u_t(x_t)$ 已经完全决定了整个**概率路径（probability path）** $p_t(x_t)$ 以及最终的目标分布。因此，与其费力计算高代价的概率密度似然，不如在训练时**直接去匹配目标向量场（即“流”）$u_t(x_t)$**。这就是**流匹配目标函数（Flow Matching Objective, Lipman et al. 2023）**：

$$
L_{\text{FM}} = \mathbb{E}_{t,\, p_t(x_t)}\Big[\|v_t(x_t, \theta) - u_t(x_t)\|_2^2\Big]
$$

其中 $v_t(x_t, \theta)$ 是待学习的神经网络，概率路径从 $t=0$ 的基础分布 $p_0 = p_{\text{base}}(z)$ 连续插值到 $t=1$ 的目标分布 $p_1 = p_\theta(x)$。这个目标函数仅仅是一个简单的 $L_2$ 回归损失，**训练期间完全不需要积分向量场或调用 ODE 求解器**。

![连续方程/输运方程及流匹配损失函数公式](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0015_00-12-02.jpg)
*图：连续性方程（输运方程）及由“直接匹配流 $u_t(x_t)$”导出的流匹配损失函数 $L_{\text{FM}}$。*

### 核心障碍与条件流匹配（CFM） [12:22 - 13:40]

尽管 $L_{\text{FM}}$ 形式简洁，但存在一个致命问题：我们并不知道真实的边际概率路径 $p_t(x_t)$ 与边际向量场 $u_t(x_t)$（若事先已知 $u_t$，根本无需训练神经网络）。

解决这一难题的关键技巧是**条件化（conditioning）**：引入条件变量 $z \sim q(z)$，将边际概率路径表示为条件概率路径的混合积分：

$$
p_t(x_t) = \int p_t(x_t \mid z)\, q(z)\,\mathrm{d}z
$$

![Flow Matching (FM) 目标函数公式及概率路径定义](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0016_00-12-35.jpg)
*图：Flow Matching 目标函数与基于条件变量 $z$ 构造边际概率路径 $p_t(x_t) = \int p_t(x_t \mid z)q(z)\,\mathrm{d}z$（Lipman et al. 2023）。*

由于我们可以人为设计解析可控的条件概率路径 $p_t(x_t \mid z)$ 与条件向量场 $u_t(x_t \mid z)$，由此构造**条件流匹配目标函数（Conditional Flow Matching Objective, CFM）**：

$$
L_{\text{CFM}} = \mathbb{E}_{t,\, q(z),\, p_t(x_t \mid z)}\Big[\|v_t(x_t, \theta) - u_t(x_t \mid z)\|_2^2\Big]
$$

视频指出了 CFM 最核心的理论性质：**$L_{\text{CFM}}$ 关于参数 $\theta$ 的梯度与无条件目标 $L_{\text{FM}}$ 完全一致**。因此，只需采样易算的条件路径与条件向量场来优化 $L_{\text{CFM}}$，就能以可扩展的方式训练连续归一化流。

### 三种代表性的条件化设计 [12:56 - 14:46]

1. **示例 1：仅以单个数据样本为条件（$z = x_1$, Lipman et al. 2023）**
   令条件变量 $z$ 为训练集中的单张数据样本 $x_1$，构造高斯条件概率路径及对应的条件向量场：

$$
p_t(x \mid z) = \mathcal{N}\big(x \mid t x_1,\, (t\sigma - t + 1)^2\big), \qquad u_t(x \mid z) = \frac{x_1 - (1 - \sigma)x}{1 - (1 - \sigma)t}
$$

直观上，空间任意点 $x$ 都朝着目标数据点 $x_1$ 移动，其速度随时间 $t$ 调节，确保在 $t=1$ 时精确汇聚到 $x_1$ 附近。

2. **示例 2：独立耦合（Independent Coupling, Tong et al. 2023）**
   同时从基础分布独立采样噪声 $x_0$、从数据集采样样本 $x_1$，即令条件分布为联合独立分布 $q(z) = q(x_0)q(x_1)$。条件概率路径是一个小方差 $\sigma^2$ 的高斯分布，其均值沿直线从 $x_0$ 线性插值移动到 $x_1$：

$$
p_t(x \mid z) = \mathcal{N}\big(x \mid t x_1 + (1 - t)x_0,\, \sigma^2\big), \qquad u_t(x \mid z) = x_1 - x_0
$$

此时条件向量场 $u_t(x \mid z)$ 随时间保持恒定（即由噪声指向数据的直线向量）。这一独立耦合形式对应了 **Rectified Flow**、**Stochastic Interpolant** 以及 **Indep. CFM（Tong et al. 2023）** 等方法。

![条件流匹配（CFM）目标函数公式及独立耦合（Independent coupling）示例的初始状态示意图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0017_00-13-40.jpg)
*图：条件流匹配目标 $L_{\text{CFM}}$ 与独立耦合（Rectified flow / Stochastic interpolant / Indep. CFM [Tong et al. 2023]）示意。*

3. **示例 3：最优传输条件流匹配（Optimal Transport CFM）**
   对应 **Multisample FM（Pooladian et al. 2023）** 与 **OT-CFM（Tong et al. 2023）**。不再对噪声与样本做独立随机配对，而是在每个 mini-batch 中同时抽取多个基础分布样本与多个训练数据点，通过**最优传输（Optimal Transport）**建立两者之间的匹配耦合关系 $q(z) = \pi(x_0, x_1)$：

$$
q(z) = \pi(x_0, x_1), \qquad p_t(x \mid z) = \mathcal{N}\big(x \mid t x_1 + (1 - t)x_0,\, \sigma^2\big), \qquad u_t(x \mid z) = x_1 - x_0
$$

相比独立耦合容易产生路径交叉，小批量内的最优传输耦合能构造出更清晰的概率路径与**更笔直的传输轨迹（straighter paths）**，从而带来**更稳定的训练过程**以及**更快的推理生成速度**。

![最优传输CFM（Optimal transport CFM）示例的条件分布、概率路径及向量场公式与多采样示意图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0018_00-14-30.jpg)
*图：最优传输 CFM（Multisample FM [Pooladian et al. 2023]; OT-CFM [Tong et al. 2023]）的条件分布、条件概率路径、条件向量场及多样本对应示意。*

### CFM 完整训练流程可视化 [14:47 - 15:10]

在独立耦合的典型训练流程中，每一步迭代执行如下操作：
1. 独立采样基础分布噪声 $x_0$、训练数据图像 $x_1$ 与时间 $t$；
2. 利用编码均值 $\mu = t x_1 + (1 - t)x_0$ 的条件概率路径 $p_t(x_t \mid z)$ 构造中间带噪样本 $x_t$；
3. 将 $(x_t, t)$ 输入神经网络 $v_t(x_t, \theta)$；
4. 用 $L_2$ 损失 $L_{\text{CFM}}$ 监督网络输出去匹配条件向量场 $u_t(x \mid z) = x_1 - x_0$。

![Flow matching与Diffusion模型架构的对比流程图](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0019_00-15-19.jpg)
*图：流匹配（Flow Matching）的完整条件训练链路，神经网络 $v_t(x_t, \theta)$ 通过 $L_2$ 损失回归条件向量场 $u_t(x \mid z) = x_1 - x_0$。*

---

## 流匹配与扩散模型对比及方法演进 [15:12 - 16:24]

### 与扩散模型（Diffusion Models）的对比 [15:12 - 16:05]

在扩散模型的训练流程中：同样采样真实图像（扩散文献常记为 $x_0$）与零均值单位方差高斯噪声 $\epsilon \sim \mathcal{N}(\epsilon; 0, I)$，但中间加噪图像必须通过固定的前向扩散过程编码得到：

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon
$$

随后训练神经网络 $\hat{\epsilon}_t(x_t, \theta)$ 通过 $L_2$ 损失去预测所添加的噪声 $\epsilon$。

| 对比维度 | 扩散模型（Diffusion Models） | 流匹配（Flow Matching） |
|---|---|---|
| 分布搬运方式 | 依赖固定前向扩散过程 $p(x_t \mid x_0)$ 逐步加噪 | 直接在任意基础分布 $p_0$ 与目标分布 $p_1$ 间构造概率路径 |
| 噪声终点性质 | 有限步前向扩散内无法严格到达纯高斯噪声 | 可直接从纯净的基础分布 $x_0$ 出发线性/平滑插值到 $x_1$ |
| 神经网络回归目标 | 预测前向扩散添加的噪声 $\hat{\epsilon}_t(x_t, \theta) \to \epsilon$ | 回归连接两分布的向量场 $v_t(x_t, \theta) \to u_t(x \mid z)$ |
| 框架关系 | 特例/受限于固定扩散核的前向过程 | 保留回归训练精髓，同时去除前向扩散限制的简化与推广 |

### 全景演进脉络 [16:07 - 16:24]

纵观全讲，方法演进可清晰归纳为三个阶段：
1. **离散时间归一化流（Normalizing Flows）**：基于变量变换公式做最大似然训练，包括仿射耦合层、自回归流与残差流；
2. **连续归一化流（Continuous Normalizing Flows）**：在残差流无限层极限下由 Neural ODE 与连续性方程刻画，但最大似然训练受限于 ODE 积分；
3. **流匹配（Flow Matching）**：通过条件化技巧（CFM）与简单 $L_2$ 回归目标直接拟合向量场，实现了连续归一化流的可扩展训练。

![生成模型分类：Normalizing Flows, Continuous Normalizing Flows与Flow Matching](/coursenotes/flow-matching-and-diffusion-models/l04-understanding-flow-matching/kf_0020_00-16-08.jpg)
*图：生成流模型演进脉络总览——从归一化流（变量变换、耦合层、自回归流）到连续归一化流，再到流匹配。*

---

## 要点回顾

- **归一化流基本范式**：通过可逆生成器 $G_\theta$ 将简单分布 $p_{\text{base}}(z)$ 映射到数据分布 $p_\theta(x)$，借助变量变换公式 $p(x') = p_{\text{base}}(z')|\det[J_{G^{-1}}]|$ 做最大似然训练，核心约束是**可逆性**与**雅可比行列式高效计算**。
- **离散流的设计权衡**：仿射耦合层与自回归流通过下三角/分块结构化雅可比换取高效行列式计算，但限制了表达能力；残差流借助压缩映射（巴拿赫不动点定理）与 Hutchinson 迹估计器实现自由形式雅可比。
- **从离散到连续（CNF）**：将残差层推向无限层连续极限即得 Neural ODE $\frac{\mathrm{d}x_t}{\mathrm{d}t} = u_t(x_t, \theta)$，概率密度演化由连续性方程 $\frac{\mathrm{d}p_t}{\mathrm{d}t} = -\operatorname{div}(p_t u_t)$ 描述，但最大似然训练依赖 ODE 积分而难以扩展。
- **流匹配与 CFM 突破**：直接对向量场进行 $L_2$ 回归，并利用条件概率路径构造出梯度等价的 $L_{\text{CFM}}$，彻底消除了训练期 ODE 求解的开销。
- **条件路径设计与 OT 加速**：独立耦合（Rectified Flow 等）得到常值直线条件向量场 $x_1 - x_0$；进一步在 mini-batch 内采用最优传输配对（OT-CFM / Multisample FM）能减少路径交叉，使轨迹更笔直、训练更稳定且推理更快。
- **与扩散模型的关系**：流匹配保留了扩散模型简洁的 $L_2$ 回归训练机制，同时摆脱了固定前向扩散过程的约束，直接对基础分布与数据分布之间的流进行建模。

---

## 视频来源

https://www.youtube.com/watch?v=DDq_pIfHqLs
