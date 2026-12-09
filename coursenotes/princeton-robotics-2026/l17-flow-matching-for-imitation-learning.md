---
title: "第 17 讲 · Flow Matching 用于模仿学习"
description: "Princeton 机器人学导论（Fall 2026） 中文图文笔记"
---

# Flow Matching 用于模仿学习

> **Princeton 机器人学导论（Fall 2026） · L17** ｜ 69 分钟 ｜ [原视频](https://www.youtube.com/watch?v=Qa9_r74gVFE)

## 核心结论

本讲把流匹配（Flow Matching）接到模仿学习上：与其回归单一动作，不如学习从噪声到专家动作的连续传输场，从而生成多模态动作分布。核心是用条件流匹配目标训练速度场 $v_	heta(x_t,t)$，推理时从噪声积分出动作；这比行为克隆的均值回归更能表达「多种都对」的演示，并为后续 VLA/扩散式策略铺路。

## 一、从模仿学习到多模态动作分布 [00:00 - 06:00]

模仿学习（imitation learning）研究如何从专家演示中学习策略。数据形式为
$$
\mathcal D=\{(\bar o^{(i)},\bar a^{(i)})\}_{i=1}^N,
$$
目标是学习策略 $\pi_{\bar\theta}:\bar o\mapsto\bar a$，通常用神经网络参数化。上一讲讨论了动作空间的建模选择：若动作离散，可以用交叉熵损失训练；若动作连续，一种直接做法是回归损失，即最小化预测动作与专家动作的平方差。

问题在于多模态。以无人机避障为例，同一状态下专家可能向左，也可能向右；两种动作都能避开障碍，但如果用回归损失，网络会输出两者的平均，而这个平均动作可能正对障碍。抓取杯子也一样：从把手抓、从杯沿抓都是合理模式，平均动作通常无法完成抓取。

离散动作加交叉熵能自然处理多模态：网络输出一个离散概率向量，两个模态可以各占 $0.5$，推理时从中采样即可。但高维连续动作空间不宜简单离散化，因此需要能在连续空间中原生表达多模态分布的生成模型。

![多模态挑战示意图：专家动作与多个可能目标](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0001_00-02-18.jpg)
图注：多模态挑战示意：同一观测下存在多个专家动作模式，回归损失会把它们平均成错误动作。

![多模态挑战示意图：离散动作与交叉熵损失处理多模态问题](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0002_00-05-46.jpg)
图注：离散动作加交叉熵损失时，网络可以输出双峰概率向量，从而保留多模态性。

## 二、扩散模型与扩散策略 [06:01 - 13:30]

本讲采用的主流工具是扩散模型（diffusion model）。视频先展示扩散模型在图像和视频生成中的效果，例如 Flux 生成的图像、Veo 生成的视频，说明这类模型已成为生成建模的强 backbone。高层面看，扩散模型要解决的是：如何从容易采样的噪声分布走到复杂的数据分布。前向过程从数据加噪到噪声很容易；困难的是反向去噪，即从纯噪声逐步生成数据。做法是训练一个去噪网络，推理时从随机噪声出发，迭代调用该网络，最终得到数据样本。

在机器人领域，扩散策略（diffusion policy）把策略本身参数化为扩散模型：输入观测，输出动作，但策略被训练成生成动作分布的生成模型。视频以 push-T 任务为例：推动 T 形物体到目标位置，看似简单，却因多模态而困难——专家演示可能从不同方向绕开、在不同位置施加推力。扩散策略能表达这种多模态，论文中还用 50 到 100 条左右的演示完成了多种操作任务。

本讲不展开原始扩散模型的全部推导，而是讲其一种具体形式：流匹配（flow matching）。视频提到 2022 年前后有两篇流匹配论文，此后扩散策略和扩散模型大多采用这一形式；它比原始扩散模型更容易解释，也更适合一节课的篇幅。

![扩散模型的前向加噪与反向去噪过程示意图](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0003_00-07-54.jpg)
图注：扩散模型的前向加噪与反向去噪过程：从数据 $x_0$ 加噪到 $x_T$，再学习反向去噪网络从噪声生成数据。

![扩散策略（Diffusion policies）在机械臂操作任务中的应用演示](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0005_00-12-41.jpg)
图注：扩散策略在机械臂操作任务中的演示；策略被建模为生成动作分布的扩散模型，以处理多模态专家动作。

## 三、流匹配的问题设定：把噪声变成数据 [14:20 - 20:46]

流匹配的目标可以概括为“把噪声变成数据”。设初始随机变量
$$
\bar Z_0\sim p_{\mathrm{init}},
$$
通常取标准高斯分布 $\mathcal N(0,I)$；最终随机变量
$$
\bar Z_1\sim p_{\mathrm{data}},
$$
数据分布未知，但可以从有限数据集中采样。这里上划线表示向量；虽然板书画的是一维分布，实际所有 $\bar Z_t$ 都与数据同维。做图像生成时，一个“点”就是一整张高维图像。

引入流时间 $t\in[0,1]$：$t=0$ 对应噪声，$t=1$ 对应数据，中间时刻对应插值分布。我们要找一个速度场，使下面的流 ODE 成立：
$$
\frac{d\bar Z_t}{dt}=\bar U_t^\theta(\bar Z_t),
$$
其中 $\bar U_t^\theta$ 由神经网络参数化，$\theta$ 是网络权重。希望的性质是：从 $p_{\mathrm{init}}$ 采样 $\bar Z_0$，沿该 ODE 积分到 $t=1$，得到的 $\bar Z_1$ 服从数据分布。换句话说，这个速度场要把噪声样本“推”成数据样本。

![扩散模型原理板书：初始标准高斯分布到最终数据分布的转换过程](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0006_00-17-18.jpg)
图注：流匹配的目标设定：初始标准高斯分布 $\bar Z_0\sim p_{\mathrm{init}}$ 经过流变换为最终数据分布 $\bar Z_1\sim p_{\mathrm{data}}$。

![黑板上定义的流（Flow）常微分方程公式及神经网络权重说明](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0007_00-20-46.jpg)
图注：黑板上定义的流 ODE：$d\bar Z_t/dt=\bar U_t^\theta(\bar Z_t)$，其中速度场由神经网络参数化，并希望积分后把噪声样本带到数据样本。

## 四、最简情形：单点数据分布与条件流 [24:20 - 38:15]

先考虑最简单情形：数据分布退化为一个点 $\bar z_{\mathrm{data}}$，即 Dirac delta 分布 $\delta(\bar z_{\mathrm{data}})$。此时生成问题没有真正难度，但可以借此构造流。

一种简单流是线性插值：
$$
\bar Z_t=(1-t)\bar Z_0+t\bar z_{\mathrm{data}},\qquad t\in(0,1).
$$
当 $t=0$ 时 $\bar Z_t=\bar Z_0$；当 $t=1$ 时 $\bar Z_t=\bar z_{\mathrm{data}}$；中间时刻就是噪声点与数据点连线上的点。

对时间求导：
$$
\frac{d\bar Z_t}{dt}=\bar z_{\mathrm{data}}-\bar Z_0.
$$
但速度场应写成当前状态 $\bar Z_t$ 的函数。由插值式解出
$$
\bar z_{\mathrm{data}}=\frac{\bar Z_t-(1-t)\bar Z_0}{t},
$$
代入导数得
$$
\frac{d\bar Z_t}{dt}
=\frac{\bar Z_t-\bar Z_0}{t}.
$$
于是定义条件流
$$
\bar U_t(\bar Z_0\to\bar Z_t)
=\frac{\bar Z_t-\bar Z_0}{t}.
$$
它之所以叫条件流（conditional flow），是因为它条件于一个具体数据点 $\bar z_{\mathrm{data}}$。

需要注意 $t=0$ 处分母为零；但此时可直接用 $\bar z_{\mathrm{data}}-\bar Z_0$。等价地，在 $t>0$ 时
$$
\frac{\bar Z_t-\bar Z_0}{t}=\bar z_{\mathrm{data}}-\bar Z_0,
$$
所以训练算法常把回归目标写成 $\bar z_1-\bar z_0$，避免除零。这个条件流也为每个中间时刻 $t$ 定义了一个概率分布，相当于在噪声分布与数据分布之间做插值。

![黑板上展示从t=0到t=1的分布变换示意图，包含初始分布、目标分布Z_data及中间连接虚线](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0010_00-28-50.jpg)
图注：单点数据情形下从 $t=0$ 的高斯分布到 $t=1$ 的 $\bar z_{\mathrm{data}}$ 的线性插值示意。

![黑板上展示的条件流微分方程公式](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0013_00-39-13.jpg)
图注：由线性插值推导出的条件流速度场：$d\bar Z_t/dt=\bar U_t(\bar Z_0\to\bar Z_t)=(\bar Z_t-\bar Z_0)/t$。

## 五、条件流在中间时刻定义的分布 [39:45 - 43:49]

条件流不仅定义起点和终点，还定义了每个中间时刻 $t$ 的概率分布 $p_t$。在单点数据情形下，给定中间点 $\bar z_t$，可以沿线性插值线反推它来自哪个初始点 $\bar z_0$：因为数据端点固定为 $\bar z_{\mathrm{data}}$，过 $\bar z_t$ 的直线会唯一确定一个初始点。于是 $\bar z_t$ 的似然正比于该初始点在 $p_{\mathrm{init}}$ 下的似然。

视频用两个中间点比较说明：若两个中间点反推得到的初始点在高斯分布下似然相近，则它们在中间时刻的似然也相近；若某个中间点反推的初始点位于高斯尾部，则其似然很小。这个“反推初始点、用初始似然加权”的直觉，是下一节定义边缘流的关键。

![条件流（Conditional flow）的原理示意图及公式](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0014_00-42-40.jpg)
图注：条件流条件于固定数据点 $\bar z_{\mathrm{data}}$；中间点的似然可由反推初始点的似然决定。

## 六、边缘流：条件流的加权平均 [43:50 - 56:28]

一般数据分布不是单点，而是复杂的多模态分布。此时不能只条件于一个数据点，而要对数据分布做边缘化，得到边缘流（marginal flow）。官方讲义将其定义为
$$
\bar U_t^*(\bar z_t)
=
\mathbb E_{\bar Z_0\sim p(\bar z_0\mid \bar Z_t=\bar z_t)}
\left[
\bar U_t(\bar Z_0\to\bar z_t)
\right],
$$
其中条件流仍为
$$
\bar U_t(\bar Z_0\to\bar z_t)=\frac{\bar z_t-\bar Z_0}{t}.
$$
条件分布满足
$$
p(\bar z_0\mid \bar Z_t=\bar z_t)
\propto
p_{\mathrm{init}}(\bar z_0)\,p_{\mathrm{data}}(\bar z_1),
$$
而 $\bar z_1$ 是从 $\bar z_0$ 经过 $\bar z_t$ 的线段终点：
$$
\bar z_1=\frac{\bar z_t-(1-t)\bar z_0}{t}.
$$
也就是说，给定中间点 $\bar z_t$ 后，对每个可能的数据端点 $\bar z_1$ 画线反推初始点 $\bar z_0$；该路径的权重正比于初始点似然与数据端点似然的乘积。边缘流就是所有这些条件流向量按该权重的加权平均。

直观上，双峰数据分布中，远离高斯中心的初始点权重很小，接近中心的初始点主导平均；因此速度场不会简单指向某一个数据点，而是按概率质量把样本往合适的方向推。视频强调这里不展开严格证明；主要结论是：这样定义的边缘流通过 ODE 能把噪声输运到数据分布，证明可参考 MIT 讲义中的“marginalization trick”。

还要注意，这个流不保证一一对应或最优传输。视频回答提问时说明：可能存在低效的流，把左侧样本送到右侧模式；rectified flow 等迭代方法可以逐步接近更优传输，但本讲给出的基本版本不保证最优性。

![黑板上Marginal Flow示意图及Define marginal flow的数学定义公式](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0015_00-48-26.jpg)
图注：黑板上写出的边缘流定义：对条件流取期望，条件分布由初始似然与数据似然决定。

![黑板上展示的条件流加权平均示意图，包含t=0到t=1的分布变化及流向箭头](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0016_00-53-03.jpg)
图注：边缘流是条件流的加权平均，权重正比于经过该中间点 $\bar z_t$ 的初始点 $\bar Z_0$ 的似然。

## 七、Flow matching 目标 [56:29 - 60:20]

我们不知道真实的边缘流 $\bar U_t^*$，因此用神经网络 $\bar U_t^\theta(\bar z_t,t)$ 来学习。流匹配的训练损失为
$$
L(\theta)
=
\mathbb E_{\substack{t\sim\mathrm{Unif}([0,1])\\
\bar Z_0\sim p_{\mathrm{init}}\\
\bar Z_1\sim p_{\mathrm{data}}}}
\left[
\left\|
\bar U_t^\theta(\bar Z_t,t)
-
\bar U_t(\bar Z_0\to\bar Z_t)
\right\|^2
\right],
$$
其中插值点为
$$
\bar Z_t=(1-t)\bar Z_0+t\bar Z_1,
$$
条件流目标为
$$
\bar U_t(\bar Z_0\to\bar Z_t)
=
\frac{\bar Z_t-\bar Z_0}{t}
=
\bar Z_1-\bar Z_0
\quad(t>0).
$$
官方讲义中的损失写作 $\bar U_t^\theta(\bar Z_t,t)$ 与 $\bar U_t(\bar Z_0\to\bar Z_t)$ 的平方误差；实际算法中常用 $\bar Z_1-\bar Z_0$ 作为回归目标，既等价又避免 $t=0$ 处的除零。

这个目标非常直接：采样一个数据点、一个噪声点、一个时间，构造连线上的中间点，让网络预测该点的速度，并回归到条件流向量。训练完成后，从噪声采样并积分学习到的 ODE，就能生成数据样本。

![黑板标题为Flow matching objective，讲师正在书写目标函数公式](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0018_00-58-49.jpg)
图注：黑板上的“Flow matching objective”：以神经网络速度场与条件流之间的平方误差作为训练损失。

## 八、训练算法、推理与条件行为克隆 [60:20 - 65:24]

流匹配的训练算法可以写成很短的循环：

1. 从数据分布采样 $\bar z_1$；
2. 从标准高斯采样噪声 $\bar z_0$；
3. 从 $\mathrm{Unif}([0,1])$ 采样时间 $t$；
4. 构造插值点 $\bar z_t=(1-t)\bar z_0+t\bar z_1$；
5. 计算损失 $\|\bar U_t^\theta(\bar z_t,t)-(\bar z_1-\bar z_0)\|^2$；
6. 对参数 $\theta$ 做梯度下降，直到收敛。

推理时，先从 $p_{\mathrm{init}}$ 采样一个噪声点，然后数值积分学习到的 ODE：
$$
\frac{d\bar z_t}{dt}=\bar U_t^\theta(\bar z_t,t),
$$
从 $t=0$ 积到 $t=1$。课堂实现用 Euler 积分；视频提到也可以用 RK45 等更高阶积分器，通常能改善样本质量。这个算法本质上是在训练网络去近似前面定义的加权平均速度场：不同的采样路径以正比于初始似然的频率出现，网络在回归中自动学到这种加权。

用于行为克隆时，只需把速度场条件于观测 $\bar o$：
$$
\bar U_t^\theta(\bar z_t,t,\bar o).
$$
训练算法完全相同，只是多了一个观测条件；推理时从噪声出发积分，得到给定观测下的动作样本。这样策略学习的是 $p(\bar a\mid\bar o)$ 的多模态分布，而不是把多个专家动作平均掉。

![Flow Matching 训练算法伪代码，包含采样数据点、噪声、时间步及条件流回归损失函数](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0019_01-01-29.jpg)
图注：流匹配训练伪代码：采样数据、噪声与时间，构造插值点，回归条件流 $\bar z_1-\bar z_0$，再做梯度更新。

![Flow matching算法可视化：噪声分布从初始分布p_init经概率流ODE轨迹传输到数据分布p_data的过程](/coursenotes/princeton-robotics-2026/l17-flow-matching-for-imitation-learning/kf_0020_01-03-26.jpg)
图注：流匹配算法可视化：初始噪声分布 $p_{\mathrm{init}}$ 沿学习到的概率流 ODE 轨迹被输运到数据分布 $p_{\mathrm{data}}$。

## 九、应用：Pi0 与流匹配策略 [65:24 - 69:11]

视频最后强调，流匹配如今在行为克隆中极其广泛，几乎成为主流做法。以 Physical Intelligence 的 Pi0 模型为例：观测先经过视觉编码器和预训练的视觉-语言模型（vision-language model, VLM），VLM 输出一种表示，作为流匹配动作专家的条件；动作专家（视频中约 3 亿参数）负责从噪声生成最终动作。该模型训练数据规模很大，视频提到超过 10,000 小时遥操作数据，并在家庭环境等场景中测试。

对于长时程任务，Pi0 还使用子任务预测：VLM 预测下一个短时子任务，流匹配策略负责完成该子任务，然后 VLM 再提出新的子任务。这样行为克隆部分只需处理较短时程的动作生成，长时程决策交给 VLM。视频没有展开 Pi0 的全部细节，但用它说明了流匹配在机器人 imitation learning 中的实际位置：作为动作生成器，条件于视觉-语言表示，输出多模态动作。

## 要点回顾

- 连续动作回归会把多个专家模式平均成错误动作；离散动作加交叉熵能保留多模态，但高维连续空间需要生成模型。
- 流匹配把生成建模写成 ODE：$t=0$ 为高斯噪声，$t=1$ 为数据，学习速度场 $\bar U_t^\theta$ 使积分把噪声输运到数据。
- 单点数据分布下，线性插值 $\bar Z_t=(1-t)\bar Z_0+t\bar z_{\mathrm{data}}$ 导出条件流 $\bar U_t=(\bar Z_t-\bar Z_0)/t=\bar z_{\mathrm{data}}-\bar Z_0$。
- 一般数据分布下，边缘流是条件流按 $p_{\mathrm{init}}(\bar z_0)p_{\mathrm{data}}(\bar z_1)$ 加权的平均；它能把噪声分布输运到数据分布。
- 训练目标回归条件流；算法只需采样数据、噪声、时间并做平方误差回归；推理时从噪声积分 ODE。
- 行为克隆中把速度场条件于观测，即可学习多模态动作策略；Pi0 等系统用 VLM 表示条件化流匹配动作专家。

## 视频来源

https://www.youtube.com/watch?v=Qa9_r74gVFE
