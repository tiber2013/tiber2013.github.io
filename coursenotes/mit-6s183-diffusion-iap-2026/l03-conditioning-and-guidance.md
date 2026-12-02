---
title: "第 3 讲 · 条件生成与引导：从偏好编码、Classifier Guidance 到 Classifier-Free Guidance 与逆问题"
description: "MIT 6.S183：扩散模型实践导论（IAP 2026） 中文图文笔记"
---

# 第 3 讲｜条件生成与引导：从偏好编码、Classifier Guidance 到 Classifier-Free Guidance 与逆问题

> **MIT 6.S183：扩散模型实践导论（IAP 2026） · L03** ｜ 49 分钟 ｜ [原视频](https://www.youtube.com/watch?v=HYIhJGUycjQ)

## 核心结论

前两讲解决的是从数据分布 $p(x)$ 做无条件采样（unconditional sampling），本讲的主线是：给定一个编码了「偏好」的条件 $y$（或类别标签 $c$），如何从条件分布 $p(x\mid y)$ 采样，而不是在猫、狗、马等各个模式里随机抽一个。最小改动的路线是把训练集换成带标签的二元组 $(x_0, c)$、给得分网络 $s_\theta$ 多喂一个条件输入，条件生成（conditional generation）与无条件生成在数学上是同一套流程。但这条路在高维图像上采样质量明显不佳，于是引入引导（guidance）：用贝叶斯规则（Bayes' rule）把条件得分拆成「无条件得分 + 一个判别项」，再把判别项乘以 $\gamma>1$ 放大，把采样点更强地推向目标类别。Classifier Guidance 需要额外训练一个随噪声时刻变化的分类器；Classifier-Free Guidance（CFG）则在训练时随机把类别替换为「空类」$c=\varnothing$，用同一个网络同时给出条件与无条件得分，把引导写成二者的重心组合 $(1-\gamma)\,s_{\text{uncond}}+\gamma\,s_{\text{cond}}$。代价是 $\gamma$ 越大样本越贴合条件、分布越「低温」，多样性随之下降；全讲最后把同一套贝叶斯分解推广到逆问题，用无条件得分加一个测量匹配项从被损坏的测量 $y$ 中恢复样本。

## 一、从无条件生成到条件生成：把「偏好」编码进采样 [00:00 - 02:32]

本讲由 Cole Becker 讲授，属 MIT 6.S183《A Practical Introduction to Diffusion Models》IAP 2026 的第三讲，日期 2026 年 1 月 9 日。讲者开场先把问题定位清楚：此前讨论的都是无条件采样，即手上只有数据分布 $p(x)$，训练一个扩散模型去从 $p(x)$ 里采样；今天要改成「基于偏好的采样」——如果我有一个变量 $y$ 编码了「想生成哪类图像／哪类数据」的偏好，怎样让模型条件于 $y$ 生成，而不是无条件地乱抽。

![MIT 6.S183 课程 Lecture 3 标题页，主题为 Conditioning and Guidance](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0001_00-00-00.jpg)

图注：标题页给出本讲主题 Conditioning and Guidance、讲师与日期，对应正文对课程定位和「从 $p(x)$ 到 $p(x\mid y)$」这一主线的交代。

他在黑板上画了一个有三个模式的数据分布，里面塞满猫、狗、马：用无条件的去噪器（denoiser）采样，得到猫、狗、马完全是随机的，控制不了。条件扩散的动机就是「也许我明确知道这次只想要一只猫」，于是要把已经学过的模型改造成能按条件出图。这里的 $y$ 不必是类别：课件把它写成「在生成中编码偏好的一种方式」；本讲前半用 $y$ 泛指条件信息（conditioning information），进入类别条件的推导后统一改用 $c$ 表示类别标签，两者本质是同一个东西。

讲者把今天的目标概括成一句：此前是「从 $p(x)$ 里无条件地采」，今天要做的是基于偏好的采样（preference-based sampling）——$y$ 不是待生成的数据本身，而是对「我要哪一类数据」的外部指定，模型要拟合的是条件分布 $p(x\mid y)$。他先用三模态分布说明「随机」的含义：同一个无条件去噪器每次落进哪个模式并不受控；再抛出待改造的对象——手上已有一个会采样 $p(x)$ 的模型，怎样改动最小地让它听条件的话。他先停下来问听众对今天的目标有没有疑问，得到回应后才进入回顾部分。

![条件扩散模型概览图，对比无条件分布 p(x) 与条件分布 p(x|y=cat)](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0002_00-00-49.jpg)

图注：概览页并列画出多峰的 $p(x)$ 与被条件 $y=\text{cat}$ 聚焦后的 $p(x\mid y)$，直观地对应正文「把偏好编码进采样、从随机抽模式变为指定模式」的转折。

随后给出全讲大纲：① 回顾从去噪器到得分函数；② 训练无条件得分函数；③ 从无条件到条件生成与训练；④ 分类器引导与无分类器引导；⑤ 逆问题导论。这个顺序也提示了本讲的重心——先把「得分函数」这套语言补齐，再谈条件化，最后才谈提升条件采样质量的引导技术，以及它在逆问题里的推广。

![讲座大纲页，列出从去噪器回顾到逆问题介绍的五个主要部分](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0003_00-02-27.jpg)

图注：大纲页列出五个部分，对应正文对全讲结构的梳理；其中第 4、5 部分正是后面 guidance 与逆问题两大进阶主题的落点。

## 二、铺垫：概率路径、两种采样器与得分函数 [02:34 - 05:51]

要谈条件生成，得先把前两讲的对象换成得分函数（score function）。加噪过程（noising process）写为

$$x_t \stackrel{\mathrm{dist}}{=} x_0 + \sigma_t\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),$$

其中 $x_0\sim p_0=p^*$ 是数据分布、$\sigma_t$ 是噪声调度（noise schedule）。它诱导出一列随时间变化的边缘分布（time-varying marginal）$p_t(x_t)$：$p_0$ 是数据分布，$p_1$ 近似一个高方差高斯 $\mathcal{N}(0,\sigma_1^2 I)$。讲者用两模态的猫狗分布做了直观演示：随着噪声逐步加大，两个峰被抹平，最后变成零均值、高方差的高斯。

![回顾构建概率路径：加噪过程公式及从数据分布到噪声分布的可视化热力图](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0004_00-03-16.jpg)

图注：此页给出加噪公式与 $p_0=p^*$、$p_1\approx\mathcal{N}(0,\sigma_1^2 I)$ 的端到端热力图，正是正文所述「概率路径两端」的形式化与可视化。

采样有两条路：离散化确定性的概率流 ODE（probability flow ODE）$\dot{x}_t=v(x_t,t)$，或离散化反向随机微分方程（SDE）$\mathrm{d}x=f(x,t)\,\mathrm{d}t+\sqrt{2\rho(t)}\,\mathrm{d}B_t$。两者遍历同一条由前向加噪诱导的概率路径（probability path）、给出同样的 $p_t(x_t)$，区别只在确定性还是随机性；课件给出的漂移是 $f(x,t)=\left(\dot{\sigma}(t)-\frac{\rho(t)}{\sigma(t)}\right)\mathbb{E}[\epsilon\mid x_t]$，速度场是 $v(x_t,t)=\dot{\sigma}(t)\,\mathbb{E}[\epsilon\mid x_t]$。因此两条路共用一个关键对象：条件期望 $\epsilon^*(x_t,t)=\mathbb{E}[\epsilon\mid x_t]$。

他专门列出两条要记住的结论：其一，ODE 与 SDE 两种方法都遍历由前向加噪 $x_t=x_0+\sigma_t\epsilon$ 诱导的同一条概率路径、给出同一族 $p_t(x_t)$；其二，要做好采样，唯一需要学到的对象就是这个 $\mathbb{E}[\epsilon\mid x_t]$。课件还写明，只要端点近似 $x_1\sim\mathcal{N}(0,\sigma_1^2 I)$ 成立、且对 $t\in[0,1]$ 都能拿到 $\epsilon^*(x_t,t)$，两条采样器便都可用。两种采样器只是在离散化对象上不同，前向加噪过程本身没变，因此后续所有关于得分的讨论对二者同时成立。

![确定性ODE-Flow与随机SDE采样的对比公式及两个关键采样要点](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0005_00-04-06.jpg)

图注：此页并列写出连续 ODE-Flow 与反向 SDE 的形式，并点明「只要拥有 $\mathbb{E}[\epsilon\mid x_t]$ 就足以采样」，与正文强调的「两种采样器共用同一关键对象」一致。

由上一讲已证的关系

$$\mathbb{E}[\epsilon\mid x_t]=-\sigma_t\,\nabla\log p_t(x_t),$$

可知采样所需的对象与 $s^*(x_t,t):=\nabla\log p_t(x_t)$ 只差一个仿射（affine）变换，知道一个就等于知道另一个。本讲余下部分一律改用得分函数，理由是它在条件生成里更直观：条件化本质上就是改动 $\log p_t$ 里的分布，而得分正是对数密度的梯度。

![从去噪器到得分函数的推导：展示条件期望与对数概率梯度的等价关系](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0006_00-04-55.jpg)

图注：此页把去噪器的条件期望与得分函数写成等式 $s^*(x_t,t)=\nabla\log p_t(x_t)$，正是正文「换用得分函数、且二者互为仿射变换」这一抉择的依据。

## 三、无条件得分函数为什么难学：朴素损失与条件得分的闭式解 [06:01 - 08:34]

现在进入第二个模块：怎么把 $s^*(x_t,t)$ 学出来。输入是数据集 $D=\{x_0^{(i)}\}_{i=1}^N$，其中每个 $x_0$ 独立同分布采自 $p_0$。理想的目标很直接——最小化网络输出与真实得分的平方误差：

$$\mathcal{L}_{\mathrm{naive}}(\theta)=\mathbb{E}_{t\sim\mathrm{Unif}[0,1],\,x_0\sim p_0,\,x_t\sim p_{t|0}(\cdot\mid x_0)}\left\|s_\theta(x_t,t)-\nabla_x\log p_t(x_t)\right\|^2 .$$

这里 $t$ 在 $[0,1]$ 上均匀采样，$x_0$ 可从数据集里抽，$x_t$ 由加噪过程从 $p_{t|0}(\cdot\mid x_0)$ 采样，三者都容易；唯一的麻烦是 $\nabla_x\log p_t(x_t)$ 一般没有闭式解（no closed form），所以这个「朴素损失」无法直接使用。

![学习得分函数的朴素损失函数定义及其闭式解推导](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0007_00-06-33.jpg)

图注：此页写出朴素损失并指出 $\nabla\log p_t(x_t)$ 无闭式解，对应正文「期望里的三项都好采、唯独目标本身算不出来」的困境。

转机在于「条件化到 $x_0$ 上就有闭式解」。给定 $x_0$ 时 $x_t\mid x_0$ 只是一个以 $x_0$ 为均值、$\sigma_t^2 I$ 为方差的高斯：

$$p_{t|0}(x_t\mid x_0)=\mathcal{N}(x_0,\sigma_t^2 I)\quad\Longrightarrow\quad \nabla\log p_{t|0}(x_t\mid x_0)=-\frac{x_t-x_0}{\sigma_t^2}.$$

它既能采样也能算梯度。于是问题变成：能否把「不可算的无条件得分」改写成「可算的条件得分」的某种平均？这正是下一章 Tweedie 公式要做的事。

这一步的观察值得停留一下：$p_t$ 是把 $p_{t|0}$ 对所有 $x_0$ 积分后的混合分布，形状可以很复杂，所以它的得分没有闭式解；但每一个分量 $p_{t|0}(\cdot\mid x_0)$ 都是简单高斯，梯度就是上面那个线性式。于是「难算的整体」与「好算的分量」之间只差一个积分／期望，下一章正是把这个期望显式写出来，并借它把训练目标整个换掉。

## 四、Tweedie 公式与 Score Matching：把不可算的目标换成可算的 [08:38 - 14:35]

这是本讲数学最密集的一段，本质上是在重新推导 Tweedie 公式（Tweedie's formula），但写成对构造可训练损失有用的形式。讲者特意说「这是今天数学最多的一段」，却强调目的不是炫技：他刻意把推导写成「把无条件得分表示成条件得分的后验期望」，因为下一步只要认出「最小二乘的最优解就是条件期望」，就能把不可算的损失换成可算的损失。注意这一步没有引入任何近似，等式是精确的，被替换的只是「用哪个可采样的目标去回归」。从定义出发取梯度、把 $p_t$ 展开成对 $x_0$ 的积分、把梯度移进积分、再「乘除以 1」凑出条件得分：

$$
\begin{aligned}
\nabla\log p_t(x_t) &= \frac{\nabla p_t(x_t)}{p_t(x_t)} \\
&= \frac{1}{p_t(x_t)}\nabla_x\int p_{t|0}(x_t\mid x_0)\,p_0(x_0)\,\mathrm{d}x_0 \\
&= \frac{1}{p_t(x_t)}\int \nabla_x p_{t|0}(x_t\mid x_0)\,\frac{p_{t|0}(x_t\mid x_0)}{p_{t|0}(x_t\mid x_0)}\,p_0(x_0)\,\mathrm{d}x_0 \\
&= \int \nabla_x\log p_{t|0}(x_t\mid x_0)\,\underbrace{\frac{p_{t|0}(x_t\mid x_0)\,p_0(x_0)}{p_t(x_t)}}_{p_{0\mid t}(x_0\mid x_t)}\,\mathrm{d}x_0 \\
&= \mathbb{E}_{x_0\sim X_0\mid X_t=x_t}\!\left[\nabla_x\log p_{t|0}(x_t\mid x_0)\right] = \frac{\mathbb{E}[x_0\mid x_t]-x_t}{\sigma_t^2}.
\end{aligned}
$$

关键读法：最后一个期望 $\mathbb{E}_{x_0\mid x_t}[\cdot]$ 本身很难算（需要后验 $p(x_0\mid x_t)$），但被平均的那个函数 $\nabla_x\log p_{t|0}$ 有闭式解。接着调用作业里已证的最小二乘结论——回归的最优解是条件期望：

$$\operatorname{argmin}_{f(u)}\mathbb{E}_{(x,u)}\left\|x-f(u)\right\|^2=\mathbb{E}[x\mid u],$$

推广到带函数 $g$ 的形式即

$$\operatorname{argmin}_{f(u)}\mathbb{E}_{(x,u)}\left\|g(x,u)-f(u)\right\|^2=\mathbb{E}[g(x,u)\mid u].$$

把 $g=\nabla_x\log p_{t|0}(x_t\mid x_0)$、$u=(x_t,t)$、$f=s_\theta$ 代入做模式匹配，得到：这个可算损失的最优解恰好等于 $\mathbb{E}_{x_0\mid x_t}[\nabla_x\log p_{t|0}]=\nabla\log p_t(x_t)$，也就是我们真正想要的得分函数。于是得到 Score Matching（得分匹配）损失

$$\mathcal{L}_{\mathrm{SM}}(\theta)=\mathbb{E}_{t\sim\mathrm{Unif}[0,1],\,x_0\sim p_0,\,x_t\sim p_{t|0}(\cdot\mid x_0)}\left\|s_\theta(x_t,t)-\nabla_x\log p_{t|0}(x_t\mid x_0)\right\|^2 .$$

![用于学习无条件得分函数的 Score Matching 损失函数公式及加噪过程定义](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0008_00-13-06.jpg)

图注：此页给出 $\mathcal{L}_{\mathrm{SM}}$ 的完整期望形式，与正文推导出的可算训练目标逐项对应，并标明这是学习无条件得分函数的 tractable 方法。

训练流程因此极简：采 $t\sim\mathrm{Unif}[0,1]$、采 $x_0\sim p_0$、采 $x_t\sim p_{t|0}(\cdot\mid x_0)$，三项都能填进损失，然后做梯度下降；由上面的结论，最优解就是得分函数。课堂上有同学问：是不是也可以直接回归噪声 $\epsilon$？讲者确认完全等价，而且实践中往往更稳定——因为 $\epsilon$ 服从标准正态、取值范围规整，而条件得分 $-\frac{x_t-x_0}{\sigma_t^2}$ 的数值范围随 $\sigma_t$ 变化；他选择展示 score matching，是因为「学到的对象就是时变得分函数」这条直觉对后面的条件生成更有帮助。本模块的结论只有一句：我们已经有了一个可计算、可训练的无条件得分函数。

## 五、从无条件到条件：训练与采样只需多喂一个变量 [14:42 - 19:43]

有了训练范式，条件化的改动小得惊人。此前数据是无标签的：只有图像，不知道哪张是猫、哪张是狗。现在把数据集换成带标签的二元组 $D=\{(x_0,c)^{(i)}\}_{i=1}^N$，其余照搬，得到条件得分匹配（conditional score matching）损失

$$\mathcal{L}_{\mathrm{CSM}}(\theta)=\mathbb{E}_{(x_0,c)\sim p_0,\,t\sim\mathrm{Unif}[0,1],\,x_t\sim p_{t|0}(\cdot\mid x_0)}\left\|s_\theta(x_t,t,c)-\nabla_x\log p_{t|0}(x_t\mid x_0)\right\|^2 .$$

讲者强调「什么都没变」：唯一的差别是现在把 $(x_0,c)$ 当成一对一起采样，且被学习的网络多接收一个参数 $c$——从 $s_\theta(x_t,t)$ 变成 $s_\theta(x_t,t,c)$。他还在课上指出课件这一页公式末尾多写了一个 $p_0$，属于笔误，应当去掉。数学上结论很清楚：学出来的不再是 $p_t(x_t)$，而是 $p_t(x_t\mid c)$。

采样端同样「无条件与条件完全一样」。以概率流 ODE 为例，无条件生成用速度场

$$v(x_t,t)=-\dot{\sigma}_t\sigma_t\,\nabla\log p_t(x_t),$$

条件生成只需把里面的得分换成条件得分：

$$v_c(x_t,t)=-\dot{\sigma}_t\sigma_t\,\nabla\log p_t(x_t\mid c),$$

从高斯噪声出发沿速度场回溯到 $t=0$ 的流程一模一样；讲者补充随机采样器（SDE）也是同一个故事。注意这里两种写法是自洽的：由 $\mathbb{E}[\epsilon\mid x_t]=-\sigma_t\nabla\log p_t(x_t)$ 代入 $v=\dot{\sigma}(t)\mathbb{E}[\epsilon\mid x_t]$，正好得到 $-\dot{\sigma}_t\sigma_t\nabla\log p_t(x_t)$。

![ODE-Flow框架下无条件与条件生成速度场公式的对比推导](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0009_00-18-00.jpg)

图注：此页并列写出无条件速度场 $v$ 与条件速度场 $v_c$，差别仅在梯度项里多一个 $\mid c$，正是正文「采样流程不变、只换被代入的得分对象」的公式化对照。

采样时把想要的类别填进 $c$ 即可：简单类别里 $c$ 是一个整数（0/1/2/3 对应猫、狗、马等），在更复杂的实际系统里条件信息可以是纯文本（plain text）。回答提问时他再次把改动压缩成一句话：原来输入是 $(x_t,t)$，现在输入是 $(x_t,t,c)$；架构虽然因多了一类条件而变复杂，但概念上「只是多一个变量」，本讲不展开结构细节。至此，从 $p(x)$ 到 $p(x\mid c)$ 在训练与推断两端都没有引入任何新机制。

## 六、纯条件采样为何不够：高维失败与 guidance 的动机 [19:50 - 21:10]

然后是关键的一问：这样直接做条件采样，效果好吗？讲者的回答是「yes and no」。在数据维度低时，朴素条件采样确实能工作；但 $x$ 一旦高维，通常就变差——学到的得分函数总有误差，而这点误差会直接体现为低质量样本。课件放了一组去年课程里另一位讲师做的实验：训练了一个条件得分函数、没有做任何微调，直接生成狗的照片；结果「大致知道自己在做什么」，但好几张都不像狗，明显配不上当时模型应有的水平。

他把原因归结为得分函数的误差：高维空间里估计误差几乎不可避免，而采样是沿着这个带误差的得分场一步步往回走，误差累积下来就表现为低质量样本；课件那句「Works in some cases, usually when x is low dimensional」因此不是否定条件扩散，而是在划定它的适用范围。讲者还说明那组图来自去年课程、由另一位讲师训练且未做任何微调，属于最朴素的条件采样基线；他借它说明「我们知道这些模型现在能做得更好」，从而把话题交给 guidance。

![展示生成狗照片效果不佳的示例图，说明方法在高维数据上的局限性](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0010_00-20-28.jpg)

图注：此页以「Does this work? Yes and no」和几张不像狗的生成图，给出正文所述「高维下朴素条件采样质量差」的直接证据，也构成引入 guidance 的动机。

由此引出本讲下半部分的主题：引导（guidance）。它不是换模型，而是给采样算法加一个超参数、用一种事后调节的方式去「调校」已有的条件扩散模型，经验上能稳定产出更高质量的样本。换句话说，条件化解决了「能不能按类别生成」，引导要解决的是「生成得像不像、好不好」。

## 七、Classifier Guidance：贝叶斯规则 + 放大分类器项 [21:10 - 28:49]

分类器引导（classifier guidance）出自 Dhariwal 与 Nichol 2021 年的工作。第一个想法是：与其直接学一个条件扩散模型，不如学一个无条件得分函数再配一个分类器，靠贝叶斯规则把两者拼起来：

$$p_t(x_t\mid c)=\frac{p_t(x_t)\,p_t(c\mid x_t)}{p(c)}\ \Longrightarrow\ \nabla_x\log p_t(x_t\mid c)=\underbrace{\nabla_x\log p_t(x_t)}_{\text{得分函数}}+\underbrace{\nabla_x\log p_t(c\mid x_t)}_{\text{分类器}} .$$

因为 $\nabla_x\log p(c)=0$，取对数梯度后只剩两项。第二项 $p_t(c\mid x_t)$ 的含义是：给一张加噪到时刻 $t$ 的图（也许是一团带噪声的「狗」），判断它属于狗／猫／马的概率——也就是一个随噪声时刻变化的分类器（time-varying classifier）。讲者特意说明，普通分类器只看干净图，而这里必须对各噪声水平都工作，论文里用了些技巧来构造噪声依赖的分类器，等价于训练一组时间相关的分类器；工程上就是对分类器网络求输入梯度再叠进采样器。把它与无条件得分相加，用于概率流 ODE 或随机采样器，数学上等价于直接用条件得分采样。

![Classifier Guidance（分类器引导）的数学原理及引导参数γ的定义](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0011_00-22-06.jpg)

图注：此页写出贝叶斯分解与带 $\gamma>1$ 的「被放大」条件得分定义，是正文两个想法的公式总览：先加分类器项，再把该项乘 $\gamma$ 放大。

第二个想法才是论文的精髓：把第二项乘上一个引导参数（guidance parameter / guidance scale）$\gamma>1$，

$$\nabla_x\log \tilde{p}_t(x_t\mid c):=\nabla_x\log p_t(x_t)+\gamma\,\nabla_x\log p_t(c\mid x_t),\qquad \gamma>1 .$$

一旦 $\gamma\neq 1$，这就不再是一个「诚实的」条件得分了，而是一个被人为倾斜（tilted）的分布。直觉是：得分函数本身仍把样本推向数据高密度区，而额外放大的分类器项会把样本更强地推向「分类器认为更像狗」的方向；$\gamma$ 越大，这股推力越强。课堂问答补充了三点适用条件：其一，为什么还要保留无条件得分项——分类器在分布外可能有误差、会把样本推向无意义甚至对抗的方向，得分函数保证你不至于跑离数据流形太远；其二，最朴素的形式里 $\gamma$ 是常数，同学提出可以做「先大后小」的调度（schedule），讲者认为是个好想法、但不清楚是否已有论文这么做；其三，梯度直接由自动微分对分类器网络求得，不需要额外的解析推导。

## 八、Classifier-Free Guidance：用「空类」把两个模型合成一个 [28:52 - 32:35]

无分类器引导（classifier-free guidance, CFG，Ho 与 Salimans 的工作）沿用同一核心，但把「判别项」从外部分类器里消掉。做法是从 classifier guidance 那个被倾斜的伪条件得分出发，反向再用一次贝叶斯规则：

$$\nabla_x\log p_t(c\mid x_t)=\nabla_x\log p_t(x_t\mid c)-\nabla_x\log p_t(x_t).$$

若 $\gamma=1$，代回后两项 $\log p_t(x_t)$ 恰好抵消，什么新东西都没得到；正因为 $\gamma>1$，把 $\gamma$ 分配进去就得到一个漂亮的解释——引导其实是「无条件得分与条件得分的混合」：

$$
\begin{aligned}
\nabla_x\log\tilde{p}_t(x_t\mid c) &= \nabla_x\log p_t(x_t)+\gamma\big(\nabla_x\log p_t(x_t\mid c)-\nabla_x\log p_t(x_t)\big)\\
&= (1-\gamma)\,\nabla_x\log p_t(x_t)+\gamma\,\nabla_x\log p_t(x_t\mid c)\\
&= (1-\gamma)\,\nabla_x\log p_t(x_t\mid c=\varnothing)+\gamma\,\nabla_x\log p_t(x_t\mid c).
\end{aligned}
$$

这里的条件得分是真正「名副其实」的得分，分类器彻底消失了。由于 $\gamma>1$，$1-\gamma<0$，解释也随之改变：不只是「更靠近狗」，还带一个负权重把样本从无条件分布（也就是猫、马等其余类别）往外推，于是更强烈地朝目标类靠拢。这个重心组合还有几个好记的边界：$\gamma=0$ 时退化为纯无条件模型，$\gamma=1$ 时是标准条件模型，只有 $\gamma>1$ 才进入「引导」区间；课件把推导链一直写到用 $c=\varnothing$ 替换无条件得分，正是为了让「一个网络、两种得分」在公式里落地。

![Classifier-Free Guidance (CFG) 的数学推导公式及训练策略说明](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0012_00-29-28.jpg)

图注：此页给出 CFG 的完整推导链与「训练等同条件扩散、但要额外用 dummy class $c=\varnothing$」的结论，正是正文从贝叶斯反解到单网络训练的落脚点。

训练策略才是 CFG 的关键：我们不想既训条件得分又另训一个无条件得分，也不想像 classifier guidance 那样额外养一个分类器。办法是在训练条件扩散模型时「偶尔把类别拿掉」——除了狗、猫、马，再学一个「什么都不是」的空类（dummy class）$c=\varnothing$。这样同一个网络既能条件于具体类别，也能条件于「空」，后者就是无条件得分；课件把结论写成一句话：训练与训练普通条件扩散模型完全相同，只是训练时也要用到 $c=\varnothing$。采样端把两者按上式组合即可：

```python
def guided_score(x_t, t, c, gamma, s_theta):
    s_uncond = s_theta(x_t, t, c=None)   # 空类 c=∅ 对应的无条件得分
    s_cond   = s_theta(x_t, t, c)        # 给定类别的条件得分
    return (1 - gamma) * s_uncond + gamma * s_cond   # gamma > 1
```

数学上这与 classifier guidance 等价，却只训练一个对象而不是「分类器 + 得分函数」两个。讲者也很坦率：这些方法在核心上「有点像 hack」，是先有效、后有大量研究去解释它为何成功、究竟在采样自什么分布。

## 九、CFG 的实证效果与副作用：低温采样、多样性与低密度区误差 [32:40 - 36:29]

效果有多明显？课件给出 OpenAI GLIDE 模型的对比：同一提示词下，右侧加了 CFG 的样本质量普遍高于左侧无引导的样本。讲者举了两组例子——「吃竹子的熊猫彩绘玻璃窗」和「客厅墙上挂着柯基画像」——并非每张都完美，但引导后的清晰度与贴合度一致地更好；他坦言这种稳定提升至今令他觉得 remarkable。

![OpenAI GLIDE 模型在有/无 Classifier-free Guidance 下的生成图像质量对比](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0013_00-32-41.jpg)

图注：此页并列 GLIDE 有／无 CFG 的生成图，标题直接写「sample quality higher」，为正文「引导稳定提升样本质量」提供视觉证据。

「CFG 到底在做什么」仍是一个活跃的研究方向，讲者归纳了文献里较公认的两条经验结论。第一条：增大引导强度 $\gamma$ 会带来更尖锐的「低温采样」（low-temperature sampling）。若分布有几个峰、峰间还有质量，$\gamma$ 增大后采样越来越集中在峰顶。课件引了两篇论文的可视化：一篇构造的条件分布是「一个主峰 + 若干小起伏」，随引导增强小起伏消失，只剩主峰；另一篇是三个峰、峰间有可观质量，增强引导后几乎只从三个模式采样、不再取峰间区域——即更偏向最高密度区。课件在这一页还列了两个理论参照：Bradley 与 Nakkiran（2024）把 CFG 解释为 predictor-corrector，以及 Karras 等（2024）的《Guiding a Diffusion Model with a Bad Version of Itself》（后者也在课程推荐阅读里）。

![Classifier-free Guidance 对生成分布的影响及引导强度（Guidance Strength）的可视化分析](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0014_00-34-22.jpg)

图注：此页以「What is CFG doing?」为题，画出无／有 CFG 的生成分布与 Guidance Strength 的变化，对应正文「低温采样、质量集中到高密度模式」的分析。

第二条：学到的得分函数在低密度区域的误差本来就更大——训练时这些区域见得少，估计自然更差；增大引导恰好绕开这些区域，于是避免了 $\gamma=1$ 或不引导时本会犯的错，样本主要来自学得较好的高密度区。两者合起来也点明了代价与适用条件：课程推荐阅读（Sander Dieleman 的《Guidance: a cheat code for diffusion models》）把引导概括为一次权衡——显著提升对条件的贴合度与整体观感，代价是牺牲多样性；在条件生成里这通常可接受，因为条件本身已经承载了我们真正在意的那部分变化，需要多样性时改条件即可。

讲者把这两条结论的性质说得很清楚：它们是「经验上论文们比较一致」的观察，而不是已经定论的理论；他甚至提到同事 Daniel 还分享过另一篇给出不同解释的论文，打算之后放到课程网站上，并说这个方向「仍然相当活跃」。

## 十、训练与调参实践：条件 dropout、γ 取值与适用条件 [36:44 - 42:22]

最后几段课堂问答把 CFG 的训练与调参边界讲得很实。先对比两种引导到底训了什么：classifier guidance 训练「无条件得分函数 + 时变分类器」两个彼此独立的对象；更常用的 CFG 只训练一个对象，且是端到端一起训的条件得分函数。损失函数与条件得分匹配完全相同，唯一区别在数据处理：把一部分样本的标签抹掉（zero out / delete the labeling），或干脆新增一个「无类别」标签（classless label）。之所以这样，是因为 CFG 的采样算法同时需要无条件得分与条件得分，而用「一个能条件于任意类、也能条件于空」的网络把它们一起学出来，比分别训两个模型省事得多。

一个很实际的边界随之而来：如果拿到的是一个完全没有条件输入能力的预训练模型，该怎么办？讲者的回答是——那就得换方案：可以另训一个分类器、退回去用 classifier guidance；但不重训就很难做 CFG，因为 CFG 需要「与类别相关的方向」来把样本推向目标，而这类方向必须从条件训练里学出来。

至于超参数，讲者给出的态度是「没有一刀切」。条件 dropout 的比例他坦言记不准具体数值，也不认为存在一个对所有任务都固定的比例；课堂讨论里被提到的常见量级是 10% 左右，课程推荐阅读给出的经验区间是 10–20%。真正被反复调的是 $\gamma$：人们把它当超参数，试一批取值，挑图像质量最好的（要么去刷某个 baseline 指标、要么纯看观感）。在本讲这套记号里 $\gamma=1$ 等于什么都没做、只得到普通条件得分，因此必须 $\gamma>1$；$\gamma$ 可以很大，讲者举例有时取到 9 仍能得到非常好的样本。他也提醒文献里存在不同参数化，有的写法把引导系数记作 0 到 1 之间的数，读论文时要先看清记号再比较数值。

## 十一、逆问题的设定：从被损坏的测量中恢复样本 [42:28 - 44:49]

全讲最后一个模块是逆问题（inverse problems）导论。设定是：想恢复一批原本采自 $p_0$ 的样本 $x_0$，但拿不到干净样本，只拿到被某种腐蚀过程损坏过的测量 $y$。腐蚀模型（corruption model）通常写成

$$y=\mathcal{A}(x_0)+\sigma_y z,\qquad z\sim\mathcal{N}(0,I),$$

其中 $\sigma_y\ge 0$ 是非负参数，$\mathcal{A}$ 是对 $x_0$ 的腐蚀算子，很多时候取线性。图像修复（inpainting）里 $\mathcal{A}$ 相当于「关掉一部分像素」，$y$ 就是方块之外剩下的图像；讲者用一张缺了一块的汉堡图说明目标——补齐那块方块里「汉堡应该长什么样」的一个样本；手机广告里「把背景里的人擦掉」同样是修复，即推断被遮挡区域背后该是什么。上色（colorization）是从黑白图猜彩色版本，超分辨率（super resolution）与运动去模糊（motion deblurring）也在此列，后者可表示成线性变换——对邻域像素做卷积／平均。

这些任务的共同点是「信息不完整的图像」：修复是关掉一部分像素、上色是丢掉颜色通道、超分与去模糊是降采样或邻域平均，而 $\mathcal{A}$ 在多数情形下都能写成线性算子。讲者也提到，这类例子在课程更早的时候曾简要出现过；课件把它们并列列出，正是为了说明同一个框架能覆盖多种不同的腐蚀方式。

![逆问题设置幻灯片，展示目标公式及图像修复、上色、超分等应用示例](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0015_00-42-33.jpg)

图注：此页给出逆问题的目标与腐蚀模型 $y=\mathcal{A}(x_0)+\sigma_y z$，并配修复、上色、超分、去模糊等示例，对应正文对「测量如何被损坏、要恢复什么」的设定说明。

值得留意的是「解」的定义并不唯一：什么算一个好样本，可以是后验期望 $\mathbb{E}[x_0\mid y]$，也可以是最大后验估计（maximum a posteriori, MAP）。但扩散模型本质上是采样算法，所以它不直接给某个点估计，而是去近似条件得分 $\nabla_x\log p_t(x\mid y)$，从而采样自 $p(x\mid y)$。这一步又把我们拉回本讲的主线：无论条件信息是类别标签 $c$ 还是测量 $y$，条件生成在数学上都是「把无条件得分换成条件得分」。

## 十二、用扩散模型解逆问题：朴素解法与贝叶斯通用解法 [44:49 - 48:58]

怎么求这个条件得分？讲者给出两条路线并做了对比。

朴素解法：收集成对的 $(x,y)$ 数据（彩色图／对应黑白图、带挖空区域的图／对应干净图），把 $y$ 当作条件信息，训一个条件扩散模型，甚至照样可以用 CFG。这完全行得通，但极不灵活：花大力气训出来的网络只适用于一种逆问题任务，想从修复换到上色，就得从头再训一个网络。

通用解法仍是用得分函数的贝叶斯规则，把 classifier guidance 里的分类器换成文献里称为测量匹配项（measurement matching term）的第二项：

$$\nabla_x\log p_t(x_t\mid y)=\underbrace{\nabla_x\log p_t(x_t)}_{\text{无条件得分}}+\underbrace{\nabla_x\log p_t(y\mid x_t)}_{\text{测量匹配项}} .$$

做法是：只训一个不依赖具体腐蚀测量的无条件得分函数；到采样时，根据已知的 $y\mid x_0$ 分布去近似 $p_t(y\mid x_t)$、对其取对数梯度，再与无条件得分相加，得到用于采样的条件得分。它的好处是灵活——换任务时无条件得分照用，只需为新的腐蚀模型重新近似一次测量匹配项；代价是这一项往往不好近似。讲者说，即便限定在线性逆问题里，这个领域也几乎是「人们把什么方法都试一遍」，有些在某些情形下有效，据他所知并没有一个公认的通用正解，往往 case by case；但「训一个通用无条件得分 + 采样时现算测量匹配项」确实是覆盖大量情形的总框架。

两条路线的取舍因此可以归结成「灵活 vs 好算」：朴素解法把每一种腐蚀都烘进网络权重里，准但不通用；通用解法把腐蚀知识留到采样时，用已知的 $p(y\mid x_0)$ 去推 $p_t(y\mid x_t)$，换任务不必重训，却要面对这一项难以精确近似的代价。讲者还表示，若想深入线性逆问题里人们具体怎么做，可以在答疑时间或线下再聊。

![逆问题概览幻灯片，对比朴素解法与基于贝叶斯规则的通用解法](/coursenotes/mit-6s183-diffusion-iap-2026/l03-conditioning-and-guidance/kf_0016_00-44-50.jpg)

图注：此页把逆问题解法写成与前面 guidance 同构的贝叶斯分解（无条件得分 + $\nabla_x\log p_t(y\mid x_t)$），对应正文「把分类器项换成测量匹配项」的推广。

## 要点回顾

- 主线：从 $p(x)$ 的无条件采样到 $p(x\mid y)$ 的条件采样；条件 $y$（类别场景记作 $c$）是把「偏好」编码进生成的载体。
- 铺垫：$\mathbb{E}[\epsilon\mid x_t]=-\sigma_t\nabla\log p_t(x_t)$，去噪器与得分函数 $s^*(x_t,t)=\nabla\log p_t(x_t)$ 互为仿射变换；ODE-Flow 与反向 SDE 遍历同一概率路径，共用这一关键对象。
- 训练：$\nabla\log p_t(x_t)$ 无闭式解，但 $\nabla\log p_{t|0}(x_t\mid x_0)=-(x_t-x_0)/\sigma_t^2$ 有；Tweedie 公式把无条件得分写成条件得分的后验期望，再用「最小二乘最优解 = 条件期望」得到可算的 $\mathcal{L}_{\mathrm{SM}}$。直接回归 $\epsilon$ 与之等价且数值更稳。
- 条件化：把数据换成 $(x_0,c)$、把网络换成 $s_\theta(x_t,t,c)$；速度场 $v=-\dot{\sigma}_t\sigma_t\nabla\log p_t$ 换成 $v_c=-\dot{\sigma}_t\sigma_t\nabla\log p_t(\cdot\mid c)$，采样流程不变。
- 动机：高维下朴素条件采样因得分误差而质量差，guidance 用一个采样期超参数事后提升质量。
- Classifier Guidance：$p_t(x_t\mid c)\propto p_t(x_t)p_t(c\mid x_t)$，得分 = 无条件得分 + 时变分类器梯度；乘 $\gamma>1$ 放大分类器项，把样本推向目标类；需额外训练噪声依赖分类器，保留得分项可防止跑偏。
- CFG：反向用贝叶斯规则消掉分类器，$\nabla\log\tilde{p}_t=(1-\gamma)\nabla\log p_t+\gamma\nabla\log p_t(x_t\mid c)$；训练时随机置为 $c=\varnothing$（条件 dropout，经验 10–20%），单网络同时给出条件与无条件得分。
- 效果与代价：GLIDE 等显示质量稳定提升；$\gamma$ 增大导致低温采样、集中到高密度模式，并绕开得分函数误差较大的低密度区；代价是多样性下降。$\gamma=1$ 无引导，$\gamma$ 可取到 9 这类大值，需按任务调参。
- 边界：完全无条件能力的预训练模型无法直接做 CFG，只能退回到 classifier guidance 或重训。
- 逆问题：$y=\mathcal{A}(x_0)+\sigma_y z$，目标采自 $p(x\mid y)$；朴素解法训 $(x,y)$ 条件模型但不灵活，通用解法用「无条件得分 + 测量匹配项」在采样时现算，灵活但近似困难、暂无公认通用解。

## 视频来源

https://www.youtube.com/watch?v=HYIhJGUycjQ
