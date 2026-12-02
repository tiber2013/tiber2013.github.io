---
title: "第 2 讲 · 扩散的多种视角：同一组边缘分布下的 ODE、SDE 与等价参数化"
description: "MIT 6.S183：扩散模型实践导论（IAP 2026） 中文图文笔记"
---

# 第 2 讲｜扩散的多种视角：同一组边缘分布下的 ODE、SDE 与等价参数化

> **MIT 6.S183：扩散模型实践导论（IAP 2026） · L02** ｜ 42 分钟 ｜ [原视频](https://www.youtube.com/watch?v=-ML7zwmUjvo)

## 核心结论

本讲把「扩散模型」拆成一组彼此等价的数学表述：它只规定了每个时刻的边缘分布 $p(x_t)$，至于如何从噪声走回数据，确定性或随机的遍历方式可以自由选择。确定性一路给出传输方程、概率流 ODE 及其欧拉离散 DDIM；随机一路给出 SDE、Fokker-Planck 方程与相应的离散 DDPM。连接两者的枢纽是 score $\nabla\log p_t(x)$，而 Tweedie 公式进一步说明：预测噪声、预测原始数据、预测 score、预测速度场这四种参数化，在涉及 $x_t,\sigma_t,\dot{\sigma}_t$ 的仿射变换下完全等价。因此论文里看似花哨的名字（去噪、分数匹配、流匹配）底层是同一个模型，读懂这条主线就掌握了扩散模型「引擎盖下」的全部数学。

## 一、全景与动机：扩散模型在学什么，本讲的五张视角地图 [00:00 - 02:31]

本讲是 MIT 6.S183《A Practical Introduction to Diffusion Models》(IAP 2026) 的第 2 讲，课件署名 Daniel Pfrommer，时间为 2026 年 1 月 7 日（课程安排 M/W/F 10:00–11:00，Room 32-144）。第 1 讲留下的图景是：扩散模型（diffusion model）受布朗运动（Brownian motion）启发，先用一个前向过程（forward process）逐步给数据加高斯噪声，再学习一个反向过程（reverse process）把噪声去噪（denoising）回数据。本讲要往里走一层，专讲「数学背后的数学」：把描述扩散模型的不同形式体系（formalism）与框架摆在一起，回答两个更根本的问题——究竟怎样从一个扩散模型采样，以及这个模型学到的到底是什么。

![布朗运动模拟轨迹图与扩散模型回顾幻灯片](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0001_00-00-42.jpg)

图中多条布朗运动模拟路径 $X_t$（$t\in[0,T]$）与终点处的分布直方图，正是本讲回顾的起点：前向加噪把结构化数据扩散成一团噪声。

讲师开场就给出路线图：① 符号记法，连续与离散扩散过程；② 确定性采样，传输方程（transport equation）与 Flow-ODE；③ 对应的离散采样器 DDIM；④ 随机采样，SDE 与 Fokker-Planck；⑤ 模型表示之间的转换——x0-prediction、ε-prediction、v-prediction、score-prediction；最后再补上随机 SDE 的离散对应 DDPM。课程主页的讲次大纲把这一讲概括为「Derivation of DDPM and DDIM, SDE reversal and probability flow ODE，以及 Fokker-Planck 与物理的联系」，正好与这段路线对应。

![扩散模型视角与解释的五个核心主题列表，涵盖符号、确定性/随机采样及模型表示转换](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0002_00-02-07.jpg)

这张大纲页逐条列出本讲的五个主题（连同收尾的 DDPM 共六块），后文各章正是按这张地图把「视角」一块块拆开。

为什么值得专开一讲？课程推荐阅读中 Sander Dieleman《Perspectives on diffusion》开篇就指出：随便抽两篇扩散论文，引言里对模型类的描述往往大相径庭，这既令人困惑（难以看出论文与实现之间的等价关系），又富有启发（每种视角都揭示新的联系、催生新想法）。本讲的目的就是把这些「方言」翻译成同一套坐标：只要牢牢抓住「每个时刻的边缘分布是什么」，就能在确定性语言与随机语言、连续语言与离散语言之间自由切换，而不被名词迷惑。

## 二、符号地基：离散过程与连续过程 [02:31 - 05:55]

定义扩散过程有两种自然写法。离散过程（discrete process）取有限个时间步：

$$t \in \{1,\ldots,T\},\qquad \sigma_t \in \{\sigma_1,\ldots,\sigma_T\},\qquad x_t \in \{x_1,\ldots,x_T\}$$

其中约定 $t=0$ 对应原始数据；噪声水平 $\sigma_1,\ldots,\sigma_T$ 单调递增（$\sigma_1$ 很小、$\sigma_T$ 很大，间距可自行选择）；每个扩散样本服从边缘分布

$$x_t \stackrel{\mathrm{dist}}{=} x_0 + \sigma_t\,\epsilon,\qquad \epsilon \sim \mathcal{N}(0,I).$$

注意这里的等号是「分布相等」（$\stackrel{\mathrm{dist}}{=}$），不是逐样本相等：它只规定随机变量 $x_t$ 服从什么分布，不规定 $x_t$ 具体由哪个 $x_0$、哪个 $\epsilon$ 生成。

![离散扩散过程的数学定义，包含时间步、噪声水平集合及高斯分布的加噪公式](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0003_00-03-31.jpg)

图中把离散定义的三行集合与 $x_t\stackrel{\mathrm{dist}}{=}x_0+\sigma_t\epsilon,\ \epsilon\sim\mathcal{N}(0,I)$ 并列写出，是本章离散侧公式的直接出处。

连续过程（continuous process）把时间换成连续区间：

$$t \in [0,1],\qquad \sigma:[0,1]\to\mathbb{R}_{\geq 0},\qquad x:[0,1]\to\mathbb{R}^d,$$

$$x(t) \stackrel{\mathrm{dist}}{=} x(0) + \sigma(t)\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),\qquad \sigma(0)=0.$$

$\sigma$ 是从时间到非负噪声水平的函数，$x(t)$ 是每个时刻取值于 $\mathbb{R}^d$ 的随机变量（随机过程），$\sigma(0)=0$ 保证 $t=0$ 处没有噪声、就是原始数据。两种写法都见于文献：早期论文多用离散，如今更多论文用连续过程再离散化，因为「数学会简单得多」，这也是本讲的选择。离散侧还附带一个工程自由度：$\sigma_1,\ldots,\sigma_T$ 只要保持单调递增、从很小走到很大即可，彼此的间距可以自行安排（也就是噪声调度 noise schedule 怎么排），定义本身并不绑定某一种具体取法；连续侧则由函数 $\sigma(t)$ 与边界 $\sigma(0)=0$ 承担同样的角色。

另一个值得先分清的细节是 $\stackrel{\mathrm{dist}}{=}$ 与 $=$。定义只说 $x_t$ 与 $x_0+\sigma_t\epsilon$ 分布相同，并没有把某个具体的 $x_t$ 绑定到某个具体的 $(x_0,\epsilon)$；这一点在第三章会被放大成「只定边缘、不定联合」，在第四章又会被随机插值特意收紧成严格等式。两处看似相反的处理，正是同一记号在不同目的下的两种用法。

关键在于连续过程是离散过程的推广：只要在 $[0,1]$ 里挑一组时间点 $\{t_1,\ldots,t_T\}$，令

$$x_1 = x(t_1),\ \sigma_1=\sigma(t_1),\ \ldots,\ x_T=x(t_T),\ \sigma_T=\sigma(t_T),$$

离散定义里的所有条件依然成立。于是本讲所有推导都用连续过程书写，等到真正采样时再「以某种方式离散化」。为书写轻便，讲师又约定：后文仍用下标记时间，$\sigma_t := \sigma(t)$、$x_t := x(t)$，但 $t$ 始终是 $[0,1]$ 上的连续量，$\sigma$ 与 $x$ 都是 $t$ 的函数——这只是免去满纸括号的记号约定，不改变连续性本身。

![从连续过程离散化得到离散过程的推导示意图及公式](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0004_00-04-55.jpg)

图中 $x_1=x(t_1),\ \sigma_1=\sigma(t_1)$ 等说明「离散变量只是连续函数在采样点 $t_i$ 处的取值」，正是本章「连续推广离散」那一步的可视化。

把「先连续、后离散」当作适用条件记牢：本讲所有优美结论都在连续时间下成立，落到代码里必定带一个离散化误差，采样步数就是这个误差的旋钮。

## 三、扩散过程只定义了边缘分布：遍历方式的自由度 [05:55 - 07:55]

把上章公式再读一遍，会得到一个容易被忽略、却贯穿全讲的事实：

$$x_t \stackrel{\mathrm{dist}}{=} x_0 + \sigma_t\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),\qquad \sigma_0=0$$

只给出了每个时刻 $t$ 的边缘分布（marginal distribution）$p(x_t)$。它完全没有规定不同时刻 $x_s$ 与 $x_t$ 之间如何关联——联合分布（joint distribution）$p(x_s,x_t)$ 是「取决于我们采用的采样方法或过程」的，课件把这句写成了显式注记。换句话说，扩散过程只画好了每个时间切片上密度长什么样，并没有画出从 $x_1$ 走到 $x_0$ 的路径。

![扩散过程定义幻灯片，展示边缘分布公式及联合分布依赖采样方法的说明](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0005_00-06-20.jpg)

这页把 $x_t\stackrel{\mathrm{dist}}{=}x_0+\sigma_t\epsilon,\ \sigma_0=0$ 与「只定义 $p(x_t)$、联合分布取决于采样方法」并列，是本章论点的直接依据。

讲师用一张图把这点讲活：在 $t=0$ 处是两个高斯的混合（一个双峰分布），随 $t$ 增大逐渐被噪声抹平，到 $t=1$ 变成单个高斯；为了不让方差爆炸，他还把分布重标定（rescale）到单位方差。热力图的含义是：扩散过程只负责「每个 $t$ 切片上 $x_t$ 该服从什么分布」，而一旦这些 $p(x_t)$ 给定，从 $x_1$ 遍历回 $x_0$ 的方式可以有很多条，既可以是随机的（stochastic），也可以是确定性的（deterministic）。课件用两个记号把这件事钉得很清楚：被定义的是一族边缘密度 $p(x_t)$，没被定义的是跨时刻的联合 $p(x_s,x_t)$——后者写成什么，完全由我们随后挑选的采样过程决定。换句话说，「扩散过程」在本讲里指的不是某一条具体的样本轨迹，而是一组时间切片上的分布约束。

两种选择在直觉上差别很大。确定性遍历里，$x_1$ 与 $x_0$ 一一对应，起点可以看成终点的一种隐变量（latent），映射可复现；随机遍历里，采样途中持续注入噪声，起点只是纯噪声，与终点不再一一对应，也谈不上 latent 直觉。但二者被要求遍历的是同一组边缘分布——这正是后面几章要证明的等价性。可以说，「只定边缘、不定联合」是全讲所有等价关系的源头：正因为联合分布没被钉死，我们才既能构造确定性的概率流 ODE，也能构造随机的反向 SDE，边缘相同而逐样本行为截然不同。

## 四、随机插值：把分布等式升级为严格等式 [07:55 - 09:15]

面对「只给了边缘分布」的处境，最朴素的想法是直接把 $\stackrel{\mathrm{dist}}{=}$ 改成 $=$：采样一个 $x_0$、采样一个 $\epsilon\sim\mathcal{N}(0,I)$，然后令

$$x_t = x_0 + \sigma_t\,\epsilon.$$

这就是随机插值（stochastic interpolant）：在原始数据与噪声之间做线性插值，故名。按定义这样得到的 $x_t$ 恰好服从 $p(x_t)$，所以它确实「生成了 $p(x_t)$ 的样本」。

![随机插值采样过程示意图，展示数据分布随时间演变为高斯噪声的热力图及对应公式](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0006_00-08-26.jpg)

热力图把数据分布沿 $x_t=x_0+\sigma_t\epsilon$ 的线性插值路径一路推到标准高斯，直观对应本章「把分布等式变成严格等式」的构造。

但它对数据生成几乎没用。要得到某个 $x_t$（或任何 $x_s$），必须先有一个 $x_0$ 和一个 $\epsilon$；而 $x_0$ 恰恰是我们最终想生成的东西，于是这条路径在采样目的上是自我循环的。它的价值在训练（training）：训练时需要对 $x_t$ 求期望、需要大量带噪声的样本，此时手上本来就有真实数据，只要「采样噪声 + 采样数据」就够。讲师因此把它定位成「训练时怎么采样 $x_t$」的工具，而不是「怎么从噪声生成数据」的算法——这一分工是理解后面所有采样器的前提。

这一步还埋下一个伏笔：随机插值里的 $x_t = x_0+\sigma_t\epsilon$ 是严格等式，而非分布等式。正因为是严格等式，第十章才能合法地把 $\epsilon = (x_t - x_0)/\sigma_t$ 代进条件期望里做代数变形——那是 Tweedie 公式推导的前提。换句话说，本讲看似「没用」的这条路径，恰恰为「模型到底在学什么」提供了可推导的立足点。

## 五、确定性采样：Flow-ODE、传输方程与速度场的解 [09:15 - 13:23]

既然随机插值不能用于生成，「退而求其次」最自然的做法就是学一个流（flow）：让模型在每个位置、每个时刻给出一个速度矢量 $v(x,t)$，从纯噪声 $x_1$ 出发沿这些速度场积分（solve an ODE），一路被「推」回数据。形式化地，要找 $v$ 使得

$$\dot{x}_t = v(x_t,t),\qquad x_1 \sim \mathcal{N}(0,\sigma_1^2 I)$$

的解在每个 $t$ 都满足 $x_t \stackrel{\mathrm{dist}}{=} x_0 + \sigma_t\epsilon$。课件给出的前提是 $\sigma_1 \gg 0$：只有终点噪声水平足够大，$p_1$ 才近似一个已知的纯高斯，我们才能从一个「会采样的分布」出发；否则起点本身还得从数据分布来，又回到循环。一旦构造出这样的 $v$，从 $x_1$ 到 $x_0$ 的映射就是确定性的——不再注入噪声，$x_1$ 可以视为 $x_0$ 的一种 latent。这是确定性采样（deterministic sampling）/ 概率流 ODE（probability flow ODE）的直觉起点。

![Flow-ODE确定性采样示意图，展示概率流在时间维度上的向量场分布](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0007_00-10-33.jpg)

向量场图把 $\dot{x}_t = v(x_t,t)$ 画成每个时刻的概率流箭头，正是本章要反解的那个速度场 $v$。

问题变成：什么样的速度场会让密度按指定方式演化？答案由传输方程（transport equation，也叫连续性方程 continuity equation）给出：若一族时变密度 $p_t(x)$ 与流 $v(x,t)$ 和 ODE $\dot{x}_t=v(x_t,t)$ 相容，则满足

$$\frac{\partial p_t(x)}{\partial t} + \nabla\cdot\big(v(x,t)\,p_t(x)\big) = 0.$$

这是个偏微分方程（PDE）。它的含义是「守恒式」的：某点密度随时间的变化，等于速度场乘以密度之后的散度（divergence）的负值，而散度刻画的是有多少「流量」流进或流出该点。讲师特意给了这个 flow interpretation——把散度读成「流进 / 流出某点的量」，整条方程就只是「密度只能被流搬运」。于是给定 $v$，密度如何演化就被这个方程完全决定；反过来，我们要为特定的 $p_t(x)$（即 $x_t\stackrel{\mathrm{dist}}{=}x_0+\sigma_t\epsilon$ 的分布）解出 $v$。留意这与第九章的 Fokker-Planck 属于同一类「连续性方程」：一个管 ODE、一个管 SDE，后者是前者的随机推广。

讲师坦言「解 PDE 更像艺术而非科学」，于是直接给出解、并把验证留作作业（提示用特征函数 characteristic function 代入检验）：

$$v(x_t,t) = \dot{\sigma}(t)\,\mathbb{E}[\epsilon\mid x_t],\qquad x_t = x_0+\sigma_t\epsilon.$$

注意 $\dot{\sigma}(t)$ 是噪声水平对时间的导数，而 $\mathbb{E}[\epsilon\mid x_t]$ 正是上一讲所说「模型实际在学的东西」——给定加噪样本、预测所加噪声的条件期望。有了 $v$，从完全噪声化的分布 $p_1$ 出发解 $\dot{x}_t = v(x_t,t)$ 反向走回数据，就得到第一个采样算法。讲师特别提醒这里仍是分布等式：ODE 只保证边缘分布对，不保证某个 $x_1$ 逐点对应某个真实 $x_0$；「确定性」指的是给定起点后路径确定，而非「能反推出真实数据」。

![Transport Equation幻灯片补充内容，给出速度场v的解析解形式](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0008_00-12-39.jpg)

这页给出速度场的解析解 $v(x_t,t)=\dot{\sigma}(t)\mathbb{E}[\epsilon|x_t]$，把「要找的流」落实为「噪声预测模型乘以 $\dot{\sigma}$」，是本章的落点。

## 六、从连续流到 DDIM：一次欧拉离散化 [13:23 - 15:44]

把上章的连续 ODE 流与上一讲见过的 DDIM 并排放，等价关系就清楚了。连续侧是

$$\dot{x}_t = v(x_t,t),\qquad v(x_t,t)=\dot{\sigma}(t)\,\mathbb{E}[\epsilon\mid x_t],$$

其中 $\mathbb{E}[\epsilon\mid x_t]$ 用神经网络 $\epsilon_\theta$ 参数化、通过「尽量复原所加噪声」的损失来训练。离散侧的 DDIM（denoising diffusion implicit models）采样器在时间步 $t=N,\ldots,1$ 上反向迭代：

```text
Algorithm 1  DDIM sampler
for t = N, ..., 1 do
    x_{t-1} <- x_t + (σ_{t-1} - σ_t) ε_θ(x_t, σ_t)
return x_0
```

把 $\dot{\sigma}(t)$ 离散化，它就退化成相邻两个噪声水平之差 $(\sigma_{t-1}-\sigma_t)$；把 $\dot{x}_t$ 换成一步差分，就得到上面那行更新。因此课件直接写明：「DDIM 采样算法不过是连续 ODE 流的欧拉离散化（Euler discretization）」。讲师补充，这一点是在 DDIM 提出之后才被更充分地认识到；确切地说，是在无噪声（noiseless）情形下，DDIM 就是这条 ODE 的一个欧拉离散。

![DDIM采样器回顾：连续ODE流与离散算法的对比及欧拉离散化结论](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0009_00-15-28.jpg)

这页把连续 ODE 流与离散 DDIM 的 Algorithm 1 并排，并明确写出「DDIM 就是连续 ODE 流的欧拉离散化」，是本章结论的直接依据。

由此得到第一个完整视角：训练一个预测噪声的网络 $\epsilon_\theta$，再用 $v=\dot{\sigma}\,\epsilon_\theta$ 沿流反向积分即可采样，数学上完全自洽。适用条件与代价也很清楚：采样途中不注入噪声、给定 $x_1$ 结果可复现，因而步数可以很少、速度快；但离散化越粗，欧拉误差累积越明显，只有把流切得越细、采样步数越多，对 ODE 的逼近才越忠实、样本质量越高。这解释了实践中「步数换质量」的经验规律，也划定了确定性采样「快但受离散误差约束」的边界。

## 七、随机反向过程：动机，以及 SDE 的基本语法 [15:44 - 22:11]

遍历同一组边缘分布还有第二条路，而且历史上更早被采用：随机反向过程（stochastic reverse process）。原始扩散形式体系里，前向过程给数据加噪是随机的，反向过程从噪声走回数据也用随机过程——采样过程中持续注入噪声。于是与 ODE 不同，起点 $x_1$ 与终点 $x_0$ 不再一一对应：$x_1$ 就是纯噪声，谈不上是 $x_0$ 的 latent，最终落到哪个样本由沿途注入的噪声与微小修正共同决定。

代价与收益并存：随机反向过程需要多得多的离散步数，明显慢于 DDIM 这类确定性采样；但经验上它产出更高品质的样本。讲师给出的「folklore（民间共识）」式解释是鲁棒性——即便模型对「该往哪走」的流估计略有偏差，随机游走仍有一定概率把轨迹「撞回」正确方向，噪声因此给模型加了一层容错。这个解释是定性的、非定理，属于实践观察而非本讲推导的结论。

要写清这条路径，需要随机微分方程（stochastic differential equation, SDE）。它的外形像常微分方程（ODE）多了一项：

$$\mathrm{d}x = f(x,t)\,\mathrm{d}t + \rho(x,t)\,\mathrm{d}B_t,$$

三项各有名字：$f$ 是漂移项（drift term），控制过程均值如何漂移；$\rho$ 是扩散项（diffusion term），控制注入随机游走的噪声强度；$B_t$ 是布朗噪声（Brownian noise）过程。若把 $\rho$ 置零，就退回普通 ODE $\mathrm{d}x=f\,\mathrm{d}t$；若令 $f=0,\ \rho=1$，则 $\mathrm{d}x=\mathrm{d}B_t$，只是单调累加噪声。可见 ODE 只是 SDE 在 $\rho=0$ 时的退化特例，$\rho$ 就是「随机性旋钮」。这种「漂移管均值、扩散管噪声强度」的分工，在后面的反向 SDE 与 DDPM 里会一直沿用：$f$ 决定往哪个方向走，$\rho$ 决定沿途抖多大。

![随机游走与随机微分方程（SDE）的基础公式展示](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0010_00-18-17.jpg)

这页给出 $\mathrm{d}x=f(x,t)\mathrm{d}t+\rho(x,t)\mathrm{d}B_t$ 并标出 drift / diffusion / Brownian noise 三项，是本章 SDE 语法的出处。

理解 SDE 最容易的方式是看小步长 $\Delta t$ 的欧拉式离散：

$$x_{t+\Delta t} \approx x_t + f(x_t,t)\,\Delta t + \rho(x,t)\,w_t\sqrt{\Delta t},\qquad w_t\sim\mathcal{N}(0,I).$$

那个 $\sqrt{\Delta t}$ 是全部麻烦的根源，也是 SDE 区别于 ODE 的核心。原因来自高斯相加的性质：两个正态随机变量相加时是方差相加，因此噪声项若要让方差随时间线性增长，其标准差必须按 $\sqrt{\Delta t}$ 缩放、方差才是 $\Delta t$。麻烦在于，此时 $\mathrm{d}B_t^2$ 与 $\Delta t$ 同阶，并不像常微分方程里的 $\mathrm{d}t^2$ 那样衰减得足够快、可以略去，于是 SDE 上的微积分会冒出一堆复杂关系；讲师只点明「必须非常小心」，本讲不展开。对我们而言，把 SDE 理解成「每一步都注入一次噪声的、$\Delta t\to 0$ 极限下的 ODE」就够了。

![解释扩散项中根号Δt因子的作用：使方差随时间线性增加](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0011_00-21-05.jpg)

图中批注「Scales with square root so that variance increases linearly with time」点明 $\sqrt{\Delta t}$ 的作用，对应本章对方差线性增长的解释。

## 八、反向 SDE 与 Fokker-Planck：密度如何演化 [22:11 - 29:29]

SDE 与 ODE 还有一个根本差别：它不能直接反向。ODE 只要把 $\Delta t$ 变号就能倒着积分；SDE 里 $\Delta t$ 藏在平方根下，负数开方没有意义，而且「去掉噪声」本身就需要预先知道当初加了什么噪声，逻辑上不成立。因此 SDE 是有方向（directional）的对象：$t=0\to1$ 的前向 SDE 与 $t=1\to0$ 的反向 SDE 是两套不同的方程。课堂上还就这一点有一段问答：学生问反向积分时 $\Delta t$ 为负、平方根怎么处理，讲师的回答是——不把 $\Delta t$ 取负，「反向 SDE 就当作一个独立的对象单独定义」，并在时间符号上加左箭头以示区别。

于是反向 SDE 的离散与连续形式写成

$$x_{t-\Delta t} \approx x_t - f(x_t,t)\,\Delta t + \rho(x,t)\,w_t\sqrt{\Delta t},$$

$$\mathrm{d}x = f(x,t)\,\overleftarrow{\mathrm{d}t} + \rho(x,t)\,\overleftarrow{\mathrm{d}B_t}.$$

关键的反直觉之处：反向走的时候仍在加噪声。所以若用相同的 $f,\rho$ 先跑前向、再跑反向，不会回到出发的样本（两边都在注入噪声）。不过存在办法把一个前向 SDE 转成「边缘分布等价遍历、但样本不同」的反向 SDE，只是要换一个 $f$——这正是本讲后面要求解的东西。

![Backwards-in-time SDEs 幻灯片，展示离散近似与连续形式公式及不对称性说明](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0012_00-23-54.jpg)

这页把反向离散式 $x_{t-\Delta t}\approx x_t - f\Delta t+\rho w_t\sqrt{\Delta t}$ 与带左箭头的连续式并列，并强调「反向与正向积分不对称」，对应本章前半。

要挑这个 $f$，工具是福克-普朗克方程（Fokker-Planck equation），它源自物理，回答「给定一条 SDE 与起始密度，密度如何演化」。课件给出的是简化（Simplified）且专门针对反向 SDE 的版本：对

$$\mathrm{d}x = f(x,t)\,\overleftarrow{\mathrm{d}t} + \sqrt{2\rho(t)}\,\overleftarrow{\mathrm{d}B_t},\qquad \rho(t)\ge 0,$$

（注意扩散项前是 $\sqrt{2\rho(t)}$）相容的密度当且仅当满足

$$\frac{\partial p_t(x)}{\partial t} + \nabla\cdot\Big(\big[f(x_t,t) + \rho(t)\,\nabla\log p_t(x)\big]\,p_t(x)\Big) = 0.$$

把它与第五章的传输方程对照：当 $\rho(t)=0$ 时，额外的项消失、$f$ 退化为 $v$，方程精确还原为 ODE 的传输方程——transport equation 就是 Fokker-Planck 在 ODE 下的特例。

多出来的 $\rho(t)\nabla\log p_t(x)$ 里的 $\nabla\log p_t(x)$ 是个特殊对象，称为分数函数（score function），正式名 Stein score（为与其它「score」区分）。它的直觉很干净：把正态分布代进去，$\nabla\log p_t(x)$ 是指向均值的向量，也就是指向密度更高的区域。因此当 $\rho(t)>0$ 注入随机游走时，Fokker-Planck 多出的这一项刻画了「噪声如何依赖于当前密度、扰动密度的演化」。讲师称它是本讲「最大的方程」：扩散模型里想做的几乎任何数学，都能化成某种形式的 Fokker-Planck；但他也建议「能不用 SDE 就别用」，因为 ODE 路径简单得多。另外要留意，这里写的是反向 SDE 专用版本，前向 SDE 的 Fokker-Planck 需要把部分加号改成减号。

![Fokker-Planck 方程作为 SDE 连续性方程的简化形式及条件](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0013_00-26-43.jpg)

图中给出 $\sqrt{2\rho(t)}$ 形式的 SDE 与含 $\rho(t)\nabla\log p_t(x)$ 的连续性方程，并注明 $\rho(t)=0$ 退化为 ODE 传输方程，是本章 Fokker-Planck 的出处。

## 九、随机采样的漂移项：让 SDE 与 ODE 遍历同一组边缘 [29:29 - 31:49]

现在把两条线接起来。左边，我们已知 $p_t(x)$ 与 $v(x,t)$ 满足传输方程（ODE 视角）

$$\frac{\partial p_t(x)}{\partial t} + \nabla\cdot\big(v(x,t)\,p_t(x)\big)=0;$$

右边，参数为 $f,\rho$ 的反向 SDE 满足上面那条 Fokker-Planck。目标是选一个漂移 $f(x,t)$，使两个方程解出的 $p_t(x)$ 相同——也就是让随机采样器与 ODE 采样器遍历同一组边缘分布。两条方程都长成「$\partial_t p_t + \nabla\cdot(\text{某矢量场}\times p_t)=0$」的形式，差别只在括号里的矢量场：ODE 侧是 $v$，SDE 侧是 $f+\rho\nabla\log p_t$。要让两者对任意 $p_t$ 给出同一个解，最直接的充要条件就是让这两个矢量场相等，于是把两式的散度项逐项比对即可读出答案：

$$f(x,t) = v(x,t) - \rho(t)\,\nabla\log p_t(x).$$

把它代回 Fokker-Planck，$\big[f+\rho\nabla\log p_t\big]p_t$ 里的后两项相消，正好还原成 $\nabla\cdot(v p_t)$，于是右侧方程变回左侧的传输方程。讲师把含义讲得很直白：给定一个用来演化样本的速度 $v$，只要再知道 score，就能构造出一条边缘分布与 ODE 等价的随机游走——score 正是连接确定性语言与随机语言的枢纽，$\rho(t)$ 则决定要注入多少随机性。

![Stochastic Sampling 幻灯片，对比 ODE 与 SDE 连续性方程并说明选取 f(x,t) 的目标](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0014_00-29-32.jpg)

这页把 ODE 的传输方程与 SDE 的连续性方程并排，目标是「选 $f$ 让两者解相同」，正是本章要解的匹配问题。

![随机采样中SDE与Fokker-Planck方程的等价性推导及f(x,t)表达式](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0015_00-30-56.jpg)

图中给出结论 $f(x,t)=v(x,t)-\rho(t)\nabla\log p_t(x)$，把随机采样器的漂移与速度场、score 直接连起来。

于是「最后几步」的拼图只剩一块：课件把 $v$ 写成 $v(x,t)=\dot{\sigma}_t\,\epsilon^*(x,t)$（其中 $\epsilon^*(x,t)=\mathbb{E}[\epsilon\mid x_t]$ 是噪声预测网络），这部分已经能建模；但 $\nabla\log p_t(x)$ 这一项怎么也用 $\epsilon^*$ 表达出来？讲师明确说要「绕一小段路（detour）」去谈扩散模型的等价参数化，才能回答这个问题——这正是下一章的内容。适用条件也在这里收口：这个 $f$ 保证的是边缘分布一致，而非逐样本一致；$\rho(t)\ge0$ 可自由选，$\rho=0$ 即退回确定性 ODE，与第七章「ODE 是 SDE 的退化特例」首尾呼应。

## 十、等价参数化与 Tweedie 公式：去噪、分数与流本是一件事 [31:49 - 38:15]

这段 detour 要做的，是把 score $\nabla\log p_t(x)$ 也用噪声预测网络 $\epsilon^*$ 表示。起点是我们一直用的定义

$$\epsilon^*(x_t,t) = \mathbb{E}[\epsilon\mid x_t],$$

这里的期望是对 $x_0,\epsilon$ 的联合取的，且约束在 $x_t = x_0+\sigma_t\epsilon$ 上——也就是对所有「能以某种概率产生这个加噪值 $x_t$」的 $(x_0,\epsilon)$ 求条件期望。由于随机插值里这是严格等式，可以合法地把 $\epsilon = (x_t-x_0)/\sigma_t$ 代入并反解：

$$\epsilon^*(x_t,t) = \frac{1}{\sigma_t}\mathbb{E}[x_t - x_0\mid x_t] = \frac{x_t}{\sigma_t} - \frac{1}{\sigma_t}\mathbb{E}[x_0\mid x_t].$$

这给出第一块拼图：预测噪声（ε-prediction）与预测去噪后的原始样本 $\mathbb{E}[x_0\mid x_t]$（x0-prediction / denoiser）之间只差一个线性变换——有一个预测 $x_0$ 的模型，用这行式子就能换成 $\epsilon^*$，反过来做点代数也能把预测 $\epsilon$ 的模型换成预测 $x_0$ 的模型。

![Tweedie公式推导的初始条件：噪声预测与期望定义](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0016_00-33-03.jpg)

这页重述 $\epsilon^*(x_t,t)=\mathbb{E}[\epsilon|x_t]$ 并强调期望对 $x_0,\epsilon$ 取、约束为 $x_t=x_0+\sigma_t\epsilon$，是代入 $\epsilon=(x_t-x_0)/\sigma_t$ 的前提。

第二块拼图是 Tweedie 公式（Tweedie's formula）：任意随机变量被方差为 $\sigma_t^2$ 的标准高斯噪声污染后，去噪器与 score 之间存在关系

$$\mathbb{E}[x_0\mid x_t] = x_t + \sigma_t^2\,\nabla\log p(x_t),$$

代回上式便得到那条干净的结果

$$\epsilon^*(x_t,t) = -\sigma_t\,\nabla\log p(x_t).$$

讲师用一个高斯密度做了健全性检验（sanity check）：把高斯 $p(x_t)$ 取 $\nabla\log$ 再乘 $-\sigma_t$，确实还原出 $\epsilon=(x_t-x_0)/\sigma_t$；系数对得上让人放心，但更关键的是它对任意分布都成立，并不限于高斯。这一步正是第九章缺的那块：$\nabla\log p_t(x) = -\epsilon^*(x,t)/\sigma_t$，可以完全由噪声预测网络给出，而无需另外训练一个 score 模型。

![Tweedie公式最终形式：后验期望与对数概率梯度的关系](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0017_00-35-51.jpg)

图中并列 $\epsilon^*=-\sigma_t\nabla\log p(x_t)$ 与 $\mathbb{E}[x_0|x_t]=x_t+\sigma_t^2\nabla\log p(x_t)$，即 Tweedie 公式把 score 与去噪器、噪声预测连起来。

由此得到本讲最重要的推论（corollary）：以下四种参数化在涉及 $x_t,\sigma_t,\dot{\sigma}_t$ 的仿射变换（affine transformation）下彼此等价：

$$\epsilon^*(x_t,t)=\mathbb{E}[\epsilon\mid x_t],\quad d^*(x_t,t)=\mathbb{E}[x_0\mid x_t],\quad s^*(x_t,t)=\nabla\log p(x_t),\quad v(x_t,t)=\dot{\sigma}_t\,\mathbb{E}[\epsilon\mid x_t].$$

分别对应噪声预测（noise-prediction）、去噪 / x0-prediction、分数匹配（score-matching / score-prediction）与流匹配（flow matching，即 $v$）。这里说「等价」而非「相等」，是因为四者之间相差的只是含 $x_t,\sigma_t,\dot{\sigma}_t$ 的仿射变换：$d^*$ 与 $\epsilon^*$ 差一个 $\sigma_t$ 缩放加 $x_t$ 平移，$s^*$ 与 $\epsilon^*$ 差一个 $-\sigma_t$ 因子，$v$ 又比 $\epsilon^*$ 多一个 $\dot{\sigma}_t$。这些都是训练时已知、不依赖未知数据的量，所以转换无损。实践里神经网络可以预测其中任意一个、也可以为任意一个配等价损失；一旦模型训练好，就能用上面的工具自由地在不同表示之间转换。讲师因此收束道：论文里那些去噪模型、分数预测模型、流匹配模型，名字不同，底层做的是同一件事——看到任何一个，都可以切换到任何一种直觉去理解。

![模型参数化推论：去噪、分数匹配、流匹配与噪声预测模型的等价性公式](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0018_00-37-16.jpg)

这页明确写出四种预测（ε、$d$、$s$、$v$）在仿射变换下等价，是本章推论、也是全讲「多种视角同一件事」的落点。

## 十一、收束：DDPM 离散化与四类视角的等价地图 [38:15 - 41:48]

绕完 detour，把 $\nabla\log p_t(x)=-\epsilon^*(x,t)/\sigma_t$ 代回第九章的漂移，再结合 $v=\dot{\sigma}\epsilon^*$，就得到完全用噪声预测网络表达的连续反向 SDE：

$$\mathrm{d}x = f(x,t)\,\overleftarrow{\mathrm{d}t} + \sqrt{2\rho(t)}\,\overleftarrow{\mathrm{d}B_t},\qquad f(x,t) = \left(\dot{\sigma}(t) - \frac{\rho(t)}{\sigma(t)}\right)\epsilon^*(x,t).$$

课件把它与离散的 DDPM（denoising diffusion probabilistic models）采样器并排。讲师坦言这一步「要 handwave 一下」：DDPM 用了对左侧 SDE 而言「相当奇怪」的离散化，但只要把 $\rho(t)$、$\sigma(t)$ 取在两个相邻时间步之间的合适值，就能让右侧算法成为左侧 SDE 的一个离散化；与 DDIM 情形相比没那么干净，但「数学能对上」，而且存在多种离散化方式，对应略有不同的扰动与采样算法。课件给出的 DDPM 采样器是：

```text
Algorithm 1  DDPM Sampling
1: for t = N, ..., 1 do
2:     z ~ N(0, I)
3:     x_{t-1} <- x_t - ((σ_t^2 - σ_{t-1}^2)/σ_t) ε_θ(x_t, t)
                    + σ_{t-1} sqrt(1 - σ_{t-1}^2/σ_t^2) z
4: end for
5: return x_0
```

与第六章的 DDIM 对照便见分野：DDIM 是无噪声的 $(\sigma_{t-1}-\sigma_t)\epsilon_\theta$ 一步，确定性、可复现；DDPM 多出一项与 $z\sim\mathcal{N}(0,I)$ 成正比的注入噪声，构造的是从 $x_1$ 回到 $x_0$ 的随机游走。两者分别是概率流 ODE 与反向 SDE 的离散化，而驱动它们的其实是同一个 $\epsilon^*$ 网络——这正是「多种参数化等价」在算法层的体现。讲师还顺带指出，ODE 侧也不必非用欧拉法，可以用 RK45 等更复杂的积分器，只要数学自洽便可自由选择，文献里有大量现成 benchmark。

![去噪扩散隐式模型：连续反向SDE与离散DDPM采样算法的对比](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0019_00-38-40.jpg)

这页把连续（反向）SDE 的漂移 $f=(\dot{\sigma}(t)-\rho(t)/\sigma(t))\epsilon^*(x,t)$ 与 DDPM 离散采样伪代码并列，对应本章「从连续 SDE 到离散 DDPM」的落地。

最后的高层地图把全讲压成两行：确定性采样 = 概率流 ODE（连续）+ DDIM（离散），随机采样 = SDE（连续）+ DDPM（离散）；Fokker-Planck 支配 SDE 下密度的演化，而传输方程是它在 ODE 下的特例；此外还有多种等价的扩散模型参数化。讲师说，这「基本就是理解扩散模型引擎盖下发生的事所需的全部数学」。

![回顾页：确定性采样与随机采样的连续/离散模型分类及Fokker-Planck方程说明](/coursenotes/mit-6s183-diffusion-iap-2026/l02-perspectives-on-diffusion/kf_0020_00-41-29.jpg)

回顾页把 ODE/SDE 与 DDIM/DDPM 归到确定性 / 随机、连续 / 离散两轴，并点明 transport equation 是 Fokker-Planck 在 ODE 下的特例，是全讲的结构图。

作为边界说明，本讲课堂上并未展开变分视角：课程推荐阅读（Sander Dieleman《Perspectives on diffusion》、Lilian Weng《What are Diffusion Models?》、Yang Song 关于 score-based 模型与 Langevin 动力学的博客，以及讲次页列出的「In-Depth Mathematics of Diffusion: Stochastic Interpolants」等）另外提供了把扩散模型看作深度隐变量模型、用证据下界（evidence lower bound, ELBO）训练，或用分数匹配（score matching）/ Fisher 散度训练、用朗之万动力学（Langevin dynamics）采样的视角。这些与课堂内容互补，但本讲的推导主线始终是「边缘分布 → 传输方程 / Fokker-Planck → 等价参数化」这一条，不应把延伸阅读里的结论误当作本讲推导出的公式。

## 要点回顾

- 扩散过程只规定每个时刻的边缘分布 $x_t \stackrel{\mathrm{dist}}{=} x_0+\sigma_t\epsilon$，联合分布 $p(x_s,x_t)$ 由采样方法决定，这是全讲所有等价性的源头。
- 连续过程（$t\in[0,1]$、$\sigma:[0,1]\to\mathbb{R}_{\geq0}$、$\sigma(0)=0$）是离散过程的推广；本讲用连续做数学、采样时再离散化，下标 $\sigma_t,x_t$ 仍记连续时间。
- 随机插值 $x_t=x_0+\sigma_t\epsilon$ 把分布等式变严格等式：不能用于生成（需要 $x_0$），却是训练时采样 $x_t$ 的方式，也是 Tweedie 推导的前提。
- 确定性采样：传输方程 $\partial_t p_t+\nabla\cdot(v p_t)=0$ 的解为 $v=\dot{\sigma}(t)\mathbb{E}[\epsilon|x_t]$，前提是 $\sigma_1\gg0$；从纯噪声解 $\dot{x}_t=v$ 即得第一个采样算法。
- DDIM 就是这条 ODE 流在无噪声情形下的欧拉离散化：$x_{t-1}=x_t+(\sigma_{t-1}-\sigma_t)\epsilon_\theta$，步数越多越保真、结果可复现。
- 随机采样走反向 SDE：$\mathrm{d}x=f\mathrm{d}t+\rho\mathrm{d}B_t$，$\sqrt{\Delta t}$ 让方差线性增长并使 SDE 不可逆、有方向性；反向步进仍在加噪声，与前向不对称。
- Fokker-Planck 支配 SDE 下密度演化，比传输方程多出 $\rho(t)\nabla\log p_t(x)$（Stein score）项；$\rho=0$ 退化回 ODE 传输方程，前向版本需把加号改减号。
- 让 SDE 与 ODE 遍历同一组边缘的漂移是 $f=v-\rho\nabla\log p_t$；Tweedie 公式 $\epsilon^*=-\sigma_t\nabla\log p(x_t)$ 把 score 换成噪声预测网络。
- 四种参数化 $\epsilon^*,d^*,s^*,v$ 在涉及 $x_t,\sigma_t,\dot{\sigma}_t$ 的仿射变换下等价：去噪、分数匹配、流匹配、噪声预测是同一个模型。
- 代入得反向 SDE 漂移 $f=(\dot{\sigma}-\rho/\sigma)\epsilon^*$；其离散化给出带注入噪声的 DDPM，与确定性 DDIM 并列，ODE 侧亦可换用 RK45 等积分器。
- 适用与代价：确定性快但受欧拉离散误差约束；随机需更多步、更慢，却有「被噪声撞回正确轨迹」的鲁棒性；两路只保证边缘一致，不保证逐样本一致。

## 视频来源

https://www.youtube.com/watch?v=-ML7zwmUjvo
