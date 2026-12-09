---
title: "第 5 讲 · Diffusion Model 原理剖析（3/4）结构化笔记"
description: "李宏毅《生成式 AI：Diffusion Model》 中文图文笔记"
---

# Diffusion Model 原理剖析（3/4）结构化笔记

> **李宏毅《生成式 AI：Diffusion Model》 · L05** ｜ 25 分钟 ｜ [原视频](https://www.youtube.com/watch?v=m6QchXTx6wA)

## 核心结论

本讲承接 DDPM 的推导，先证明前向加噪过程可以“合并”：从 $x_0$ 到 $x_t$ 不必迭代采样 $t$ 次，只需一次采样即可得到完全相同的高斯分布。随后把训练目标（对数似然的下界）拆成三项，指出其中与网络参数无关的项可以直接丢弃，真正要处理的是后验 $q(x_{t-1}\mid x_t,x_0)$ 与模型分布之间的 KL 散度。由于两者的方差都固定，最小化 KL 就退化为“让均值对齐”，最终化简出的训练目标就是让网络用 $x_t$ 预测所加的噪声 $\varepsilon$——这与采样时去噪模型要做的事完全一致。最后简单讨论了 $\beta_t$ 作为超参数的设定方式。

---

## 一、前向过程的单步定义 [00:00 - 01:35]

DDPM 中相邻两步的关系为：

$$q(x_t\mid x_{t-1}) = \mathcal{N}\left(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)$$

写成采样形式就是：

$$x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon,\qquad \varepsilon \sim \mathcal{N}(0,I)$$

其中 $\beta_1,\beta_2,\dots,\beta_T$ 是**事先设定好的一串数**，代表每一步要加多大的噪声，性质类似超参数（可类比学习率、网络层数），其取值会影响最终结果。

![扩散模型前向过程单步加噪公式及噪声参数说明](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0001_00-00-25.jpg)

给定 $x_{t-1}$ 时，$q(x_t\mid x_{t-1})$ 仍是一个高斯分布：

- 均值：$\sqrt{1-\beta_t}\,x_{t-1}$
- 方差：$\beta_t$（每个维度相同）

---

## 二、从 $x_0$ 直接采样 $x_t$：多步合并为一步 [01:35 - 07:20]

### 1. 两步展开

先看 $x_0 \to x_1 \to x_2$。两次加噪分别是：

$$x_1 = \sqrt{1-\beta_1}x_0 + \sqrt{\beta_1}\varepsilon_1$$

$$x_2 = \sqrt{1-\beta_2}x_1 + \sqrt{\beta_2}\varepsilon_2$$

两次采样得到的噪声 $\varepsilon_1,\varepsilon_2$ 来自同一分布但**相互独立**。

![扩散模型从原始图像到纯噪声的多步迭代过程示意图](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0002_00-01-40.jpg)

把 $x_1$ 的表达式代入 $x_2$：

$$x_2 = \sqrt{(1-\beta_1)(1-\beta_2)}\,x_0 + \sqrt{1-\beta_2}\sqrt{\beta_1}\,\varepsilon_1 + \sqrt{\beta_2}\,\varepsilon_2$$

![利用独立性假设展开 x2 的表达式，推导中间变量替换过程](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0004_00-03-20.jpg)

### 2. 两个独立高斯噪声可以合并成一个

两个独立的标准高斯分别乘上系数再相加，结果仍是高斯，方差等于系数平方和：

$$\sqrt{1-\beta_2}\sqrt{\beta_1}\,\varepsilon_1 + \sqrt{\beta_2}\,\varepsilon_2 \;\sim\; \mathcal{N}\!\left(0,\ \big[(1-\beta_2)\beta_1+\beta_2\big]I\right)$$

而 $(1-\beta_2)\beta_1+\beta_2 = 1-(1-\beta_1)(1-\beta_2)$，因此它等价于**只采样一次** $\varepsilon$，前面乘上 $\sqrt{1-(1-\beta_1)(1-\beta_2)}$：

$$x_2 = \sqrt{(1-\beta_1)(1-\beta_2)}\,x_0 + \sqrt{1-(1-\beta_1)(1-\beta_2)}\,\varepsilon$$

![扩散模型中从 x0 到 x2 的噪声累积公式推导](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0006_00-04-10.jpg)

也就是说，原本 $x_0\to x_2$ 要采两次噪声，得到的分布与“只采一次、换个系数”完全相同。

### 3. 推广到任意 $t$

把 $x_0\to x_1\to\cdots\to x_t$ 全部合并：

$$x_t = \sqrt{\prod_{i=1}^{t}(1-\beta_i)}\;x_0 + \sqrt{1-\prod_{i=1}^{t}(1-\beta_i)}\;\varepsilon$$

为简化记号，令 $\alpha_t = 1-\beta_t$，$\bar{\alpha}_t = \prod_{i=1}^{t}\alpha_i$，则：

$$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon,\qquad \varepsilon\sim\mathcal{N}(0,I)$$

![任意时刻 t 的噪声图像 x_t 与原始图像 x_0 的直接关系公式](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0007_00-05-00.jpg)

### 4. 这个结论的意义

- 本来以为要产生 $x_t$ 必须一步步采样 $t$ 次；实际上**一步到位**，只采一次就能得到分布完全相同的 $x_t$。
- 有学员问：合并后的这一次采样，与原来那两次采样结果是否有关系？讲者的回答是：分布上与逐步采样完全一致，只是重参数化；中间那些采样“根本不存在”，我们只需要最终分布。
- 实际收益是节省采样时间——不需要真的跑完整个前向链条。

---

## 三、训练目标：下界的三项分解 [07:20 - 11:40]

真正要最大化的对象是对数似然的下界：

$$\max\ \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{P(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]$$

![扩散模型训练目标：最大化数据与噪声分布比值的对数期望公式](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0008_00-08-20.jpg)

经过一番推导（讲者说明推导过于繁琐，不课上展开，指向一篇 overview paper），它被整理成三项：

$$\mathbb{E}_{q(x_1\mid x_0)}\big[\log P(x_0\mid x_1)\big] - D_{KL}\big(q(x_T\mid x_0)\,\|\,P(x_T)\big) - \sum_{t=2}^{T}\mathbb{E}_{q(x_t\mid x_0)}\Big[D_{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,P(x_{t-1}\mid x_t)\big)\Big]$$

![DDPM中logP(x)的下界表达式：包含重构项、KL散度及求和项](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0009_00-09-10.jpg)

三项的含义与处理方式：

1. **第一项**：以 $q(x_1\mid x_0)$ 取期望，衡量 $\log P(x_0\mid x_1)$。
2. **第二项** $D_{KL}(q(x_T\mid x_0)\|P(x_T))$：**与网络参数无关，可以直接拿掉**。理由：
 - $P(x_T)$ 是从标准高斯采样出来的纯噪声，网络影响不到它；
 - $q(x_T\mid x_0)$ 由人工设定好的 diffusion process 决定，与训练无关。
3. **第三项**：求和中的每一项都与网络有关，是网络可以“操控”的部分，因此必须认真处理；其中 $q(x_t\mid x_0)$ 已经在前面算出来了。

![扩散模型 ELBO 损失函数展开式，红框高亮 KL 散度求和项](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0010_00-12-05.jpg)

讲者补充：第一项与第三项的处理思路非常相似，视频只示范第三项（KL 项）怎么最小化。

---

## 四、后验分布 $q(x_{t-1}\mid x_t,x_0)$ 的贝叶斯化简 [11:40 - 16:40]

### 1. 这一项到底在问什么

我们会算 $q(x_t\mid x_{t-1})$、$q(x_t\mid x_0)$，但**不会算** $q(x_{t-1}\mid x_t,x_0)$。

它的含义是：给定一张 $x_0$，做了 $t$ 步 diffusion 得到 $x_t$，但中间过程没有被观察到；现在问中间那一步 $x_{t-1}$ 的分布是什么。它不是“给定 $x_0$ 求 $x_t$ 的分布”那种简单问题。

![从清晰图像 x_0 到噪声图像 x_t 的前向过程示意图](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0011_00-12-55.jpg)

### 2. 用贝叶斯公式拆开

$$q(x_{t-1}\mid x_t,x_0) = \frac{q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}$$

![后验分布q(x_{t-1}|x_t, x_0)的完整贝叶斯公式推导步骤](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0013_00-14-59.jpg)

分子分母中的三个因子都是已知的高斯分布（前向过程给出），把高斯密度函数代进去相乘除，**结果仍然是高斯分布**——只是推导过程比较繁琐。

### 3. 结果：均值是 $x_0$ 与 $x_t$ 的插值

$$\mu = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t\,x_0 + \sqrt{\alpha_t(1-\bar{\alpha}_{t-1})}\,x_t}{1-\bar{\alpha}_t}$$

$$\Sigma = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t\, I$$

![扩散模型ELBO损失函数分解及高斯分布均值方差公式推导](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0014_00-16-14.jpg)

讲者指出：均值就是把 $x_0$ 与 $x_t$ 按系数做某种插值（interpolation），听起来相当合理；方差则是一个由 $\beta$ 决定的固定量。

---

## 五、最小化 KL：本质是让两个均值对齐 [16:40 - 19:35]

两个高斯分布之间的 KL 散度有解析公式：

$$D_{KL}\big(\mathcal{N}(\mu_x,\Sigma_x)\,\|\,\mathcal{N}(\mu_y,\Sigma_y)\big) = \frac{1}{2}\left[\log\frac{|\Sigma_y|}{|\Sigma_x|} - d + \mathrm{tr}(\Sigma_y^{-1}\Sigma_x) + (\mu_y-\mu_x)^\top \Sigma_y^{-1}(\mu_y-\mu_x)\right]$$

![高斯分布间KL散度的解析公式回顾](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0015_00-17-04.jpg)

但实际并不需要真的把 KL 算出来，因为目标只是**最小化**它：

- $q(x_{t-1}\mid x_t,x_0)$ 的均值与方差**完全固定**——它由人工设定的 diffusion process 决定；
- $P(x_{t-1}\mid x_t)$ 由去噪模型给出，其方差也被固定（讲者不讨论去噪模型的方差，并提到也有文献试图讨论，但收益有限），**只有均值可以动**。

于是问题变成：一个高斯完全固定，另一个只能平移、大小不能变，要让两者越接近越好——唯一办法就是把两个均值挪到重合。即让

$$P(x_{t-1}\mid x_t)\ \text{的均值} \quad\approx\quad q(x_{t-1}\mid x_t,x_0)\ \text{的均值}$$

![扩散模型ELBO目标函数分解及高斯分布间KL散度解析公式推导](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0016_00-18-19.jpg)

![通过神经网络G(x_t)拟合后验分布以最小化KL散度的机制示意图](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0017_00-19-34.jpg)

---

## 六、实际操作：网络要预测的是噪声 $\varepsilon$ [19:35 - 23:20]

### 1. 训练时的一步

1. 期望是对 $q(x_t\mid x_0)$ 取的，所以先从数据集里取一张 $x_0$；
2. 在给定 $x_0$ 下采样 $x_t$：

$$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon$$

![扩散模型ELBO损失函数分解及前向加噪过程公式推导](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0018_00-20-24.jpg)

3. 去噪模型吃 $x_t$ 和 $t$，其输出要尽量接近后验均值 $\dfrac{\sqrt{\bar{\alpha}_{t-1}}\beta_t x_0 + \sqrt{\alpha_t(1-\bar{\alpha}_{t-1})}x_t}{1-\bar{\alpha}_t}$。

注意：后验均值里只有 $x_0$ 和 $x_t$，**并不需要把 $x_{t-1}$ 喂进来**；我们的做法是用 $x_t$ 去预测这个量。

### 2. 用 $x_t$ 反解 $x_0$ 再化简

由前向公式可反解出：

$$x_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\varepsilon}{\sqrt{\bar{\alpha}_t}}$$

![利用前向过程公式反解x0的代数推导步骤](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0019_00-21-39.jpg)

把它代回后验均值，再经过一番化简（讲者省略了繁琐步骤），会发现式子里**只有 $\varepsilon$ 是未知的**：

- $\alpha_t$、$\bar{\alpha}_t$、$\beta_t$ 都是训练开始前就设好的常数；
- $x_t$ 是输入，早就知道；
- 唯一需要网络跑出来的，就是当初加进 $x_t$ 的那个噪声 $\varepsilon$。

因此去噪模型唯一要预测的目标，就是噪声 $\varepsilon$。

### 3. 与采样公式一致

这个训练目标与 sampling 时去噪模型要输出的东西**一模一样**：

![DDPM去噪过程推导：从含噪声样本x_t反推原始图像x_0的数学公式及流程示意](/coursenotes/lee-diffusion-model/l05-diffusion-math-3/kf_0020_00-22-04.jpg)

---

## 七、关于 $\beta_t$ 的设定 [23:20 - 24:59]

- 在 diffusion model 里，$\alpha_t$（即 $1-\beta_t$）被当作事先设好的超参数。
- DDPM 论文曾尝试让 $\alpha$ 可学习，结果并没有更好，所以之后都不再学它。
- 真正需要决定的是 $\beta_t$；讲者建议让它**由小到大**递增，但具体以什么方式增长并没有定论。
- 后续有论文尝试不同的 $\beta$ schedule，并找到表现更好的 schedule。这本质上属于超参数的调节。

---

## 要点回顾

- **单步加噪**：$q(x_t\mid x_{t-1})=\mathcal{N}(\sqrt{1-\beta_t}x_{t-1},\beta_t I)$，$\beta_1,\dots,\beta_T$ 是预先设定的超参数。
- **多步可合并**：利用独立高斯噪声相加的性质，$x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\varepsilon$，其中 $\bar{\alpha}_t=\prod_{i=1}^t(1-\beta_i)$；从 $x_0$ 到 $x_t$ 一次采样即可，分布与逐步采样完全相同，可节省采样时间。
- **下界三项**：重建项、$D_{KL}(q(x_T\mid x_0)\|P(x_T))$（与网络无关，可丢弃）、以及关于 $t$ 求和的 KL 项（与网络有关，是重点）。
- **后验化简**：$q(x_{t-1}\mid x_t,x_0)=\dfrac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}$，结果仍是高斯，均值是 $x_0$ 与 $x_t$ 的插值，方差固定。
- **最小化 KL**：两个高斯的方差都固定，只有模型均值可动，因此最小化 KL 等价于让模型均值逼近后验均值。
- **训练目标**：网络输入 $x_t$ 与 $t$，输出拟合后验均值；把 $x_0$ 反解代入化简后，等价于预测所加噪声 $\varepsilon$，与采样时的公式一致。
- **$\beta_t$ 设定**：作为超参数手工设定，DDPM 实验表明学习它没有收益；建议由小到大，后续研究提出了不同的 schedule。

---

## 视频来源

https://www.youtube.com/watch?v=m6QchXTx6wA
