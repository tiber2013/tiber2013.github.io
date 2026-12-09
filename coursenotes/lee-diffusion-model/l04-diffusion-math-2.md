---
title: "第 4 讲 · Diffusion Model 原理剖析（2/4）学习笔记"
description: "李宏毅《生成式 AI：Diffusion Model》 中文图文笔记"
---

# Diffusion Model 原理剖析（2/4）学习笔记

> **李宏毅《生成式 AI：Diffusion Model》 · L04** ｜ 27 分钟 ｜ [原视频](https://www.youtube.com/watch?v=73qwu77ZsTM)

## 核心结论

所有影像生成模型（VAE、GAN、Flow、Diffusion）本质上追求同一件事：让网络把简单分布（如标准高斯）映射出的分布 $P_\theta$ 尽可能接近真实图像分布 $P_{data}$。衡量「接近」的标准做法是 Maximum Likelihood Estimation，而它可被证明等价于最小化 $KL(P_{data}\,\|\,P_\theta)$。VAE 由于无法直接最大化 $\log P_\theta(x)$，转而最大化其下界（ELBO）；DDPM 的生成过程虽然复杂得多，但推出的下界与 VAE 在形式上完全一样，只是把潜变量 $z$ 换成了整条加噪序列 $x_1,\dots,x_T$。因此 VAE 里推导过的东西，在 Diffusion 里不必重新推一遍。

---

## 一、所有生成模型的共同目标 [00:00 - 03:08]

### 1. 从简单分布到复杂分布

在生成模型的「底部」，我们有一个简单的、容易采样的分布（通常是各维度均值为 0、方差为 1 的高斯分布）。从这个分布采样出一个向量 $z$，把它丢进网络 $G$，得到输出 $x$，也就是一张图片：

![影像生成模型本质上的共同目标：从噪声输入到网络再到数据分布的初始示意图](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0001_00-00-00.jpg)
![生成模型映射关系图解：展示潜变量z通过网络G映射为样本x的过程](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0002_00-00-54.jpg)

每次采样一个 $z$ 就得到一张图，采样很多次就得到一堆图，这堆图组合成一个非常复杂的分布。**训练目标就是：找到一个网络 $G$，使得它输出的分布与真实图片所形成的分布越接近越好。**

### 2. 加上文字条件并不改变本质

实际应用中更常见的是「输入一段文字，生成图片」。这段文字称为 **condition**。加了 condition 之后，生成的是「根据该 condition 产生出来的图片」，但它仍然是一个分布——因为「一只正在奔跑的狗」这句话对应千变万化的图像，一张图胜过千言万语，单一句子无法描述一张图。所以模型的目标依然是产生一个分布，并让它与真实分布越接近越好。

![影像生成模型本质上的共同目标：条件生成流程示意图](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0003_00-02-16.jpg)

结论：有文字 condition 时，理论上没有本质差异，只是算法式子里多一项。为了让后面的数学式更简洁，以下推导**先假设没有 condition**；实际应用加上它并不影响算法。

---

## 二、如何衡量「越接近越好」：Maximum Likelihood Estimation [03:12 - 12:15]

### 1. MLE 的操作流程

多数影像生成模型采用 **Maximum Likelihood Estimation（最大似然估计）**。设网络参数为 $\theta$，网络产生的分布记为 $P_\theta$，真实分布记为 $P_{data}$。

1. 从 $P_{data}$ 中采样出一堆图 $x^1,\dots,x^m$——这一步对应「收集训练资料」：从全世界所有可能的图中取样。
2. 假设我们能够计算 $P_\theta(x^i)$，即该分布产生某张图的概率。
3. 找一组 $\theta$，使这些采样到的图被产生的概率连乘最大。

![最大似然估计（MLE）在生成模型中的抽象示意图](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0004_00-03-37.jpg)
![MLE流程补充：在示意图下方增加了从数据分布 P_data(x) 中采样样本集的步骤说明](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0005_00-04-31.jpg)

$$\theta^*=\arg\max_\theta \prod_{i=1}^{m} P_\theta(x^i)$$

![最大似然估计的目标函数公式：通过最大化样本联合概率来求解最优参数 theta*](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0006_00-05-53.jpg)

注：$P_\theta$ 实际上是一个极其复杂、难以想象的分布，「随便给一张图算出它的概率」现实中可能做不到，但推导时先假设可以。

### 2. 从连乘到 KL 散度

对连乘取 log（不改变最优解），连乘变连加：

$$\arg\max_\theta \sum_{i=1}^{m}\log P_\theta(x^i)$$

![MLE推导的第二步，将对数连乘转化为期望形式](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0007_00-08-08.jpg)

这近似于从 $P_{data}$ 中采样 $x$、计算 $\log P_\theta(x)$ 的期望值，写成积分形式：

$$=\arg\max_\theta \int_x P_{data}(x)\log P_\theta(x)\,dx$$

![MLE推导的积分形式，展示期望展开为对数据分布的积分](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0008_00-09-02.jpg)

接下来做一步「凑式子」的操作：减去一个与 $\theta$ 完全无关的项 $\int_x P_{data}(x)\log P_{data}(x)\,dx$。它只跟数据本身有关、跟 $\theta$ 无关，所以加上它不影响结果，但可以把两项合并：

$$=\arg\max_\theta \int_x P_{data}(x)\log\frac{P_\theta(x)}{P_{data}(x)}\,dx=\arg\min_\theta KL(P_{data}\,\|\,P_\theta)$$

![MLE推导的最终结论：最大化对数似然等价于最小化KL散度](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0009_00-10-24.jpg)
![最大似然估计推导为最小化KL散度的数学过程](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0010_00-11-18.jpg)

这个式子正是 $P_{data}$ 与 $P_\theta$ 的 **KL divergence**——一种衡量两个分布差异程度的量。KL 越大代表两个分布差得越多，KL 为零代表两个分布完全相同。因此：

> **Maximum Likelihood Estimation 等价于最小化 $KL(P_{data}\,\|\,P_\theta)$。**

各模型的差异只在于用哪种 divergence：VAE、Flow-based model 等在最大化 likelihood；GAN 是最小化某种 divergence，原始 GAN 最小化的是 JS divergence，WGAN 是最小化另一种（也可以改写成最小化 KL，但实作上不会更好）。

---

## 三、回到 VAE：$P_\theta(x)$ 的定义与下界（ELBO）[12:20 - 19:30]

先复习 VAE，是为了说明它与 Diffusion 高度类似，很多推导可以直接搬过去。

### 1. $P_\theta(x)$ 的积分定义

按定义，$x$ 被产生的概率应写成「对每个 $z$，$z$ 被产生的概率 × $z$ 产生 $x$ 的概率」再对全部 $z$ 积分：

$$P_\theta(x)=\int_z P(z)P_\theta(x\mid z)\,dz$$

![VAE中通过神经网络计算Pθ(x)的示意图](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0011_00-12-39.jpg)

$P(z)$ 没问题（简单分布，可采样）。但 $P_\theta(x\mid z)$ 若按「$G(z)$ 恰好等于 $x$ 则为 1，否则为 0」来定义：

![VAE中Pθ(x)的积分定义及条件概率的分段函数形式](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0012_00-14-28.jpg)

就会出问题——采样出的 $G(z)$ 几乎不可能和某张图一模一样，于是每张图算出的概率几乎都是 0，计算上难以处理。

### 2. 高斯假设

VAE 的做法是把 $G(z)$ 视为一个**高斯分布的均值**，于是

$$P_\theta(x\mid z)\propto \exp\!\big(-\|G(z)-x\|^2\big)$$

$x$ 与 $G(z)$ 越接近，概率密度越大；距离越远，概率密度越小。这个假设很直观，但确实过于简单，后面问答会再讨论。

### 3. 下界（ELBO）的推导

我们要最大化 $\log P_\theta(x)$，实际做的是最大化它的一个下界。记 $q(z\mid x)$ 为任意分布（VAE 中就是 encoder），因为 $\int_z q(z\mid x)dz=1$，所以

$$\log P_\theta(x)=\int_z q(z\mid x)\log P_\theta(x)\,dz$$

![VAE对数似然下界推导的起始公式，展示logP(x)的积分形式](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0013_00-16-16.jpg)
![VAE下界公式的补充说明，强调q(z|x)可以是任意分布](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0014_00-17-11.jpg)

把 $P(x)$ 写成 $\dfrac{P(z,x)}{P(z\mid x)}$，再在分子分母同乘 $q(z\mid x)$，利用 log 把乘除拆成加减，得到两项：

$$\log P_\theta(x)=\underbrace{\int_z q(z\mid x)\log\frac{P(z,x)}{q(z\mid x)}dz}_{\text{lower bound}}+\underbrace{\int_z q(z\mid x)\log\frac{q(z\mid x)}{P(z\mid x)}dz}_{KL(q(z\mid x)\,\|\,P(z\mid x))}$$

![VAE下界推导的第二步，将积分项分解并识别出KL散度部分](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0015_00-18-05.jpg)

第二项是 KL divergence，恒有 $KL\ge 0$，当且仅当两个分布完全相同时为 0。于是

$$\log P_\theta(x)\ \ge\ \int_z q(z\mid x)\log\frac{P(z,x)}{q(z\mid x)}\,dz = E_{z\sim q(z\mid x)}\left[\log\frac{P(z,x)}{q(z\mid x)}\right]$$

![VAE下界推导的最终结果，利用KL散度非负性得出logP(x)的下界不等式](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0016_00-18-32.jpg)
![VAE中logP(x)下界的推导过程，包含KL散度项的分解与不等式变换](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0017_00-18-59.jpg)

这就是 VAE 的 **lower bound（下界）**。VAE 的作法就是找一个好的 $q(z\mid x)$（即 encoder），去最大化这个下界，从而间接把 $\log P_\theta(x)$ 推高。

---

## 四、DDPM 的生成过程与同一个下界 [19:45 - 22:10]

### 1. 生成过程：逐步去噪

Diffusion model 生成图片的流程是：先产生 $x_T$，再经 denoise 得到 $x_{T-1}$，再 denoise……一路产生到 $x_0$。

![DDPM去噪生成过程示意图，展示从纯噪声x_T逐步去噪还原为图像x_0的流程](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0018_00-19-53.jpg)

可以把每一步 denoise 想成输出高斯分布的均值：把 $x_t$ 丢进 denoise model，输出的结果视为一个高斯分布的均值；若 $x_{t-1}$ 与这个输出越接近，则该步概率越大，差得越远概率越小：

$$P_\theta(x_{t-1}\mid x_t)\propto \exp\!\big(-\|G(x_t)-x_{t-1}\|^2\big)$$

![DDPM去噪采样过程示意图及概率分布计算公式](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0019_00-20-48.jpg)

### 2. $P_\theta(x_0)$ 的积分表达

一张图 $x_0$ 被产生出来的概率，要对所有可能的中间步骤 $x_1$ 到 $x_T$ 积分：

$$P_\theta(x_0)=\int_{x_1}\cdots\int_{x_T} P(x_T)\prod_{t=1}^{T}P_\theta(x_{t-1}\mid x_t)\,dx_1\cdots dx_T$$

即：$x_T$ 产生的概率 × $x_T$ 产生 $x_{T-1}$ 的概率 × … × $x_1$ 产生 $x_0$ 的概率，再对所有 $x_1,\dots,x_T$ 积分。看起来非常复杂。

### 3. 与 VAE 相同的下界

DDPM 要最大化的同样是 $\log P_\theta(x_0)$ 的下界。推导过程与 VAE 完全一样，唯一差别是符号替换：$x \to x_0$，$z \to x_1,\dots,x_T$。因此这里不再重复推导。关键对应关系是：

- VAE 中的 $q(z\mid x)$（encoder）→ DDPM 中的 $q(x_1{:}x_T\mid x_0)$，也就是 **forward（加噪 / diffusion）过程**；
- 该分布是可计算的，展开为 $q(x_1\mid x_0)\,q(x_2\mid x_1)\cdots q(x_T\mid x_{T-1})$。

---

## 五、课堂问答：高斯假设与 $\theta$ 下标的省略 [22:10 - 25:00]

**Q：把 denoise 输出假设成高斯分布合理吗？**

讲师回答：这只是一个假设，并不完全合理。也可以考虑更复杂的分布；而且这里只考虑了均值，还没考虑方差（目前假设每个维度的 variance 固定）。把 variance 也纳入考虑是可以的，但过去的文献经验是——做成更复杂的形式，结果并不会更好。所以现在多数 VAE、DDPM 模型仍采用「输出是一个高斯分布」这个简单假设。至于「为什么是高斯」，讲师指出：当初若假设成别的，你也会问同样的问题；用高斯是有一些理由的（此处讲解从略）。

**Q：式子里的 $\theta$ 下标为什么有时省略？**

讲师说明：看到下标 $\theta$，代表该分布是由网络参数定义的。像 $P_\theta(x_{t-1}\mid x_t)$ 这类分布，是由 denoise 过程（即网络）决定的，所以带 $\theta$；但 $P(x_T)$ 是一开始就采样出来的，与 denoise 过程、与 $\theta$ 无关，所以不带下标。后续投影片里大 $P$ 多数不加下标，读者要自己判断这个机率在计算时用不用得上网络参数。

---

## 六、VAE 与 DDPM 的 ELBO 对照 [25:00 - 27:07]

DDPM 有一个与 VAE 形式上一模一样的 lower bound，推导完全一致，只是符号替换：原来的 $x$ 换成 $x_0$（文献习惯上单张 image 记为 $x_0$，通常简写为 $x$），原来的 $z$ 换成 $x_1$ 到 $x_T$。

![VAE与DDPM在最大化logP(x)下界时的ELBO公式对比，标注了Encoder与Forward Process](/coursenotes/lee-diffusion-model/l04-diffusion-math-2/kf_0020_00-26-13.jpg)

| | VAE | DDPM |
|---|---|---|
| 最大化目标 | $\log P_\theta(x)$ | $\log P_\theta(x_0)$ |
| 下界 | $E_{q(z\mid x)}\left[\log\dfrac{P(x,z)}{q(z\mid x)}\right]$ | $E_{q(x_1:x_T\mid x_0)}\left[\log\dfrac{P(x_0{:}x_T)}{q(x_1{:}x_T\mid x_0)}\right]$ |
| $q$ 的角色 | Encoder | Forward process（加噪过程） |

至此，Diffusion model 的目标函数已经和 VAE 对齐，后续只需处理 $q(x_1{:}x_T\mid x_0)$ 里每一项（如 $q(x_t\mid x_{t-1})$）具体怎么算出来。

---

## 要点回顾

- 所有影像生成模型的共同目标：让网络 $G$ 从简单分布采样生成的分布 $P_\theta$ 尽量接近真实数据分布 $P_{data}$。
- 加入文字 condition 只是多一个条件，本质目标不变；为简化推导可先不考虑。
- 衡量接近程度的标准工具是 Maximum Likelihood Estimation：$\theta^*=\arg\max_\theta\prod_i P_\theta(x^i)$。
- 取 log 并化为期望、补上一个与 $\theta$ 无关的项后，MLE 等价于最小化 $KL(P_{data}\,\|\,P_\theta)$。VAE、Flow 最大化 likelihood；GAN 最小化另一种 divergence（原始 GAN 用 JS，WGAN 用另一种）。
- VAE 中 $P_\theta(x)=\int_z P(z)P_\theta(x\mid z)dz$，并把 $P_\theta(x\mid z)$ 设为以 $G(z)$ 为均值的高斯（与距离成负指数关系）。
- 引入任意分布 $q(z\mid x)$，把 $\log P_\theta(x)$ 拆成「KL 项（≥0）+ 下界」，得到 ELBO；「KL 非负」这一性质使下界成立。
- DDPM 的去噪过程是 $x_T\to x_{T-1}\to\cdots\to x_0$，每步条件概率同样假设为高斯，$P_\theta(x_0)$ 需对全部中间步骤积分。
- DDPM 的下界与 VAE 形式完全相同：$x\to x_0$，$z\to x_1{:}x_T$；$q$ 对应 forward 加噪过程，且可分解为 $q(x_1\mid x_0)\cdots q(x_T\mid x_{T-1})$。
- 高斯假设虽过于简单（且未考虑方差），但经验上换成更复杂的形式结果并不会更好。
- 符号约定：由网络/去噪过程定义的分布带 $\theta$ 下标；一开始采样得到的 $P(x_T)$ 与 $\theta$ 无关。

## 视频来源

https://www.youtube.com/watch?v=73qwu77ZsTM
