---
title: "第 3 讲 · 【生成式AI】Diffusion Model 原理剖析 (1/4) 笔记"
description: "李宏毅《生成式 AI：Diffusion Model》 中文图文笔记"
---

# 【生成式AI】Diffusion Model 原理剖析 (1/4) 笔记

> **李宏毅《生成式 AI：Diffusion Model》 · L03** ｜ 14 分钟 ｜ [原视频](https://www.youtube.com/watch?v=ifCDXFdeaaM)

**核心结论：** 本讲从 DDPM 原始论文的训练与采样算法出发，剖析 Diffusion Model 背后的实际计算流程。它与 VAE 的结构可以类比：加噪像固定的 Encoder，去噪像 Decoder。训练时并不是想象中“一步一步加噪、一步一步去噪”，而是从干净图像一步按 $\bar{\alpha}_t$ 混入噪声，再让噪声预测器直接预测这次混入的噪声。采样时则从纯噪声出发，反复用噪声预测器去噪；但每一步去噪后还要再加回一个随机噪声，这是算法中令人费解的“玄机”之一。本段先指出这些差异，具体数学推导未在本段展开。

## 一、Diffusion Model 的基本概念与 VAE 类比 [00:00 - 02:04]

Diffusion Model 的基本概念很直观：先有一个 **Forward Process**，把噪声逐步加到图像里，直到看不出原图是什么；再有一个 **Reverse Process**，从一张全是噪声的图像开始做去噪，每次让图像浮现一点，直到生成完整图像。

![扩散模型基本概念：前向加噪与反向去噪过程示意图](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0002_00-00-17.jpg)

它和 VAE 非常相似，可以这样类比：

- VAE 先用 Encoder 把图像变成 latent representation，再用 Decoder 还原成图像。
- Diffusion 中“加噪声”的过程相当于 Encoder，但这个 Encoder 不是神经网络学出来的，而是人设计的、固定好的加噪规则；加噪到最后得到的纯噪声图像，相当于 VAE 的 latent representation。
- “去噪”的过程相当于 VAE 的 Decoder，把纯噪声图像还原成原图。

![VAE与Diffusion Model架构对比图](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0003_00-00-51.jpg)

## 二、DDPM 训练算法逐行解读 [02:04 - 08:00]

DDPM 原始论文中的算法篇幅很短，训练和采样各一段伪代码。训练算法大致如下：

```text
repeat:
    x_0 ~ q(x_0)                  # 从数据分布采样一张干净图像
    t ~ Uniform({1, ..., T})      # 采样一个时间步整数
    ε ~ N(0, I)                   # 采样与图像同尺寸的噪声
    对 || ε - ε_θ(√(ᾱ_t) x_0 + √(1-ᾱ_t) ε, t) ||² 做梯度下降
until converged
```

![去噪扩散概率模型的训练与采样算法伪代码对比](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0004_00-02-05.jpg)

逐行理解：

1. **$x_0$ 是干净图像**：在 Diffusion 文献中，$x_0$ 表示真正要生成的、干净的图，来自收集到的理想数据分布。
2. **$t$ 是时间步**：从 $1$ 到 $T$ 中采样一个整数，$T$ 通常设得较大，例如 1000。
3. **$\epsilon$ 是噪声**：从标准正态分布 $N(0,I)$ 中采样，每个维度的方差固定为 1，尺寸与图像相同，因此整张图看起来全是杂讯。
4. **构造加噪图像**：把 $x_0$ 与 $\epsilon$ 按比例混合：

$$
x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon
$$

![标注噪声图像生成公式及alpha参数单调递减特性的幻灯片](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0007_00-04-53.jpg)

其中 $\bar{\alpha}_1,\dots,\bar{\alpha}_T$ 是事先设定好的一组系数，通常由大到小。于是 $t$ 越大，$\bar{\alpha}_t$ 越小，原图 $x_0$ 占的比例越少，噪声 $\epsilon$ 占的比例越多，表示噪声加得越重。

5. **训练噪声预测器**：$\epsilon_\theta$ 是 Noise Predictor，输入是加噪图像和采样到的时间步 $t$，输出是对噪声的预测。训练目标是让它的输出逼近当初混入的噪声 $\epsilon$，即最小化

$$
\left\|\epsilon-\epsilon_\theta\left(\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon,\ t\right)\right\|^2
$$

![扩散模型训练流程示意图，展示加噪公式与噪声预测器结构](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0009_00-07-40.jpg)

也就是说，Noise Predictor 的 ground truth 就是当初采样出来、与图像混合的那个噪声。

## 三、实际训练方式与直觉的差异 [08:03 - 09:57]

如果只按概念想象，Diffusion 的运作方式应该是：每次都从一张干净图像出发，加一点噪声变得有点噪，再加多一点噪声变得更噪；训练时把有噪声的图像作为输入，让模型预测混入的噪声，并把结果还原成“没有那么多噪声”的上一阶段图像。

![对比逐步迭代加噪（想象中）与一步直接加噪（实际上）的示意图](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0010_00-08-21.jpg)

但 DDPM 算法实际做的事情不同：它没有一步一步加噪声，也没有“加多次噪声”这件事，而是从干净图像**一次**按 $\bar{\alpha}_t$ 混入一个噪声，直接得到加噪图像 $x_t$；训练时把 $x_t$ 和 $t$ 作为输入，直接预测这次混入的噪声。

![标注了输入与真值标签的加噪过程对比图，强调训练目标](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0011_00-09-03.jpg)

所以，实际算法与直觉中的“逐步加噪、逐步去噪”有明显差异。视频在这里特别指出，DDPM 的算法里“暗藏玄机”，并说明接下来要解释为什么是这样；本段先让观众记住实际算法长什么样。

## 四、采样/生成算法解读 [10:16 - 13:53]

采样阶段从一张纯噪声图像开始，记为 $x_T$，然后执行 Reverse Process，循环 $T$ 次，从 $t=T$ 一直跑到 $t=1$。采样伪代码大致为：

```text
x_T ~ N(0, I)
for t = T, ..., 1:
    z ~ N(0, I) if t > 1 else z = 0
    x_{t-1} = 1/√α_t (x_t - (1-α_t)/√(1-ᾱ_t) ε_θ(x_t, t)) + σ_t z
return x_0
```

![扩散模型推理采样算法伪代码及噪声预测器输入结构图](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0014_00-12-32.jpg)

具体流程是：

- 先采样纯噪声图 $x_T$。
- 每一步中，用 Noise Predictor $\epsilon_\theta$ 吃当前图像 $x_t$ 和时间步 $t$，预测出噪声。
- 把预测出的噪声从 $x_t$ 中减掉，并乘上系数 $\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}$，再乘上 $\frac{1}{\sqrt{\alpha_t}}$。
- 最后还要加上一个随机噪声：从 $N(0,I)$ 采样 $z$，乘上系数 $\sigma_t$，得到 $x_{t-1}$。

![噪声预测器输出与原始图像加权求和的中间步骤示意图](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0015_00-12-46.jpg)

视频特别强调：按照直觉，把噪声减掉就应该得到更干净的图，流程似乎应该到此结束；但算法还会再加回一个噪声 $\sigma_t z$，这个操作令人匪夷所思，也是 DDPM 算法“暗藏玄机”的又一个地方。采样过程中还会再次采样噪声 $z$；当 $t>1$ 时采样，否则令 $z=0$。

![扩散模型推理阶段的采样算法伪代码及单步去噪流程图，展示了从噪声预测到图像生成的具体计算步骤。](/coursenotes/lee-diffusion-model/l03-diffusion-math-1/kf_0016_00-13-42.jpg)

## 要点回顾

- Diffusion Model 包含 Forward Process（加噪）与 Reverse Process（去噪）。
- 可与 VAE 类比：加噪过程像固定的 Encoder，纯噪声图像像 latent representation，去噪过程像 Decoder。
- DDPM 训练算法：采样干净图 $x_0$、时间步 $t$、噪声 $\epsilon$，构造 $x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon$，训练 Noise Predictor 预测 $\epsilon$。
- $\bar{\alpha}_1,\dots,\bar{\alpha}_T$ 通常由大到小设计；$t$ 越大，噪声占比越高。
- 实际训练不是逐步加噪，而是从干净图一步混入噪声，直接预测这次混入的噪声。
- 采样从纯噪声 $x_T$ 开始，循环使用 Noise Predictor 去噪，并按公式减去预测噪声、缩放，再加回 $\sigma_t z$。
- 去噪后还要加回随机噪声，是视频强调的“玄机”之一；本段未展开具体数学推导。

## 视频来源

https://www.youtube.com/watch?v=ifCDXFdeaaM
