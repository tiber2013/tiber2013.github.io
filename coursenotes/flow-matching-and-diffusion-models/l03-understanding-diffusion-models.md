---
title: "第 3 讲 · 深入理解扩散模型（训练、引导、分辨率与采样加速）"
description: "Flow Matching 与扩散模型专题合集 中文图文笔记"
---

# Flow Matching and Diffusion Models L03：深入理解扩散模型（训练、引导、分辨率与采样加速）

> **Flow Matching 与扩散模型专题合集 · L03** ｜ 18 分钟 ｜ [原视频](https://www.youtube.com/watch?v=i2qSxMVeVLI)

## 核心结论

扩散模型是一类多步隐变量生成模型，通过前向过程逐步向数据添加高斯噪声、反向过程逐步去噪，并在证据下界（ELBO）框架下最小化真实后验与去噪分布之间的 KL 散度。在训练目标化简后，去噪网络的均值匹配等价于预测干净图像 $\mathbf{x}_0$、预测所加噪声 $\boldsymbol{\epsilon}$ 或（借助 Tweedie 公式）预测对数概率梯度（Score Function）三种形式。在可控生成与尺度扩展上，Classifier-Free Guidance 通过在单个条件网络中引入空条件免除了外部分类器，而级联超分、潜空间扩散（LDM）与端到端调度方法共同推动了高分辨率图像合成。针对扩散采样步数多、推理慢的瓶颈，DDIM 通过非马尔可夫过程实现免重训少步确定性采样，渐进式蒸馏、一致性模型（含 LCM-LoRA）以及对抗扩散蒸馏（ADD）进一步将推理加速至少步乃至单步交互级。

## 生成模型基础与变分下界（ELBO） [00:00 - 03:15]

扩散模型在文本生成图像、人物动作迁移（例如 Animate Anyone 将人物照片与骨架姿态结合生成动作视频）、视频合成以及 3D 模型生成等任务中表现突出。本讲围绕**训练（Training）、引导（Guidance）、分辨率（Resolution）与采样速度（Speed）**四个核心主题展开。

![Animate Anyone项目演示：左为原始人物照片，中为姿态骨架估计，右为生成的人物动作图](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0001_00-00-06.jpg)
*图注：Animate Anyone 项目演示——左为原始人物照片，中为姿态骨架估计，右为生成的人物动作图。*

### 最大似然估计与 KL 散度最小化

假设我们从未知的真实数据分布 $p_{\text{data}}(\mathbf{x})$ 中采集了训练数据集 $\{\mathbf{x}^1, \mathbf{x}^2, \dots, \mathbf{x}^m\} \sim p_{\text{data}}(\mathbf{x})$。生成模型的目标是训练一个参数为 $\theta$ 的解码器（Decoder），将易于采样的简单高斯分布变换为复杂的自然图像分布 $p_\theta(\mathbf{x})$。训练通过**最大似然估计（Maximum Likelihood）**进行：

$$
\theta^* = \arg\max_\theta \prod_{i=1}^{m} p_\theta(\mathbf{x}^i)
$$

先对连乘取对数转化为求和，再将其改写为期望形式并减去一个与参数 $\theta$ 无关的常数项，可以发现：最大化对数似然等价于最小化真实数据分布 $p_{\text{data}}(\mathbf{x})$ 与模型分布 $p_\theta(\mathbf{x})$ 之间的 KL 散度（Kullback–Leibler Divergence）。

![最大似然估计公式与高斯分布经解码器映射到数据分布的示意图](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0002_00-00-53.jpg)
*图注：最大似然估计目标函数及高斯分布经解码器 $\theta$ 映射为数据分布 $p_\theta(\mathbf{x})$ 的示意图。*

### 边际似然难解性与证据下界（ELBO）

由于直接计算对数边际似然 $\log p(\mathbf{x})$ 需要对所有隐变量 $\mathbf{z}$ 求积分（或者需要事先知道真实的隐变量后验分布 $p(\mathbf{z}|\mathbf{x})$），直接优化往往难以计算。为此，引入一个近似编码器分布 $q(\mathbf{z}|\mathbf{x})$（满足归一化条件 $\int q(\mathbf{z}|\mathbf{x})\,\mathrm{d}\mathbf{z} = 1$），将 $\log p(\mathbf{x})$ 写为关于 $q(\mathbf{z}|\mathbf{x})$ 的期望，利用贝叶斯公式并乘以 $\frac{q(\mathbf{z}|\mathbf{x})}{q(\mathbf{z}|\mathbf{x})}$ 拆分后得到：

$$
\log p(\mathbf{x}) = \mathbb{E}_{q(\mathbf{z}|\mathbf{x})}\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z}|\mathbf{x})}\right] + D_{\mathrm{KL}}\big(q(\mathbf{z}|\mathbf{x}) \parallel p(\mathbf{z}|\mathbf{x})\big)
$$

因为我们无法获得真实后验 $p(\mathbf{z}|\mathbf{x})$，第二项 KL 散度无法直接计算；但根据 KL 散度的非负性，第一项构成了对数边际似然（统计学中也称 Evidence）的下界，即**证据下界（Evidence Lower Bound, ELBO）**：

$$
\log p(\mathbf{x}) \ge \mathbb{E}_{q(\mathbf{z}|\mathbf{x})}\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z}|\mathbf{x})}\right]
$$

在变分自编码器（VAE）中，编码器 $q_\phi(\mathbf{z}|\mathbf{x})$ 与解码器 $p_\theta(\mathbf{x}|\mathbf{z})$ 均由神经网络参数化，通过最大化 ELBO 完成联合训练。

![变分自编码器（VAE）的模型架构与ELBO公式对照](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0004_00-02-39.jpg)
*图注：变分自编码器（VAE）编码–解码结构与 ELBO 优化下界对照。*

### 从 VAE 到扩散模型的隐变量视角

扩散模型同样属于隐变量生成模型，但与 VAE 一步完成编码不同，扩散模型通过多步逐步添加噪声来编码干净图像 $\mathbf{x}_0$（得到隐变量序列 $\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_T$），再通过参数化的解码去噪过程逐步去除噪声以生成样本 $\hat{\mathbf{x}}_0$。

| 模型类型 | 观测变量（Observed） | 隐变量（Latent） | 优化目标（最大化 ELBO） |
|---|---|---|---|
| **VAE** | $\mathbf{x}$ | $\mathbf{z}$ | $\max \mathbb{E}_{q(\mathbf{z}\mid\mathbf{x})}\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z}\mid\mathbf{x})}\right]$ |
| **Diffusion Models** | $\mathbf{x}_0$ | $\mathbf{x}_1, \dots, \mathbf{x}_T$ | $\max \mathbb{E}_{q(\mathbf{x}_1:\mathbf{x}_T\mid\mathbf{x}_0)}\left[\log \frac{p(\mathbf{x}_0:\mathbf{x}_T)}{q(\mathbf{x}_1:\mathbf{x}_T\mid\mathbf{x}_0)}\right]$ |

![VAE与扩散模型的优化目标公式对比](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0005_00-03-14.jpg)
*图注：VAE 与扩散模型的观测变量、隐变量定义及最大化 ELBO 目标公式对比。*

## 扩散模型的训练目标与三种等价解释 [03:16 - 09:27]

### 前向编码过程与 ELBO 拆解

扩散模型的前向编码过程可表示为一系列高斯转移概率的乘积。在每一个时间步 $t$，转移分布定义为：

$$
q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}\big(\mathbf{x}_t; \sqrt{\alpha_t}\mathbf{x}_{t-1}, (1-\alpha_t)\mathbf{I}\big)
$$

其中均值是上一步图像 $\mathbf{x}_{t-1}$ 乘以小于 1 的缩放系数 $\sqrt{\alpha_t}$，方差为 $(1-\alpha_t)\mathbf{I}$，从而确保经过足够多步后，最终隐变量 $\mathbf{x}_T$ 会退化为接近纯高斯噪声。

对扩散模型的 ELBO 进行推导分解后，优化目标包含三个部分：
1. **先验匹配项（Prior Matching）**：约束扩散终点 $\mathbf{x}_T$ 的分布接近高斯先验，这一性质已由前向加噪过程自动满足。
2. **重构项（Reconstruction）**：与 VAE 的重构项类似，计算简单。
3. **去噪匹配项（Denoising Matching）**：核心训练目标，即最小化以下 KL 散度之和：

$$
\min_\theta \sum_{t=2}^{T} \mathbb{E}_{q(\mathbf{x}_t|\mathbf{x}_0)}\Big[ D_{\mathrm{KL}}\big(q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0) \parallel p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t)\big) \Big]
$$

### 重参数化技巧与任意步前向采样 $q(\mathbf{x}_t | \mathbf{x}_0)$

为了直接从干净图像 $\mathbf{x}_0$ 得到任意时刻 $t$ 的带噪图像分布 $q(\mathbf{x}_t | \mathbf{x}_0)$，需要借助**重参数化技巧（Reparameterization Trick）**，把高斯随机变量改写为独立标准正态噪声 $\boldsymbol{\epsilon}_0 \sim \mathcal{N}(\boldsymbol{\epsilon}; \mathbf{0}, \mathbf{I})$ 的确定性函数。例如第一步为：

$$
\mathbf{x}_1 = \sqrt{\alpha_1}\mathbf{x}_0 + \sqrt{1-\alpha_1}\boldsymbol{\epsilon}_0
$$

将每一步表达式递归代入后续时间步，并利用“两个独立高斯随机变量之和仍服从高斯分布”的性质化简，即可将任意时间步 $t$ 的带噪图像直接写成 $\mathbf{x}_0$ 与单一噪声变量 $\boldsymbol{\epsilon}$ 的线性组合，实现从 $q(\mathbf{x}_t | \mathbf{x}_0)$ 的一步直接采样：

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{\epsilon}; \mathbf{0}, \mathbf{I})
$$

![扩散模型前向过程的高斯分布定义及单步加噪公式推导](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0007_00-04-42.jpg)
*图注：扩散模型前向高斯转移定义 $q(\mathbf{x}_t|\mathbf{x}_{t-1})$、单步重参数化采样公式及去噪匹配 KL 目标。*

### 真实后验 $q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0)$ 与 $L_2$ 均值匹配损失

在已知干净图像 $\mathbf{x}_0$ 和第 $t$ 步带噪图像 $\mathbf{x}_t$ 时，条件分布 $q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0)$ 描述了“少一步噪声”的图像 $\mathbf{x}_{t-1}$ 应当如何分布。借助条件概率定义与贝叶斯公式展开后，涉及的三项概率均为已知高斯分布，因此该后验分布仍为高斯分布：

$$
q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}\big(\mathbf{x}_{t-1}; \boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0), \boldsymbol{\Sigma}_q(t)\big)
$$

其中方差 $\boldsymbol{\Sigma}_q(t)$ 具有解析闭式解，均值 $\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0)$ 在几何上恰好位于 $\mathbf{x}_0$ 与 $\mathbf{x}_t$ 之间的连线上：

$$
\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0) = \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}}(1-\alpha_t)}{1-\bar{\alpha}_t}\mathbf{x}_0
$$

![扩散模型前向编码与反向解码流程及KL散度损失函数公式](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0008_00-06-10.jpg)
*图注：真实去噪后验 $q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0)$ 与模型预测分布 $p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)$ 的高斯参数定义及连线均值示意图。*

去噪网络（通常采用 U-Net，记为 $\theta$）将反向分布建模为具有相同方差的高斯分布 $p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t) = \mathcal{N}\big(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \boldsymbol{\Sigma}_q(t)\big)$。由于两个高斯分布方差相同，最小化它们之间的 KL 散度等价于最小化两个均值之间的加权 $L_2$ 距离：

$$
\sum_{t=2}^{T} \mathbb{E}_{q(\mathbf{x}_t|\mathbf{x}_0)}\Big[ w(t) \big\| \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) - \boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0) \big\|_2^2 \Big]
$$

实际训练时，只需从训练集采样 $\mathbf{x}_0$ 与标准高斯噪声 $\boldsymbol{\epsilon}$，用前向公式生成 $\mathbf{x}_t$ 后送入带时间步 $t$ 条件的 U-Net，即可计算上述 $L_2$ 损失。

![扩散模型前向编码与U-Net解码流程图及核心损失函数公式](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0009_00-07-03.jpg)
*图注：去噪均值匹配的加权 $L_2$ 损失、闭式后验均值 $\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0)$ 及 U-Net 训练数据流。*

### 训练目标的三种等价解释

对上述真实均值 $\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0)$ 与模型参数化形式 $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ 做代数变换，可以得到三种等价的扩散模型训练视角：

#### 解释一：预测干净图像 $\mathbf{x}_0$

观察 $\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0)$ 可知，真实均值是输入 $\mathbf{x}_t$ 与干净图像 $\mathbf{x}_0$ 的线性组合。由于 $\mathbf{x}_t$ 本身就是去噪网络的已知输入，没有必要让网络去预测已知项，因此可将 $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ 写成完全相同的线性组合形式，仅要求网络直接预测干净图像 $\mathbf{x}_0$。

#### 解释二：预测所加噪声 $\boldsymbol{\epsilon}$

根据前向公式 $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$，可将 $\mathbf{x}_0$ 反解为 $\mathbf{x}_t$ 与噪声 $\boldsymbol{\epsilon}$ 的函数并代回 $\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0)$，从而将真实均值改写为 $\mathbf{x}_t$ 与 $\boldsymbol{\epsilon}$ 的线性组合。相应地令 $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ 匹配该形式，去噪网络便转化为预测被添加到图像中的噪声 $\hat{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t)$。

#### 解释三：通过 Tweedie 公式预测 Score Function $\mathbf{s}_\theta(\mathbf{x}_t, t)$

**Tweedie 公式（Tweedie's Formula）**指出：若观测样本 $\mathbf{z}$ 服从高斯分布 $\mathbf{z} \sim \mathcal{N}(\mathbf{z}; \boldsymbol{\mu}_{\mathbf{z}}, \boldsymbol{\Sigma}_{\mathbf{z}})$，则均值的后验期望等于观测值加上协方差乘以对数密度梯度（即 Score）：

$$
\mathbb{E}[\boldsymbol{\mu}_{\mathbf{z}} | \mathbf{z}] = \mathbf{z} + \boldsymbol{\Sigma}_{\mathbf{z}} \nabla_{\mathbf{z}} \log p(\mathbf{z})
$$

![Tweedie公式的数学表达及发明者Maurice Tweedie的肖像](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0010_00-07-39.jpg)
*图注：Tweedie 公式及其提出者 Maurice Tweedie 肖像。*

将 Tweedie 公式应用到前向分布 $q(\mathbf{x}_t | \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1-\bar{\alpha}_t)\mathbf{I})$ 上，可以消去 $\mathbf{x}_0$，将模型均值参数化为基于得分函数 $\mathbf{s}_\theta(\mathbf{x}_t, t)$ 的形式：

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\mathbf{x}_t + \frac{1-\alpha_t}{\sqrt{\alpha_t}}\mathbf{s}_\theta(\mathbf{x}_t, t)
$$

此时网络学习逼近对数概率梯度 $\nabla \log p(\mathbf{x}_t)$，即**基于分数的生成模型（Score-based Models）**的目标函数：

$$
\sum_{t=2}^{T} \mathbb{E}_{q(\mathbf{x}_t|\mathbf{x}_0)}\Big[ w(t) \big\| \mathbf{s}_\theta(\mathbf{x}_t, t) - \nabla \log p(\mathbf{x}_t) \big\|_2^2 \Big]
$$

经推导可得，真实数据分布的对数梯度与所加噪声之间仅相差一个负比例系数：

$$
\nabla_{\mathbf{x}_t} \log p(\mathbf{x}_t) = -\frac{1}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}
$$

这一关系具有直观的几何含义：由于 $\mathbf{x}_t$ 是由 $\mathbf{x}_0$ 加上噪声 $\boldsymbol{\epsilon}$ 得到的，沿着噪声的反方向移动以去除噪声，自然会提高数据对数概率 $\log p(\mathbf{x}_t)$，将样本拉回真实数据流形 $p_{\text{data}}(\mathbf{x})$。

![扩散模型中score function与数据分布梯度的关系示意图](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0011_00-08-14.jpg)
*图注：Score Matching 训练目标、对数梯度 $\nabla_{\mathbf{x}_t}\log p(\mathbf{x}_t)$ 与噪声 $\boldsymbol{\epsilon}$ 的负比例关系及二维空间梯度指向示意图。*

### 三种解释的统一性与多步采样的必要性

在二维平面可视化中，虽然可以直接训练网络一步从 $\mathbf{x}_t$ 预测干净图像 $\mathbf{x}_0$，但单步跨度过大、难度过高，直接预测往往导致生成质量较差。因此，无论采用预测 $\mathbf{x}_0$、沿预测噪声反方向迈出一小步，还是沿 Score 梯度方向微调，三种写法最终都导向**完全相同的单步转移分布** $p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)$。通过从该分布反复迭代采样，模型构建了一条从纯噪声逐步通往干净数据流形的路径。

![扩散模型反向过程均值μ_θ(x_t,t)的计算公式及采样方向示意图](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0012_00-09-07.jpg)
*图注：利用得分函数 $\mathbf{s}_\theta(\mathbf{x}_t, t)$ 计算的反向过程均值 $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ 及二维采样更新方向。*

## 条件生成与引导机制（Guidance） [09:28 - 11:20]

训练好的扩散模型从噪声 $p(\mathbf{x}_T)$ 采样得到分布 $p_\theta(\mathbf{x}_0)$，称为无条件生成。当希望根据给定条件信号 $y$（如文本提示 $y = \text{"A cat wearing sunglasses"}$）精确控制生成内容时，就需要引入**条件生成（Conditional Generation）**。

![条件生成流程图，展示从噪声分布通过解码器逐步去噪生成戴墨镜猫图像的过程](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0013_00-09-42.jpg)
*图注：条件生成流程——条件信号 $y$ 引导解码器 $\theta$ 从噪声分布 $p(\mathbf{x}_T)$ 逐步去噪得到目标图像。*

### Classifier Guidance（分类器引导）

从 Score 估计的视角出发，条件生成需要在时间步 $t$ 估计条件得分。利用贝叶斯公式，条件得分可以分解为无条件得分加上一个带缩放因子 $\gamma > 0$ 的分类器对抗梯度：

$$
\nabla \log p_\gamma(\mathbf{x}_t | y) = \nabla \log p(\mathbf{x}_t) + \gamma \nabla \log p(y | \hat{\mathbf{x}}_0)
$$

这种方式可以直接复用已经训练好的无条件扩散模型，并利用外部分类器引导采样方向。然而，现成的预训练分类器通常是在干净图像上训练的，如果直接为其输入带噪图像 $\mathbf{x}_t$ 则需要重新训练分类器。为此，可以利用 U-Net 当前预测的噪声 $\hat{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t)$ 反推出对干净图像的估计 $\hat{\mathbf{x}}_0$：

$$
\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\hat{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}
$$

虽然此时估计得到的 $\hat{\mathbf{x}}_0$ 仍有些模糊，但现成分类器通常对此具备相当的鲁棒性（Universal Guidance [Bansal et al. 2023]）。

![Classifier Guidance完整架构图，包含条件score分解公式和U-Net去噪网络结构](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0014_00-10-35.jpg)
*图注：Classifier Guidance 架构图——结合无条件得分与基于估计图像 $\hat{\mathbf{x}}_0$ 的分类器对抗梯度（Universal Guidance）。*

### Classifier-Free Guidance（无分类器引导，Ho & Salimans 2021）

为进一步省去额外的分类器，可以对公式第二项再次应用贝叶斯公式，将其拆解为条件得分与无条件得分之差，从而完全消去分类器项（即 Classifier-Free Guidance）。由于独立训练条件与无条件两套去噪网络代价过高，实际中只需训练**单个**条件去噪网络 $\mathbf{s}_\theta(\mathbf{x}_t, t, y)$，并通过传入**空条件（null condition）**来表征无条件模型。与无引导采样相比，Classifier-Free Guidance 显著提升了生成图像的保真度与条件匹配程度。

![Classifier-free Guidance方法的效果对比图，展示柯基犬图像生成结果](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0015_00-11-10.jpg)
*图注：Classifier-Free Guidance（Ho and Salimans 2021）生成效果对比——左组为无引导样本，右组为施加引导后的柯基犬生成结果。*

## 高分辨率图像生成策略 [11:21 - 12:37]

视频系统梳理了扩散模型生成高分辨率图像的三大类方法：

| 方法类别 | 实现思路 | 核心特点与局限 |
|---|---|---|
| **级联扩散（Cascade）** | 先用扩散模型生成低分辨率图像（如 $64 \times 64$），再用独立的超分扩散模型放大 | 图像分辨率逐级提升；需要分别训练多套扩散模型 |
| **潜扩散模型（Latent Diffusion Models, LDM）** | 先训练 VAE 编码器 $E$ 将高分辨率图像 $\mathbf{x}$ 压缩至低分辨率隐编码 $\mathbf{z}$，在隐空间高效训练去噪模型（$\mathbf{z}_T \to \mathbf{z}_{T-1}$），最后用解码器 $D$ 重建高分辨率图像 $\hat{\mathbf{x}}$ | VAE 训练结合重构损失、对抗损失（确保锐利细节）及隐变量正则化损失；同样需独立训练 VAE 与扩散模型 |
| **端到端方法（End-to-End）** | 仅使用单一扩散模型直接合成高分辨率图像 | 无需训练多个分离模型；代表性思路包括调整高分辨率噪声调度（Noise Schedules）、多尺度损失（Multiscale Loss）与渐进式训练（Progressive Training） |

![Latent Diffusion Models完整流程及去噪步骤示意图](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0016_00-12-03.jpg)
*图注：Latent Diffusion Models（LDM）架构——编码器 $E$、隐表示 $\mathbf{z}$、解码器 $D$ 重构及隐空间逐步去噪过程。*

## 采样加速与模型蒸馏技术 [12:38 - 17:28]

标准扩散模型通常需要调用数百甚至 1000 次去噪网络才能生成高质量样本，推理延迟较高。视频介绍了四类主流加速方案：

### 1. DDIM 非马尔可夫采样（Song et al. 2021）

回顾 DDPM 的噪声预测训练目标 $\sum_{t=2}^T \mathbb{E}_{q(\mathbf{x}_t|\mathbf{x}_0)}\big[ w(t) \| \hat{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t) - \boldsymbol{\epsilon} \|_2^2 \big]$，如果暂时忽略权重项 $w(t)$，该目标能够成立实际上只依赖三个条件：
1. 前向边缘分布形式不变：$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$；
2. 真实均值线性形式：$\boldsymbol{\mu}_q(\mathbf{x}_t, \mathbf{x}_0) = a\mathbf{x}_t + b\boldsymbol{\epsilon}$；
3. 模型估计均值采用同构形式：$\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = a\mathbf{x}_t + b\hat{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t)$。

值得注意的是，这三条约束**并不要求前向转移概率满足马尔可夫性质**。DDIM 据此构造了一族非马尔可夫扩散过程 $q(\mathbf{x}_t | \mathbf{x}_{t-1}, \mathbf{x}_0)$，求解出满足上述约束的系数 $a$ 和 $b$。由此得到的反向高斯方差 $\sigma_t$ 可设为任意值：当 $\sigma_t = 0$ 时，生成过程变为完全**确定性（Deterministic）**的映射，唯一随机性来自初始采样噪声。定量对比表明：在 1000 步时 DDPM 效果更好，但随着步数减少，DDPM 生成质量迅速恶化，而 DDIM 仍能维持良好质量——且**无需重新训练模型**，直接将 DDPM 训练好的权重配合 DDIM 采样器使用即可。

![DDIM公式参数a和b的求解条件](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0017_00-13-32.jpg)
*图注：DDIM（Song et al. 2021）的三个约束条件及非马尔可夫前向过程示意图。*

### 2. 渐进式蒸馏（Progressive Distillation）

尽管 DDIM 大幅降低了步数，但仍需多步迭代。渐进式蒸馏将预训练模型作为教师模型，训练学生去噪网络用 **1 步**采样复现教师模型 **2 步**采样的结果，从而使采样步数直接减半；随后把学生模型当作新的教师模型并重复该过程，直至收敛到目标步数。此外，还可以将需要同时评估条件与无条件分支的 Classifier-Free Guidance 蒸馏合并进单个模型，并与渐进式蒸馏和潜扩散模型结合以进一步提速。

![渐进式蒸馏示意图，展示从数据分布到教师模型再到学生模型的蒸馏过程](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0018_00-14-42.jpg)
*图注：渐进式蒸馏示意图——蓝色学生单步轨迹拟合黄色教师多步轨迹，逐轮将采样步数减半。*

### 3. 一致性模型与 LCM-LoRA（Consistency Models, Song et al. 2023）

一致性模型的核心思想是训练映射函数 $f_\theta(\mathbf{x}_t, t)$，使得扩散轨迹上任意时间步的点（如 $(\mathbf{x}_t, t)$、$(\mathbf{x}_{t'}, t')$、$(\mathbf{x}_T, T)$）都预测出同一个轨迹起点 $(\mathbf{x}_0, 0)$，从而同时支持单步生成（$f_\theta(\mathbf{x}_T, T)$）与少步生成。将一致性蒸馏应用于潜空间即可得到 Latent Consistency Models（LCM），仅需极少步数便能生成高分辨率图像。

视频进一步结合 **LoRA** 阐释了风格微调与加速能力的解耦组合：将预训练模型微调至像素风、乐高、宜家说明书或动漫等特定风格时，全参数微调计算和存储成本高昂；通常只需微调去噪网络中的交叉注意力层（Cross-Attention Layers），冻结原始权重 $W_0$ 并对残差参数矩阵实施低秩近似。在 LCM-LoRA 中，将一致性蒸馏前后模型参数的差值定义为“加速向量”，通过将加速向量与任意风格化微调的 LoRA 向量线性组合，即可直接赋予其他微调模型少步加速能力。

![Consistency Models 原理示意图，展示多步去噪与单步生成（Single-step generation）的轨迹对比](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0019_00-15-17.jpg)
*图注：Consistency Models（Song et al. 2023）示意图——轨迹任意位置通过 $f_\theta$ 映射回起点 $\mathbf{x}_0$，支持单步生成。*

### 4. 对抗扩散蒸馏（Adversarial Diffusion Distillation, ADD, Sauer et al. 2023）

如果仅使用冻结的教师 U-Net（$\psi$）通过 Score Distillation 损失蒸馏学生 U-Net（$\theta$），学生模型预测出的去噪图像往往会显得模糊（blurry）。ADD 引入了可训练的判别器 $\phi$，同时联合优化**对抗损失（Adversarial Loss）**与**得分蒸馏损失（Score Distillation Loss）**，最终使文本到图像生成达到交互级响应速度。

![对抗扩散蒸馏(ADD)的架构图，包含教师模型、学生模型和判别器三个组件及数据分布示意图](/coursenotes/flow-matching-and-diffusion-models/l03-understanding-diffusion-models/kf_0020_00-16-46.jpg)
*图注：对抗扩散蒸馏（ADD, Sauer et al. 2023）三组件架构——冻结教师网络 $\psi$、学生网络 $\theta$ 与判别器 $\phi$。*

## 要点回顾

- **变分下界统一框架**：最大化数据似然等价于最小化 $p_{\text{data}}$ 与 $p_\theta$ 的 KL 散度；扩散模型可视为将单步隐变量编码拓展为多步渐进加噪的隐变量模型，同样通过最大化 ELBO 推导训练目标。
- **训练目标与三种等价视角**：重参数化技巧给出任意步前向采样 $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$；去噪匹配 KL 散度化简为真实后验均值与模型均值的加权 $L_2$ 距离，等价于预测 $\mathbf{x}_0$、预测噪声 $\boldsymbol{\epsilon}$ 或（结合 Tweedie 公式）预测对数梯度 Score Function $\mathbf{s}_\theta(\mathbf{x}_t, t)$。
- **条件生成与引导策略**：Classifier Guidance 借助基于估计图像 $\hat{\mathbf{x}}_0$ 的分类器梯度引导采样；Classifier-Free Guidance 通过在单一去噪网络中混用空条件训练，摆脱对额外分类器的依赖并显著改善生成质量。
- **高分辨率生成路径**：级联扩散与潜扩散模型（LDM）均需分阶段训练多个模型（LDM 将扩散迁移至 VAE 低维隐空间），而端到端方案通过噪声调度调整、多尺度损失和渐进训练直接在单模型中实现高分辨率生成。
- **采样加速体系**：DDIM 通过非马尔可夫过程与 $\sigma_t = 0$ 确定性采样实现免重训加速；渐进式蒸馏、一致性模型（及可与风格向量线性组合的 LCM-LoRA）和融合对抗损失的 ADD 不断压缩采样步数，最终实现极少步乃至单步交互式生成。

## 视频来源

https://www.youtube.com/watch?v=i2qSxMVeVLI
