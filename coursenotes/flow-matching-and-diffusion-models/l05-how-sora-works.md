---
title: "第 5 讲 · OpenAI Sora 原理解析"
description: "Flow Matching 与扩散模型专题合集 中文图文笔记"
---

# Flow Matching and Diffusion Models L05：OpenAI Sora 原理解析

> **Flow Matching 与扩散模型专题合集 · L05** ｜ 4 分钟 ｜ [原视频](https://www.youtube.com/watch?v=fG3IE9dkyKY)

## 核心结论

OpenAI 发布的 Sora 是一个文生视频模型，能够生成长达 1 分钟、高分辨率且具备 3D 一致性与复杂场景动态的视频。在核心架构上，Sora 将图像领域的潜在扩散模型（Latent Diffusion Models）扩展至时空潜变量空间，并采用 Diffusion Transformer（DiT）替代传统 U-Net 作为去噪骨干网络，以获得在数据与算力上的良好扩展性（Scaling）。同时，Sora 借鉴 NaViT 的 Patch 打包思路处理不同时长、分辨率和宽高比的原生视频，并利用类似 DALL-E 3 的重标注（Recaptioning）技术提升文本理解能力。尽管在玻璃破碎、物体刚性等物理细节上仍有局限，但通过大规模扩展训练，Sora 已展现出 3D 一致性、物体恒常性与物体物理交互等涌现能力。

## Sora 的定位与扩散模型基础 [00:00 - 00:54]

Sora 是由 OpenAI 推出的文生视频（Text-to-Video）模型，能够生成高分辨率、时长可达 1 分钟的视频，并在画面中呈现出逼真的场景动态、出色的 3D 一致性，以及流体力学、雪花粒子和光线折射等物理现象。

![圣托里尼岛蓝调时刻的航拍景观，展示白色基克拉泽斯建筑和蓝色圆顶教堂](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0001_00-00-12.jpg)
*图：Sora 生成的圣托里尼岛蓝调时刻航拍视频，体现出良好的 3D 视角一致性与光影效果（附原始提示词）。*

![金毛寻回犬幼犬在雪地中玩耍，头部沾满雪花的特写镜头](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0002_00-00-20.jpg)
*图：Sora 生成的金毛寻回犬幼犬雪地玩耍视频，展示雪花粒子与复杂运动动态。*

Sora 的生成机制建立在**扩散模型（Diffusion Models）**之上，整个过程包含前向加噪编码与反向去噪解码两个阶段：

1. **前向编码（Encoding）**：从清晰图像 $\mathbf{x}_0$ 出发，连续多次添加高斯噪声（Gaussian noise），使其逐步退化为纯噪声 $\mathbf{x}_T$：

$$
\mathbf{x}_0 \longrightarrow \mathbf{x}_1 \longrightarrow \mathbf{x}_2 \longrightarrow \cdots \longrightarrow \mathbf{x}_T
$$

2. **反向解码（Decoding）**：训练一个参数为 $\theta$ 的去噪网络（Denoising Network），从纯噪声 $\mathbf{x}_T$ 出发逐步去除噪声，最终重建出清晰图像 $\hat{\mathbf{x}}_0$：

$$
\mathbf{x}_T \longrightarrow \mathbf{x}_{T-1} \longrightarrow \cdots \longrightarrow \hat{\mathbf{x}}_0
$$

![扩散模型完整前向编码与反向解码过程示意图，展示从加噪到去噪重建的全流程](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0004_00-00-36.jpg)
*图：扩散模型的前向编码（$\mathbf{x}_0 \to \dots \to \mathbf{x}_T$）与反向解码（$\mathbf{x}_T \to \mathbf{x}_{T-1} \to \dots \to \hat{\mathbf{x}}_0$）完整过程。*

在训练阶段，首先从数据集中采样一张清晰图像 $\mathbf{x}_0$，并从标准高斯分布采样噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{\epsilon}; 0, \mathbf{I})$，通过前向扩散步骤构造出带噪图像 $\mathbf{x}_t$；随后训练去噪网络根据带噪图像 $\mathbf{x}_t$、时间步 $t$ 以及文本提示词 $y$（Prompt），预测所添加的噪声（在图表中记为估计分数 $s_\theta(\mathbf{x}_t, t, y)$），并在推理时迭代执行 $T - 1$ 步去噪生成最终图像。

![扩散模型从编码到解码的完整流程图](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0005_00-00-42.jpg)
*图：训练时从数据集采样原始图像 $\mathbf{x}_0$，并从标准高斯分布 $\boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{\epsilon}; 0, \mathbf{I})$ 采样噪声。*

![基于U-Net的去噪模型结构与估计分数输出示意图](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0006_00-00-54.jpg)
*图：基于 U-Net 的条件去噪网络 $\theta$，输入带噪图像 $\mathbf{x}_t$、时间步 $t$ 与文本提示词 $y$，迭代执行 $\times (T - 1)$ 步并输出估计分数 $s_\theta(\mathbf{x}_t, t, y)$。*

## 高分辨率图像与视频生成范式：级联扩散与潜在扩散 [00:54 - 01:32]

直接在像素空间生成高分辨率图像或视频计算开销巨大，视频介绍了两种主流的高分辨率生成方案：

### 1. 级联扩散模型（Cascade Diffusion Models）

代表工作包括 `[Ho et al. 2021]` 与 `[Imagen: Saharia et al. 2022]`。该方案先由文生图扩散模型 $\theta$ 根据提示词 $y$ 生成低分辨率图像（如 $64 \times 64$），再串联多个超分辨率扩散模型（SR Diffusion Model，$\phi^1_{\text{SR}}, \phi^2_{\text{SR}}$），同样以提示词 $y$ 为条件逐级上采样至更高分辨率（$64 \times 64 \to 256 \times 256 \to 1024 \times 1024$）。

![级联扩散模型（Cascade Diffusion Models）的三阶段架构与图像生成流程](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0008_00-01-06.jpg)
*图：级联扩散模型三阶段架构，通过文生图模型与两级超分扩散模型将输出分辨率从 $64\times 64$ 逐级提升至 $256\times 256$ 和 $1024\times 1024$。*

### 2. 潜在扩散模型（Latent Diffusion Models, LDM）与视频扩展

代表工作包括 `[Rombach et al. 2022]` 与 `[Vahdat et al. 2021]`。该方案使用变分自编码器（VAE）将高维输入图像 $\mathbf{x}$ 压缩为低维潜变量 $\mathbf{z}$（$\mathbf{x} \xrightarrow{E} \mathbf{z} \xrightarrow{D} \hat{\mathbf{x}}$），从而在紧凑的潜空间中高效训练去噪网络 $\theta$：在提示词 $y$ 引导下从噪声潜变量 $\mathbf{z}_T$ 逐步去噪得到干净潜变量 $\hat{\mathbf{z}}_0$，最后经解码器 $D$ 重建回高分辨率 RGB 图像。

![潜在扩散模型的完整流程：包含编解码器结构与潜在空间去噪过程](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0010_00-01-18.jpg)
*图：潜在扩散模型通过编码器 $E$ 与解码器 $D$ 构建潜空间，并在潜空间执行基于提示词 $y$ 的去噪过程（$\mathbf{z}_T \to \mathbf{z}_{T-1} \to \dots \to \hat{\mathbf{z}}_0$）。*

同样的思想可直接扩展至视频生成（**Video Latent Diffusion Models**）：先用编码器 $E$ 将原始视频 $\mathbf{x}$ 压缩为**时空潜变量（Spatiotemporal Latent）** $\mathbf{z}$，在潜空间中训练去噪网络 $\theta$ 生成干净潜变量 $\hat{\mathbf{z}}_0$，最后由解码器 $D$ 解码还原为 RGB 视频 $\hat{\mathbf{x}}$。

![视频潜在扩散模型（Video Latent Diffusion Models）的架构流程图](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0011_00-01-30.jpg)
*图：视频潜在扩散模型流程，将视频帧压缩为时空潜变量进行去噪，再由解码器 $D$ 重建输出视频。*

## 去噪骨干网络：Diffusion Transformer（DiT）与算力扩展 [01:32 - 02:03]

在潜空间执行单步去噪 $\mathbf{z}_t \xrightarrow{\text{Denoising }\theta} \mathbf{z}_{t-1}$ 时，去噪网络可以采用经典的 U-Net（`[Ho et al. NeurIPS 2020]`），也可以采用基于 Transformer 的架构——**Diffusion Transformer（DiT，`[Peebles and Xie 2023]`）**。DiT 将潜变量经过 `Patchify` 与 `Embed` 转化为嵌入序列，送入 $N$ 层 `DiT Blocks`，再通过 `Layer Norm` 与 `Linear & Reshape` 输出去噪结果。

![去噪过程及U-Net与Transformer两种架构的对比图](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0012_00-01-36.jpg)
*图：潜空间去噪骨干网络对比——基于 U-Net 的架构（左）与基于 Transformer 的 DiT 架构（右，包含 Patchify、Embed、DiT Blocks $\times N$、Layer Norm 与 Linear & Reshape）。*

Sora 选择 DiT 作为去噪网络，核心原因在于其在**数据规模与计算量上的灵活性与可扩展性（Scalability）**：
- **模型规模与 Token 数量扩展**：在 DiT 中，增大 Transformer 模型尺寸以及增加 Token 数量（即减小 Patch 尺寸）均能稳定提升生成质量。
- **视频算力扩展规律（Compute Scaling）**：相同框架下的视频生成同样遵循算力扩展规律——对比 $1\times$ 基础算力、$4\times$ 算力与 $16\times$ 算力的训练结果，视频画质、主体结构与动作连贯性均随计算量增加而显著改善。

![不同计算量下视频生成质量对比](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0013_00-02-00.jpg)
*图：不同训练计算量（$1\times$、$4\times$、$16\times$ compute）下生成的戴蓝帽小狗视频效果对比，展现算力扩展对生成质量的显著提升。*

## 变长与原生宽高比建模：Patch 打包与 NaViT 思路 [02:03 - 02:40]

现实中的视频数据在**时长（Durations）**、**分辨率（Resolution）**和**宽高比（Aspect Ratio，如 `9:16`、`16:9`、`1:1`）**上差异极大。然而，传统 Vision Transformer（ViT）通常在固定长度的 Patch 序列上运行，不得不对视频进行缩放、裁剪或截断以凑成统一尺寸。

为了解决这一局限，Sora 结合了 DiT 的序列表示与 **Native Resolution ViT（NaViT，`[Dehghani et al. 2023]`）** 的思路：
1. 将不同尺寸、不同分辨率的噪声潜变量网格切分为 Patch/Token；
2. 将来自不同规格样本的 Patch **打包（Pack）进同一个序列**中进行扩散训练；
3. 借此避免暴力裁剪或拉伸，使模型能够直接在原生分辨率与多种宽高比下进行训练与生成。

![Diffusion Transformer 中噪声潜变量与 Token 序列的对应关系](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0015_00-02-24.jpg)
*图：DiT 处理多样化时长、分辨率与宽高比（`9:16`、`16:9`）的示意，将二维噪声潜变量网格切分并展平为 `Tokens/Patches` 序列。*

![海龟图片展示9:16、16:9和1:1三种不同宽高比的裁剪效果](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0016_00-02-36.jpg)
*图：Sora 在 `9:16` 竖屏、`16:9` 横屏与 `1:1` 方形等不同原生宽高比下的海龟视频生成效果展示。*

## 数据重标注、长视频一致性与 Sora 技术栈全景 [02:35 - 03:36]

除了去噪架构与原生分辨率建模，Sora 在数据构造、长视频连贯性及整体技术拼图上还包含以下关键设计：

- **数据集重标注（Dataset Recaptioning）**：训练高质量文生视频模型需要大规模高质量的文本-视频配对数据。Sora 采用了来自 **DALL-E 3（`[Betker et al.]`）** 的重标注技术，为训练视频生成细节丰富的高描述性文本标签，从而强化模型对复杂指令的理解能力。
- **长视频内容一致性（Long Video Consistency）**：针对长达 1 分钟视频如何保持内容连贯，视频作者指出目前技术细节尚未完全明确；一种可能的思路是先生成一组稀疏的关键帧（Sparse Keyframes），再以这些关键帧为条件去生成中间的其余帧内容（在精神上与级联扩散一脉相承）。
- **与既往研究的定位对比**：将 Sora 置于已有视频生成技术脉络中，可以看到它并非单一创新，而是多项前沿技术的有机组合：
  - **潜在扩散（Latent Diffusion）**：参考 `W.A.L.T [Gupta et al.]`、`Align your latent [Blattmann et al.]`、`Stable Video Diffusion [Blattmann et al.]`，用于高分辨率视频的潜空间压缩与重建；
  - **级联扩散（Cascade Diffusion）**：参考 `Make-a-video [Singer et al.]`、`Imagen Video [Ho et al.]`、`PYoCo [Ge et al.]`，对应长视频的分层/条件生成思路；
  - **数据集重标注（Dataset Recaptioning）**：借鉴 `DALL-E 3 [Betker et al.]` 增强文本理解；
  - **扩散 Transformer（Diffusion Transformer）**：采用 `DiT [Peebles and Xie]` 提升灵活性与算力/数据扩展性；
  - **原生分辨率建模（Native Resolution）**：借鉴 `NaViT [Dehghani et al.]` 支持原生宽高比训练。
- **未公开的训练数据**：视频特别指出，训练数据集很可能是 Sora 取得成功的最重要因素，但 OpenAI 的技术报告中并未披露任何关于训练数据的具体信息。

![视频生成模型架构演进图，新增Dataset recaptioning、Diffusion transformer和Native resolution模块](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0019_00-03-24.jpg)
*图：Sora 技术演进与既往工作全景对照，串联起 Latent diffusion、Cascade diffusion、Dataset recaptioning（DALL-E 3）、Diffusion transformer（DiT）与 Native resolution（NaViT）五大模块。*

## 扩展生成能力、涌现特性与物理局限 [03:36 - 04:26]

除了基础的文生视频任务，Sora 还支持多种视频编辑与扩展生成任务：
- **静态图像动画化**：让输入静态图像动起来；
- **无缝循环视频**：生成首尾完美衔接的循环视频；
- **跨视频平滑插值**：在两段不同输入视频之间进行平滑过渡与融合。

![视频生成模型将西部小镇和鲨鱼城市两个视频融合为连贯视频的效果展示](/coursenotes/flow-matching-and-diffusion-models/l05-how-sora-works/kf_0020_00-03-48.jpg)
*图：Sora 将两个场景迥异的输入视频（`Video 1` 西部小镇与 `Video 2` 鲨鱼游弋的水下城市）平滑插值融合为连贯视频（`Connected video`）。*

总体而言，通过大规模扩展训练，Sora 展现出多项**涌现能力（Emerging Capabilities）**，包括 **3D 一致性**、**物体恒常性（Object Permanence）**以及**物体之间的物理交互**。不过，Sora 目前仍存在明显局限，尤其是在精确建模复杂物理规律方面，例如**玻璃破碎的物理过程**、**椅子的刚体特性**（可能发生异常形变或漂浮）以及**篮球与篮筐的接触碰撞**。

## 要点回顾

- **基础机制**：Sora 基于扩散模型，通过前向加噪与反向去噪学习生成数据，在潜空间中以文本提示词 $y$ 与时间步 $t$ 为条件迭代去噪。
- **视频潜空间压缩**：沿用 Video Latent Diffusion 思路，借助编解码器将视频压缩为时空潜变量，在潜空间完成去噪后再解码为 RGB 视频。
- **DiT 与 Scaling**：以 Diffusion Transformer（DiT）取代 U-Net，模型规模、Token 数量及计算量（$1\times \to 4\times \to 16\times$）的提升均能持续改善视频质量。
- **原生分辨率与重标注**：结合 NaViT 的 Patch 打包策略适配变长、多分辨率与多宽高比视频，并使用 DALL-E 3 风格的 Recaptioning 提升图文对齐质量。
- **长视频与训练数据**：可能结合稀疏关键帧条件生成思路实现长视频连贯；训练数据被视为成功关键，但技术报告未披露具体细节。
- **能力与局限**：除文生视频外还支持图生视频、循环生成与视频插值，涌现出 3D 一致性与物体恒常性，但在玻璃破碎、刚体约束与碰撞接触等物理建模上仍有不足。

## 视频来源

https://www.youtube.com/watch?v=fG3IE9dkyKY
