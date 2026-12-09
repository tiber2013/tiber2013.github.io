---
title: "第 1 讲 · Diffusion Model 原理浅析：从噪声中“凿”出图像"
description: "李宏毅《生成式 AI：Diffusion Model》 中文图文笔记"
---

# Diffusion Model 原理浅析：从噪声中“凿”出图像

> **李宏毅《生成式 AI：Diffusion Model》 · L01** ｜ 14 分钟 ｜ [原视频](https://www.youtube.com/watch?v=azBugJzmz-o)

## 核心结论

Diffusion Model（本课以 DDPM 为代表）生成图像的方式，是先采样一张纯高斯噪声图，再用同一个 Denoise 模块反复去噪，逐步得到清晰图像。Denoise 模块内部并不是直接输出干净图片，而是由 Noise Predictor 预测当前图像中的噪声，再从输入中减去这份噪声。训练 Noise Predictor 所需的配对数据，来自对真实图片人工逐步加噪的 Forward Process。若要让模型根据文字生成图像，只需在每一步去噪时把文字描述作为额外输入交给 Noise Predictor；而这背后依赖的是海量图文配对数据（如 LAION-5B）。

![视频标题页，展示主题 Diffusion Model 及 DDPM 论文链接](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0001_00-00-00.jpg)

## 课程主题与适用范围 [00:00 - 00:37]

本课介绍 Diffusion Model 的基本概念。Diffusion Model 有多种变形，讲解主要依据最知名的 **Denoising Diffusion Probabilistic Model（DDPM）**。目前较成功的图像生成系统，如 DALL·E、Google 的 Imagen、Stable Diffusion，基本都采用类似方法作为其 Diffusion Model。

## 生成流程：从纯噪声到图片的 Reverse Process [00:42 - 02:26]

生成图片的第一步，是从高斯分布中采样一个向量，其维度与目标图片的像素数相同。例如要生成 256×256 的图片，就要采样一个 256×256 维的向量，再把它排成一张图片的样子。

![演示扩散模型原理的幻灯片，展示一张高斯噪声图像](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0002_00-00-56.jpg)

接下来，把这张纯噪声图送入 **Denoise Network**。Denoise Network 会滤掉一部分噪声；反复执行后，猫的形状逐渐显现，最终期望得到一张清晰图片。去噪次数是事先定好的，每一步都有编号：产生最终图片的步骤编号较小，从纯噪声开始的步骤编号较大。这个从噪声到图片的过程称为 **Reverse Process**。

![扩散模型去噪过程示意图，展示从纯噪声到清晰猫图像的逐步演变](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0003_00-01-51.jpg)

![扩散模型反向过程流程图，标注了Step 1000至Step 1的迭代步骤](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0004_00-02-05.jpg)

## 一个类比：雕像本来就在大理石里 [02:26 - 03:41]

概念上，这件事类似米开朗基罗的说法：雕像本来就已经在大理石里，他只是把不要的部分拿掉。Diffusion Model 也一样——图片本来就在噪声里，模型只是把噪声滤掉，从而产生图片。

![引用米开朗基罗名言类比扩散模型原理，并展示Midjourney生成的雕塑过程](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0005_00-02-29.jpg)

讲者曾尝试用 Midjourney 表达这个意境，但效果不理想，未能画出“大衛像在石頭裡面”的感觉；由此也提到自己 prompt（詠唱）技巧还不纯熟。

## Denoise 模块为什么需要“当前步骤” [03:49 - 05:07]

整个过程中反复使用的是**同一个 Denoise 模型**。但不同步骤的输入差异很大：开始时输入是纯噪声，结束时输入已非常接近完整图片。如果只有一个模型、只吃图片，可能无法都处理好。

因此，Denoise 模型除了接收待去噪的图片，还多接收一个输入，用来表示当前噪声的严重程度，也就是现在进行到第几个去噪步骤：1000 代表刚开始、噪声很大，1 代表最后一步、噪声很小。模型据此对不同步骤做出不同回应。

![扩散模型去噪过程的宏观流程图，展示从Step 1000到Step 1的图像逐步清晰化过程](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0006_00-03-49.jpg)

![扩散模型去噪步骤的微观输入输出示意图，展示噪声图和时间步作为Denoise模块的输入](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0007_00-04-38.jpg)

## Denoise 模块内部：Noise Predictor 与减法 [05:17 - 06:15]

Denoise 模块内部有一个 **Noise Predictor**。它接收待去噪的图片和当前步骤编号，输出一张“预测的噪声图”，即预测这张图片里的噪声长什么样。然后，把预测出的噪声从待去噪图片中减去，得到去噪后的结果。

![Denoise 模块内部结构示意图，展示噪声图像和时间步输入 Noise Predictor 的过程](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0008_00-05-19.jpg)

![Denoise 模块去噪原理图，展示通过减法运算从带噪图像中移除预测噪声得到干净图像](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0009_00-06-01.jpg)

所以，Denoise 模型并不是输入带噪图片、直接输出干净图片；它的做法是先生成输入图片中的噪声，再减掉这份噪声，从而完成去噪。

## 为什么不直接端到端生成干净图 [06:21 - 07:11]

可以训练一个端到端模型，输入带噪图片、直接输出去噪结果，文献中也有人这么做。但多数论文仍选择训练 Noise Predictor，因为“产生一张图片”和“产生噪声”的难度不同：如果模型已经能产生一只带噪声的猫，它几乎已经会画猫了；相比之下，预测图片里的噪声相对简单。因此，直接训练 Noise Predictor 可能更容易，而端到端直接产生去噪结果更困难。

## 训练 Noise Predictor：Forward Process 制造配对数据 [07:11 - 09:27]

训练网络需要配对数据，也就是要告诉 Noise Predictor 图片里的噪声长什么样，它才能学习输出噪声。这份训练数据由人手工创造：

1. 从数据库取一张图片；
2. 从高斯分布随机采样一组噪声加进去，得到有点噪声的图片；
3. 重复采样、重复加噪，得到越来越嘈杂的图片，直到整张图看不出原来是什么。

这个加噪过程称为 **Forward Process**，又称 **Diffusion Process**。

![扩散模型前向加噪过程的示意图，展示猫和人脸图像随步数增加逐渐变为噪声的过程](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0011_00-08-34.jpg)

![扩散模型前向加噪过程示意图，展示从清晰猫图逐步叠加随机噪声直至完全模糊的1000步演变](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0012_00-08-48.jpg)

做完 Forward Process 后，训练数据就有了：**加噪后的图片**和**当前是第几次加噪（Step ID）**作为网络输入，**当时加入的噪声**作为网络应该预测的输出（Ground Truth）。之后就像训练一般网络一样训练下去。

![Noise Predictor 训练流程图，对比 Denoise 模块与 Noise Predictor 的输入输出及 Ground Truth 关系](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0010_00-07-24.jpg)

![噪声预测器训练机制图，说明模型以含噪图像和步数为输入，预测当前步骤的噪声（Ground Truth）](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0013_00-09-16.jpg)

## 文字条件的前提：海量图文配对数据 [09:27 - 12:07]

以上只是从噪声生成图片，还没有考虑文字。若要训练“输入文字、输出图片”的模型，仍然需要图文成对的资料。规模对比如下：

- 作业 6 使用的数据：约 **7 万张图**；
- ImageNet：约 **100 万张图**，但每张图只有一个类别标记，并非“A cat in the snow”这样的图片描述；
- LAION：约 **58.5 亿（5.85B）张图**。

![文本生成图像流程示意图，对比HW6与ImageNet数据集规模](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0014_00-10-25.jpg)

![引入LAION数据集后的规模对比图，显示5.85B数据量级](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0015_00-10-48.jpg)

LAION 有一个检索 Demo 平台，可以查看其中的图片。里面内容非常丰富：不仅有猫的图片与英文文字的对应，还有中文、日文等语言的对应。这也解释了为什么今天的图像生成模型不只看懂英文，中文也大多看得懂——训练数据中本来就包含中文和其他语言。平台里能找到大量名人照片，例如特朗普，所以 Midjourney 画得出特朗普并不奇怪。

![LAION-5B数据集检索界面截图，展示french cat的CLIP检索结果](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0016_00-11-21.jpg)

## 把文字加入 Denoise 与训练 [12:07 - 13:33]

有了图文配对数据后，去噪时的做法很简单：**把文字加到 Denoise 模块**。此时 Denoise 模块不只看输入图片，还会根据一段文字叙述去移除噪声。每一个去噪步骤中，Denoise 模块都会多一个额外输入，即“要根据这段文字生成什么样的图片”。

![文本生成图像（Text-to-Image）的迭代去噪流程示意图，展示从噪声到清晰猫图像的逐步演变](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0017_00-12-09.jpg)

![文本提示词（Prompt）在去噪过程中的作用机制图，显示文本输入引导每一步的去噪方向](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0018_00-12-30.jpg)

具体到模块内部，Noise Predictor 要多接收一个输入，也就是这段文字。

![去噪步骤（Denoise）的内部结构图，展示噪声预测器（Noise Predictor）如何结合文本和时间步预测噪声](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0019_00-12-58.jpg)

训练时的改动同样简单：每张图片都配有一段文字。先对图片做 Diffusion Process，训练时给 Noise Predictor 三样东西：

1. 加噪后的图片；
2. 当前 Step ID；
3. 对应的文字输入。

Noise Predictor 根据这三样东西产生适当的噪声，也就是要去消掉的那份噪声。

## DDPM 的完整算法与遗留问题 [13:33 - 13:53]

这就是 DDPM 的完整算法：原始论文中的 **Algorithm 1（Training）**与 **Algorithm 2（Sampling）**，内容就是上面这些。不过这两个算法里还暗藏一些玄机，讲者留待下次再讲。

![去噪扩散概率模型的训练与采样算法伪代码对比](/coursenotes/lee-diffusion-model/l01-diffusion-overview/kf_0020_00-13-34.jpg)

## 要点回顾

- Diffusion Model 以 DDPM 为代表；DALL·E、Imagen、Stable Diffusion 等系统采用类似方法。
- 生成从高斯噪声采样开始，向量维度等于目标图片像素数；反复去噪的整个过程称为 **Reverse Process**。
- 去噪步骤有编号：编号大表示噪声重，编号小表示接近完成；最终图片在编号较小的步骤产生。
- 整个过程复用**同一个 Denoise 模型**，但额外输入“当前步骤编号”，让模型知道噪声严重程度。
- Denoise 模块内部是 **Noise Predictor**：预测输入图片中的噪声，再从输入中减去该噪声，而不是直接端到端输出去噪结果。
- 选择预测噪声而非直接生成干净图，是因为预测噪声相对容易；能画出带噪的猫，几乎就等于会画猫。
- 训练数据由 **Forward Process（Diffusion Process）** 人工制造：对真实图片逐步加高斯噪声，直到完全看不出原图。
- Noise Predictor 的训练输入是“加噪图片 + Step ID”，输出目标是“当时加入的噪声”。
- 文字生成图像需要海量图文配对数据：作业数据约 7 万张、ImageNet 约 100 万张，而 LAION 约 58.5 亿张。
- 加入文字条件只需在每一步去噪时，把文字描述作为额外输入交给 Denoise 模块或 Noise Predictor；训练时同样多给一个文字输入。
- DDPM 的完整训练与采样流程就是原始论文的 Algorithm 1 与 Algorithm 2，其中仍有细节留待后续讲解。

## 视频来源

https://www.youtube.com/watch?v=azBugJzmz-o
