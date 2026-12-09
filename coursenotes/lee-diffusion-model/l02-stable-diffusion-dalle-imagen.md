---
title: "第 2 讲 · 【生成式AI】Stable Diffusion、DALL-E、Imagen 背後共同的套路"
description: "李宏毅《生成式 AI：Diffusion Model》 中文图文笔记"
---

# 【生成式AI】Stable Diffusion、DALL-E、Imagen 背後共同的套路

> **李宏毅《生成式 AI：Diffusion Model》 · L02** ｜ 20 分钟 ｜ [原视频](https://www.youtube.com/watch?v=JbfcAaBT66U)

**核心结论**

今天最好的文生图模型——Stable Diffusion、DALL-E、Imagen——背后基本共享同一套三组件框架：文本编码器、生成模型、解码器。文本编码器把文字叙述变成向量；生成模型在“图片压缩后的中间产物”上生成；解码器再把中间产物还原成完整图片。视频强调，文本编码器对最终生成品质影响很大，而扩散模型本身的大小影响相对有限。评估这类模型常用 FID（越小越好）和 CLIP Score（越大越好），三个模块通常是分开训练后再组合起来。

## 一、统一框架：文本编码器 + 生成模型 + 解码器 [00:00 - 02:07]

今天最好的影像生成模型，内部基本上有三个元件：

1. **文本编码器（Text Encoder）**：把一段文字叙述变成一个一个向量。
2. **生成模型（Generation Model）**：输入杂讯，同时接收文本编码器的输出，产生一个“中间产物”。今天大家通常用 Diffusion Model，但用别的方法也可以。
3. **解码器（Decoder）**：把中间产物还原回原始图片。

中间产物是图片被压缩后的结果。它可能是人看得懂、但比较小比较模糊的图片，也可能是人根本看不懂的东西。三个模块通常是分开训练，然后再组合起来使用。

![文生图模型通用框架流程图，展示文本编码器、生成模型与解码器的三步处理过程](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0004_00-01-39.jpg)

## 二、三个代表性模型如何套用同一框架 [02:07 - 04:24]

**Stable Diffusion** 的论文示意图同样包含 encoder、生成模型和 decoder：encoder 处理输入（输入不只有文字），生成模型内部使用 Diffusion Model，decoder 把 Diffusion Model 产生的中間产物——图片压缩后的版本——还原回原图。

![Stable Diffusion 潜在扩散模型架构图，包含像素空间、潜在空间及条件输入模块](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0005_00-02-19.jpg)

**DALL-E 系列**从早期开始也使用类似套路：先用文本编码器理解文字，再用生成模型产生图片的压缩版本。因为此时要生成的并不是完整图片，而是压缩版本，所以生成模型可以使用 Auto-Regressive 模型，也可以使用 Diffusion Model；最后再用 decoder 还原原图。

![DALL-E 系列模型架构图，展示文本编码器、先验模型与解码器及CLIP目标函数](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0006_00-02-50.jpg)

**Imagen** 同样先有好的文本编码器，再用影像生成模型从文字生成图片压缩后的版本。Imagen 生成出来的是人看得懂的小图，例如先生成 $64 \times 64$ 的小图，最终目标是 $1024 \times 1024$ 的大图；它的 decoder 也是一个 Diffusion Model，负责把小图再生成大图。

![Imagen模型流程图，展示从文本到高分辨率图像的级联扩散生成过程](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0008_00-03-38.jpg)

## 三、文本编码器是效果关键 [04:24 - 07:16]

文本编码器本身不需要重新发明，可以拿 GPT 当 encoder，更早也可以拿 BERT 当 encoder。Imagen 的论文中使用的文本编码器是 T5。

视频用 Imagen 的实验结果说明：文本编码器对生成结果影响非常大。实验比较了不同大小的文本编码器，用 FID 和 CLIP Score 衡量图片品质。FID 越小越好，CLIP Score 越大越好；图中越往右下角越好。可以看到，随着 encoder 越来越大，图片生成品质越来越高。

这也可以理解：对影像生成模型而言，如果没有额外的文本编码器，它读过的文字就只是训练图文对数据中的 caption，文字量仍然有限，很多奇奇怪怪的东西它并不知道。一个好的文本编码器可以帮助它处理在图文对资料中没有看过的新词汇。

相对而言，Diffusion Model 的大小似乎没有那么重要。视频中提到，这里的大小指的是 Diffusion Model 中 Noise Predictor 的大小；Imagen 论文尝试了不同大小的 Diffusion Model，发现增大它对结果的帮助比较有限。

![展示编码器大小和U-Net大小对CLIP Score与FID-10K影响的对比曲线图](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0009_00-04-57.jpg)

## 四、评估指标之一：FID [07:16 - 10:28]

影像生成的一个难题是：怎么评估模型生成得好不好。给定一段文字，通常没有标准答案；即使准备了标准答案，也不能简单地说生成结果和标准答案不一样就是错的。因此需要特别的评估方法。

FID 的做法是：先准备一个预训练好的 CNN 影像分类模型，把手上的图片——不管是机器生成的还是真实图片——都丢进这个 CNN，得到 latent representation。然后比较真实影像和生成影像这两组 representation：两组越接近，代表生成影像和真实影像越像；两组分得越远，代表越不像。

FID 在计算两组 representation 距离时，假设这两组 representation 都是 Gaussian Distribution，再计算两个高斯分布之间的 Fréchet distance。这个方法看起来有些粗糙，但结果与人类评估相当一致，所以至今仍是非常常用的指标。因为算的是两组分布之间的距离，所以 FID 越小越好。

FID 有一个问题：需要 sample 大量图片才能测量，不能只 sample 几张。视频中提到的 10K，就是指 sample 10K 张图片来量 FID。

![FID指标计算流程：图像经CNN和softmax提取特征，在特征空间中区分真实与生成图像分布](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0011_00-08-34.jpg)

![FID的高斯分布解释：将真实与生成图像的特征拟合为两个高斯分布，计算其Fréchet距离](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0012_00-08-54.jpg)

## 五、评估指标之二：CLIP Score [10:28 - 11:46]

CLIP 是 Contrastive Language-Image Pre-training 的缩写，用约 4 亿个图文对数据训练而成。CLIP 内部有一个 Image Encoder 和一个 Text Encoder：Text Encoder 读一段文字产生向量，Image Encoder 读一张图片产生向量。如果图片和文字是成对的，两个向量要越近越好；如果不是成对的，两个向量要越远越好。

CLIP Score 简单来说，就是把机器生成的图片丢进去，同时把当时要求机器生成图片的那段文字叙述也丢进去，看 CLIP 算出来的两个向量像不像。越像，分数越高，代表生成的图和输入文字越有对应关系。

## 六、解码器：不需要文本对的图像还原模块 [11:46 - 14:00]

训练中间的生成模型——例如 Diffusion Model，让它能根据文字 embedding 产生中间产物——需要影像和文字成对的数据。虽然今天可以收集到大量图文对，但没有跟文字成对的影像更多。Decoder 的好处是：它的训练不需要文字数据，可以只凭大量影像数据自动训练出来。

如果中间产物是一张比较小的图，Decoder 的训练很简单：把手上找得到的影像做 downsampling 变成小图，就得到成对数据，然后训练 Decoder 把小图变成大图。

如果中间产物是某种 Latent Representation，则需要训练一个 Autoencoder：Encoder 输入一张图片，变成 Latent Representation；Decoder 把 Latent Representation 还原成原图；并让输入和输出越接近越好。训练完成后，把 Decoder 拿出来使用，它就可以吃一个 Latent Representation 并还原成图片。

视频中提到：Imagen 使用“小图”当中間产物；Stable Diffusion 和 DALL-E 则使用 Latent Representation 当中間产物。

![展示中间产物为小图时，经Decoder解码生成完整猫图的流程示意](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0013_00-12-51.jpg)

![完整的Auto-encoder架构流程图，包含Encoder编码与Decoder解码闭环](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0015_00-13-31.jpg)

## 七、中间产物的形状：小图或潜在表示 [14:00 - 15:00]

更具体地说，假设输入图片是 $H \times W \times 3$，其中 $H$ 是高、$W$ 是宽，3 表示每个像素由 RGB 三个数字表示。

Latent Representation 通常可以写成 $h \times w \times c$。它可以看作一张小图，只是这张小图是人类看不懂的。这里的 $h$ 和 $w$ 是大 $H$、$W$ 做 downsampling 的结果，例如小 $h$ 可能是大 $H$ 除以 10，小 $w$ 可能是大 $W$ 除以 10。$c$ 代表 channel，也就是在这张小图上每一个位置用多少个数字来表示；如果 $c$ 设为 10，就代表每个位置用 10 个数字表示。

![定义中间产物为Latent Representation，展示其经Decoder解码的抽象流程](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0014_00-13-04.jpg)

## 八、生成模型：在潜在表示上做扩散 [15:00 - 17:20]

生成模型的作用，是吃文字的 representation，产生一个压缩后的中间产物。现在使用 Diffusion Model 时，和一般 Diffusion Model 最大的不同是：杂讯不再直接加在图片上，而是加在中间产物或 Latent Representation 上。

以 Latent Representation 当中間产物为例：先用 Encoder 吃一张图片，产生 Latent Representation；然后 sample 一个杂讯，这个杂讯的 dimension 和 Latent Representation 的 dimension 一样；把杂讯加到 Latent Representation 上，再 sample 杂讯、再加一点，反复进行，直到加入足够多杂讯后，Latent Representation 变成纯粹从杂讯中 sample 出来的样子。

接下来训练一个 Noise Predictor，这和一般 Diffusion Model 完全一样：输入是加入杂讯后的 representation，也需要输入现在是第几个 step，还需要文字作为输入。文字经过文本编码器理解后，其结果和加噪后的 Latent Representation、当前 step 一起丢进 Noise Predictor，希望它预测出杂讯。

![扩散模型前向加噪过程示意图，展示图像逐步添加噪声直至完全随机化的步骤](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0016_00-15-30.jpg)

![噪声预测器（Noise Predictor）的输入输出结构，包含文本提示、时间步和潜在特征作为输入](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0018_00-17-09.jpg)

## 九、生图过程与 Midjourney 的“模糊到清晰” [17:20 - 19:24]

真正生图时，先有一个纯粹从 Normal Distribution 中 sample 出来的 Latent Representation；它的大小像一张小图，但内容是从 Normal Distribution sample 出来的。然后把它和这段文字一起丢给 Denoise Module，Denoise Module 去掉一些杂讯；这个过程反复继续，通过一定次数的 Denoise 后，产生的结果够好，再丢给 Decoder 就可以生图。

视频还解释了 Midjourney 生图时为什么看起来是从模糊到清楚，而不是像电视白噪音一样越来越少的杂讯。原因是：它把扩散过程中每一次产生的 Latent Representation 都通过 Decoder 拿出来给人看。虽然那个东西是从 Gaussian Distribution sample 出来的，但经过 Decoder 后看起来就是一张比较模糊的图，所以中间产物看起来像是人看得出来是什么东西的图。中途有时本来产生某个物件，画到最后还会不见。

![单步去噪过程示意图：噪声网格经Denoise模块生成初步图像](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0019_00-17-49.jpg)

![多步迭代去噪及最终解码的完整流程图](/coursenotes/lee-diffusion-model/l02-stable-diffusion-dalle-imagen/kf_0020_00-18-08.jpg)

## 十、收束：最好的文生图模型基本同一套路 [19:24 - 19:47]

总结来说，Stable Diffusion 这类文字生影像的框架就是三个步骤：文本 Encoder、影像 Generation Model 产生中间产物、Decoder 做最后处理。视频最后指出，今天最好的影像生成模型，基本上都是这样的套路。

## 要点回顾

- 文生图通用框架包含三个组件：文本编码器、生成模型、解码器。
- 生成模型不直接生成完整大图，而是生成图片压缩后的中间产物。
- 中间产物可以是人看得懂的小图，也可以是人看不懂的 Latent Representation。
- Stable Diffusion、DALL-E、Imagen 都套用这套框架；Imagen 用小图，Stable Diffusion 和 DALL-E 用 Latent Representation。
- 文本编码器对生成品质影响很大；可选用 GPT、BERT、T5 等。
- Diffusion Model 的大小（Noise Predictor/U-Net 大小）对结果帮助相对有限。
- FID 用预训练 CNN 提取真实图和生成图的 representation，再假设两组分布为 Gaussian，计算 Fréchet distance；越小越好，且需要大量 sample。
- CLIP Score 用 CLIP 的图文向量相似度衡量生成图与输入文字是否对应；越大越好。
- Decoder 的训练不需要图文对，只需要大量影像；小图情形用 downsampling 造配对数据，Latent 情形用 Autoencoder 训练。
- 在 Latent Representation 上做扩散时，杂讯加在 latent 上，Noise Predictor 输入加噪 latent、当前 step 和文字信息。
- 生图时从 Normal Distribution sample latent，反复 Denoise，最后交给 Decoder。
- Midjourney 看起来“从模糊到清楚”，是因为中间每一步的 latent 都被 Decoder 解码后展示出来。

## 视频来源

https://www.youtube.com/watch?v=JbfcAaBT66U
