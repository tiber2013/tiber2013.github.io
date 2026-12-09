---
title: "第 6 讲 · 生成式 AI：Diffusion Model 原理剖析 (4/4) 笔记"
description: "李宏毅《生成式 AI：Diffusion Model》 中文图文笔记"
---

# 生成式 AI：Diffusion Model 原理剖析 (4/4) 笔记

> **李宏毅《生成式 AI：Diffusion Model》 · L06** ｜ 18 分钟 ｜ [原视频](https://www.youtube.com/watch?v=67_M2qP5ssY)

## 核心结论

这集从「采样时为什么还要加噪声、不直接取均值」这个问题出发，用语言模型采样和语音合成中测试时加 dropout 的经验作为旁证，说明生成任务中概率最大的输出未必最好。Diffusion Model 可以看作把「一次到位」的非自回归生成改成「N 次到位」，每次去噪类似自回归的一步，因此采样时保留随机性很重要。文字是离散的，不能直接加高斯噪声，常见解法是在 latent/embedding 上加噪，或改用 mask 等非高斯扩散过程。Mask-Predict、MVTM/MaskGIT 则用迭代 mask 与并行解码，以较少步数取得接近自回归的质量，体现的是同一思路：把自回归的分步生成优势引入非自回归模型。

## 一、采样时为什么要加噪声，而不是直接取均值 [00:00 - 01:04]

DDPM 式采样从 $x_T\sim\mathcal N(0,I)$ 开始，循环 $t=T,\ldots,1$：每一步用模型预测的噪声 $\epsilon_\theta(x_t,t)$ 算出高斯均值，再采样噪声 $z\sim\mathcal N(0,I)$，最后一步 $z=0$。采样公式可写成：

$$
x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)+\sigma_t z
$$

视频的问题是：既然模型输出的是高斯分布，为什么不直接取均值，也就是取概率密度最大的输出？作者说自己在资料里没有找到非常好的答案，下面只是猜测。这个「为什么最后还要多加一个 noise」的问题，是整集讨论的起点。

![扩散模型采样算法伪代码及去噪流程示意图，探讨为何不直接取均值](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0001_00-00-00.jpg)

## 二、语言模型的旁证：概率最大的输出未必最好 [01:04 - 04:03]

作者先类比语言模型：生成文句时为什么要 sample，而不是每一步都取概率最大的词？有人会说采样能让同一个问题每次答案不同、有随机性；但很多应用其实希望模型输出固定。那为什么不能固定取概率最大的句子？

论文 *The Curious Case of Neural Text Degeneration* 在 GPT-2 上发现：如果每一步都取概率最大的词，输出会不断重复，出现跳针式重复，概率上也会出现异常。例子中模型反复说 “Stay on the earth”。而人类写出的文章，用语言模型计算每个词的概率时，并不是每一步都选概率最大的词。最大概率的词往往最经典、最常出现，但也最无聊，容易反复出现同样内容。

所以，概率最大的输出未必是最好的生成结果。采样可能说出一些奇怪的话，但相比于不断重复的跳针结果，采样往往更好。

![文本生成中采样机制的图解，展示逐词概率分布及贪心策略的局限性](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0002_00-01-11.jpg)

![引用论文《The Curious Case of Neural Text Degeneration》对比Beam Search与Pure Sampling的生成结果](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0003_00-02-04.jpg)

![Beam Search与人类文本概率对比图及生成文本示例，展示Beam Search的重复性缺陷](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0004_00-02-40.jpg)

## 三、语音合成的旁证：测试时加 dropout 反而更好 [04:03 - 06:14]

语音合成也有类似观察。视频提到早期用这类模型做 TTS，很长一段时间都做不起来；后来一位 Google 的研究者提示：要让这种语音合成模型合出好声音，在 inference 时要加 dropout，以 0.5 的概率引入输出变化。这和一般「训练时加 dropout、测试时不加」的直觉相反。

视频播放了有加 dropout 和没加 dropout 的对比音频，例子是 “To be or not to be, that is a question”。有加 dropout 的版本是比较早期的结果，音质有限；没加 dropout 的版本会出现异常突出的声音，类似取最大概率时不断跳针。这个例子说明：在 testing/inference 时保留一点随机性，可能反而改善生成结果。

## 四、Diffusion 是自回归与非自回归的折中 [06:14 - 07:52]

视频回到 Diffusion Model 本身：Diffusion Model 可以看作 Autoregressive Model 与 Non-Autoregressive Model 综合妥协的结果。Non-Autoregressive 是一次到位，Diffusion 把它改成分次到位；每一次 denoise，就好像自回归里的一个 step。既然做自回归时每一步加一点噪声、加一点随机性结果会更好，那么做 denoise 时也许同样应该加一点随机性。

视频展示了一个验证实验：如果按论文设置 $\sigma_t$，可以生成正常的图；如果把 $\sigma$ 设为 0，也就是采样时直接取均值，就生成不出图来，只会得到一张颜色单一的图。这说明采样时加的噪声不是可有可无的。

另外，训练时并不是一次一次加噪声，而是一步到位加到 $x_T$，采样时再从 $x_T$ 逐步 denoise；这部分前几集已经讲过。

![扩散模型作为自回归过程的迭代去噪流程图，展示从噪声到清晰猫图像的逐步生成](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0005_00-06-31.jpg)

![DDPM采样算法伪代码及高斯均值与采样的关系示意图，探讨为何不直接取均值](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0006_00-07-07.jpg)

## 五、Diffusion 用于语音：WaveGrad [07:52 - 08:42]

Diffusion Model 不只用在影像上，也可以用在语音上。影像的 input 是 2D 的，语音则变成 1D：从一个完全高斯的采样噪声开始，一步一步 denoise，最后变成一段语音信号。

视频提到一个知名方法是 WaveGrad，基本上和 DDPM 非常像，差别只是把 2D 的 noise 换成 1D 的 noise，所以原理上没有太多新东西。

![WaveGrad语音扩散模型的去噪与加噪过程示意图，展示从噪声到清晰波形的演变及概率公式](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0008_00-07-52.jpg)

## 六、Diffusion 用于文字：离散性带来的困难与两类解法 [08:42 - 11:10]

把 Diffusion Model 用在文字上就麻烦得多，至少不能直接把 DDPM 套上去。原因是文字是 discrete 的：你可以对一张图或一段语音一直加高斯噪声，最后变成看不出原样的纯噪声；但没办法把一个离散 token 一直加噪声，让它变成「完全是高斯噪声、看不出原来是什么」的状态。

视频提到两类大方向。第一类是不把噪声加在文字上，而是加在 word embedding / latent space 上。Diffusion-LM 是 unconditioned 的，直接从 $x_T$ 生成 $x_0$，也就是从高斯噪声生成 word embedding，再想办法把 embedding 解码回文字，例如看生成的 embedding 跟哪些词的 embedding 最像。DiffuSeq 则是 sequence-to-sequence，在 latent representation 上做 diffusion，最后再 rounding 回文字。

第二类是换一种 diffusion process：既然高斯噪声不能加在离散文字上，就用其他种类的噪声。例如让 noise distribution 全部是 mask，$x_T$ 全是 mask 的句子，然后模型慢慢把有 mask 的地方补回来。

![文本扩散模型面临的挑战：直接对离散文本添加噪声的示意图](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0009_00-09-11.jpg)

![Diffusion-LM模型架构图，展示在潜在空间进行去噪及利用分类器引导生成句子的过程](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0010_00-09-47.jpg)

![DiffuSeq模型架构图，展示文本扩散模型在潜在空间添加噪声的前向与逆向过程及舍入映射机制](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0011_00-10-22.jpg)

## 七、Mask-Predict：用迭代掩码弥补非自回归的一次到位 [11:10 - 13:56]

非自回归 decoder 一次到位：输入一串 mask，它把所有 mask 通通变成文字。问题是，如果同样输入可以有不同的答案，例如「请问李宏毅的职业是什么？」可以回答「演员」或「老师」，非自回归模型无法决定到底选哪个，导致第一个字、第二个字的多个候选概率都很大，最后 sample 出来的结果就不好。

Mask-Predict 的做法是：第一次生成结果不够好，就再做第二次；把 sample 结果里概率比较低的部分用 mask 盖住，重新生成。因为原句已经给定，mask 的位置比较有可能直接补进正确的词，从而解决非自回归模型不确定的问题。

视频总结：只做一次非自回归，结果差；但在另一个方向上做自回归式的迭代，可以缓解非自回归的劣势。

![Mask-Predict模型架构示意图，展示Encoder处理输入问题及Decoder通过概率分布预测缺失token的过程](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0014_00-11-51.jpg)

## 八、MVTM / MaskGIT：图像上的掩码迭代并行解码 [13:56 - 17:23]

同样的思路也用在影像上。MVTM（Masked Visual Token Modeling）先训练 tokenizer / VQ autoencoder，把一张图片变成一堆离散 code，再把这些 code 还原成图片；之后的生成操作都在这些 code 上进行。训练时，把图片 code 的一些位置盖住，换成 mask token，再训练模型把被 mask 的地方补回来。

Inference 时，一开始整张图全部都是 mask，把它丢到 decoder 里产生结果；然后把信心分数比较低的部分重新 mask，再重新生成，反复迭代，图片就会越来越清晰。这里要注意有两个 decoder：一个用来产生 discrete token，另一个从 discrete token 产生 image，不要混淆。

与 Autoregressive Model 相比：自回归是一个一个 token 生成，要花很长时间才能把图生成出来；这种 mask 迭代方法一次产生一堆 token，只需较少的 iteration，就能达到跟自回归模型一样好的结果。图中也对比了 MaskGIT 的调度式并行解码（$t=0$ 到 $t=7$）与自回归 Transformer 的顺序解码（$t=0$ 到 $t=255$）。

![视觉Mask-Predict模型（MVTM）架构图，展示图像Token化、双向Transformer预测及重建流程](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0015_00-13-56.jpg)

![MaskGIT调度式并行解码的初始状态，展示t=0到t=7的去噪图像序列及token网格](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0016_00-14-57.jpg)

![MaskGIT迭代解码循环流程图，展示多轮Decoder调用逐步填充token网格的过程](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0018_00-15-25.jpg)

![MaskGIT 调度并行解码与自回归 Transformer 顺序解码的图像生成过程对比图](/coursenotes/lee-diffusion-model/l06-diffusion-math-4/kf_0019_00-16-11.jpg)

## 九、结论：关键可能不在「Diffusion」这个名字 [17:23 - 17:47]

视频最后提到，近期有图像生成论文号称比 Diffusion Model 做得更好，但其实用的是 mask modeling 方法，并没有用 Diffusion Model。由此看，有没有用 Diffusion Model 可能没有那么重要；关键是像 Diffusion 一样，把自回归式逐步生成的优势引入非自回归模型。这也可能是这类方法成功的关键。

## 要点回顾

- 采样公式中的 $\sigma_t z$ 不是可有可无；直接取均值/最大概率，在生成任务中常导致重复、退化。
- 语言模型的旁证：GPT-2 上贪心/Beam Search 式取最大概率会不断重复；人类文本并不总是选最大概率词。
- 语音合成的旁证：inference 时加 dropout 引入输出变化，反而能改善 TTS 结果。
- Diffusion 把「一次到位」改为「N 次到位」，每次去噪像自回归的一步，因此采样时应保留噪声。
- 文字 diffusion 的两条路：在 latent/embedding 上加高斯噪声，或改用 mask 等非高斯扩散过程。
- Mask-Predict：把低置信度位置重新 mask，迭代生成，缓解非自回归的一次到位问题。
- MVTM/MaskGIT：图像 token 化 + 随机 mask + 迭代并行解码，用较少步数接近自回归质量。
- 核心思想：把自回归的分步生成优势引入非自回归模型，可能比「是否叫 Diffusion」更关键。

## 视频来源

https://www.youtube.com/watch?v=67_M2qP5ssY
