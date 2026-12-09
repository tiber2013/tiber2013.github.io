---
title: "第 2 讲 · 多模态模型CLIP深度讲解"
description: "RethinkFun 多模态大模型系列 中文图文笔记"
---

# RethinkFun-一次学懂多模态大模型系列教程 L02：多模态模型CLIP深度讲解

> **RethinkFun 多模态大模型系列 · L02** ｜ 20 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1pYmDYgEDW)

## 核心结论

传统图像分类模型受限于人工标注的固定类别集合，不仅标注成本高，而且极难迁移到未见过的新类别。OpenAI 提出的 CLIP（Contrastive Language-Image Pre-Training）通过收集 4 亿个自然语言图文对，采用双编码器对比学习框架将图像和文本映射到同一多模态向量空间，最大化匹配图文对的余弦相似度并拉远非匹配样本。得益于自然语言提供的丰富细节语义监督，CLIP 在无需下游微调的情况下即可通过 Prompt 实现零样本（Zero-Shot）任意类别分类，并在分布外数据集（如素描、渲染图、对抗样本）上展现出远超有监督 ResNet 的鲁棒性与跨模态检索能力。

## 研究动机与自监督学习启发 [00:00 - 05:25]

传统的视觉分类网络（如 ImageNet 1000 类、CIFAR-10、CIFAR-100）只能在预先定义好的固定类别集合内进行预测，这带来了两个核心痛点：第一，模型无法直接迁移到训练集之外的新类别；第二，人工按固定类别标注海量图像费时费力。因此，一个核心问题是：能否训练一个无需人工类别标注、且能预测任意类别的视觉模型？

![动机页，说明传统网络模型只能预测固定类别导致难以迁移的问题](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0002_00-00-20.jpg)

*传统视觉分类模型只能输出固定类别（如猫、狗、鹿），难以迁移到新类别*

自然语言处理（NLP）领域的发展为这一问题提供了直接启发。基于 Transformer 架构，NLP 演化出两条具有代表性的自监督预训练路线：

| 模型 | 核心架构 | 自监督预训练任务 | 下游任务迁移方式 | 局限/突破 |
|---|---|---|---|---|
| **BERT** | Transformer Encoder | 掩码语言模型（MLM）、下一句预测（NSP） | 仍需添加线性分类头并在下游任务微调 | 解决了数据标注问题，但未解决下游免微调迁移问题 |
| **GPT（如 GPT-3）** | Transformer Decoder | 自回归语言建模（根据前文预测下一个词） | 通过 **Prompt** 直接完成翻译、情感分析、命名实体识别等任务 | 同时解决了数据标注与下游免微调迁移问题 |

![启发页，对比BERT的掩码语言模型和GPT的自回归语言建模架构](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0003_00-01-00.jpg)

*BERT（自监督但下游需微调）与 GPT（自监督且通过 Prompt 自由迁移）架构对比*

从监督信号的信息量角度来看，杨立昆（Yann LeCun）著名的“蛋糕图”直观对比了三种学习范式：强化学习如同蛋糕顶部的樱桃，每个样本仅提供少量标量奖励信息；监督学习如同外层的糖霜，人工标签每个样本仅提供约 $10 \to 10,000\text{ bits}$ 的信息量；而自监督学习才是蛋糕本身（cake génoise），模型直接从真实输入本身学习，每个样本可提供数百万比特（$\text{Millions of bits per sample}$）的监督信号。

![杨立昆的蛋糕图：用蛋糕类比强化学习、监督学习和自监督学习的信息量差异](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0004_00-03-01.jpg)

*杨立昆（Yann LeCun）蛋糕图：强化学习、监督学习与自监督学习的信息量对比*

为了在视觉领域引入类似 GPT 的丰富监督信号，OpenAI 在训练 CLIP 时收集了 **4 亿（400M）个文本-图片对**（仅文本数据量就与训练 GPT-2 相当）。与传统分类标签（如单纯的“草地”或“房间”）相比，互联网上的真实图文配对包含极其细腻的场景、动作、状态与语义信息：

- 样例 1：传统标签仅标注“草地”，而真实配文为「湿漉漉的银杏洒满草坪，宣告着秋天的结束」。
- 样例 2：传统标签仅标注“房间”，而真实配文为「小猫，蜷缩在床上，享受着这份宁静。它眯着小眼睛，沐浴在阳光下，偶尔懒洋洋地伸个懒腰，仿佛在告诉我们，这就是猫生的巅峰时刻」。

![数据收集示例：展示4亿个文本-图片对的社交媒体图文配对样例](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0005_00-03-54.jpg)

*4 亿图文对示例：社交媒体真实文字描述比单一分类标签包含更丰富的语义监督信号*

这也直接对应了 CLIP 论文的标题——*Learning Transferable Visual Models From Natural Language Supervision*（利用自然语言的监督信号学习一个可迁移的视觉模型）。这里的“可迁移”指的是在下游任务中无需再训练模型，甚至不需要额外训练线性分类头。

![论文题目页：Learning Transferable Visual Models From Natural Language Supervision（CLIP论文）的标题、作者和摘要](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0006_00-05-11.jpg)

*CLIP 论文标题、作者列表及核心摘要*

## 训练任务设计与双编码器模型架构 [05:25 - 10:45]

### 从图像生成文本到图文对比配对

最初，OpenAI 尝试直接“根据图片生成文本”来利用自然语言监督，但很快发现训练速度极慢。原因在于图像到文本的映射高度一对多——同一张落叶图片，既可以描述为「湿漉漉的银杏洒满草坪，宣告着秋天的结束」，也可以描述为「路边的绿色草地上有很多黄色的叶子。」或「深秋的路边满是落叶。」，模型很难收敛到唯一正确的生成结果。于是作者将任务简化为**文本-图片配对（对比学习）**，训练难度显著降低、效率大幅提升。

![CLIP训练任务幻灯片：左侧展示根据图片生成文本的示例，右侧展示文本图片配对连线任务](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0007_00-06-03.jpg)

*训练任务演进：由难收敛的“根据图片生成文本”（左）转为高效的“文本图片配对”（右）*

### 双编码器对称架构

CLIP 采用简洁的双塔编码器结构：一个批次包含 $N$ 对匹配的图文样本，文本经由 `Text Encoder` 编码为文本向量 $T_1, T_2, \dots, T_N$，图像经由 `Image Encoder` 编码为图像向量 $I_1, I_2, \dots, I_N$；随后各自通过线性投影层映射到共同的多模态向量空间，计算两两之间的内积形成 $N \times N$ 相似度矩阵。训练目标是**拉近对角线上配对样本（$I_i \cdot T_i$）的距离，推远非对角线上不配对样本（$I_i \cdot T_j, i \neq j$）的距离**。

![CLIP模型训练架构图：文本编码器与图像编码器分别提取特征后计算图文相似度矩阵](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0008_00-06-43.jpg)

*CLIP 模型训练架构图：双编码器提取特征并在 $N \times N$ 相似度矩阵上对正样本对（蓝色对角线）做对齐*

### 图像编码器与文本编码器选型配置

只要能将图像和文本编码为向量，两个编码器均可灵活替换。论文对图像和文本编码器的设计与消融如下：

**1. 图像编码器（Image Encoder）**

- **ResNet 系列**：尝试了 `ResNet 50`、`ResNet 101`，以及按计算量扩展的 `ResNet 50x4`（4 倍于 ResNet-50 的计算代价）、`ResNet 50x16` 和 `ResNet 50x64`（训练耗时 `10656 V100 天`）。
- **Vision Transformer（ViT）系列**：尝试了 `ViT-B/32`、`ViT-B/16` 和 `ViT-L/14`（训练耗时 `3072 V100 天`）。其中 `B`（Base）和 `L`（Large）表示模型规模，`32 / 16 / 14` 表示 Patch 大小——Patch 越小，切分得到的序列越长、计算代价越高。
- **最终选型与缩放规律**：`ViT-L/14` 不仅算力消耗低于 `ResNet 50x64`，精度反而是所有模型中最高的，印证了在亿级大数据下 ViT 兼具更高效率与上限。作者还在 `ViT-L/14` 上使用 $336 \times 336$ 高分辨率图像额外训练了 1 个 epoch 进一步提点。此外实验表明，**同时增加模型深度、宽度和图像分辨率**，收益明显优于仅在单一维度堆砌计算量。

**2. 文本编码器（Text Encoder）**

- **结构与参数**：采用类似 GPT 的因果自回归 Transformer 结构（`63M` 参数、12 层、宽度 512、8 个注意力头、最大序列长度 76）。输入文本前后拼接 `[SOS]`（Start of Sentence）与 `[EOS]`（End of Sentence）并加上 Position Embedding；每个 Transformer Block 依次包含 `Masked Multi Self Attention`、残差连接与 `Layer Norm`、`Feed Forward`、残差连接与 `Layer Norm`。
- **句子向量提取**：由于使用了掩码自注意力，序列中每个 Token 只能看到前面的 Token，只有末尾的 `[EOS]` Token 能汇总整句话的全局语义，因此取最后一层 `[EOS]` 位置的输出作为整句表征。
- **规模影响**：实验发现文本编码器大小对 CLIP 整体性能影响不大，因此固定在 63M 规模。

![CLIP模型训练细节幻灯片：左侧列出图像编码器候选模型（最终选ViT-L/14），右侧展示文本编码器Transformer结构及参数配置](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0009_00-07-23.jpg)

*CLIP 模型训练细节：图像编码器候选对比（最终选定 ViT-L/14）与 63M 参数因果文本编码器结构*

### 大规模无预训练设定

- **训练规模**：在 4 亿图文对上共训练 32 个 epoch，Batch Size 高达 `32768`。
- **从零训练与极简增强**：得益于 4 亿图文对的数据规模，图像编码器和文本编码器**均未做任何预训练**，直接从随机初始化开始训练；图像唯一使用的数据增强仅是**随机裁剪（Random Crop）**。
- **计算量与误差关系**：随着视觉编码器计算量（GFLOPs：从 `RN50` 的 6.1 扩展到 `RN50x64` 的 265.9）增大，CLIP 的模型误差率呈稳定的对数线性下降趋势。

![模型训练误差与计算量关系图及无预训练设置说明](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0010_00-10-05.jpg)

*视觉编码器计算量（Model GFLOPs）与错误率关系曲线及大规模无预训练配置*

## 训练算法与伪代码解析 [10:45 - 13:15]

CLIP 的核心训练逻辑非常精炼，以下为视频中展示的完整伪代码：

```python
# image_encoder - ResNet or Vision Transformer
# text_encoder  - CBOW or Text Transformer
# I[n, h, w, c] - minibatch of aligned images
# T[n, l]       - minibatch of aligned texts
# W_i[d_i, d_e] - learned proj of image to embed
# W_t[d_t, d_e] - learned proj of text to embed
# t             - learned temperature parameter

# extract feature representations of each modality
I_f = image_encoder(I) #[n, d_i]
T_f = text_encoder(T)  #[n, d_t]

# joint multimodal embedding [n, d_e]
I_e = l2_normalize(np.dot(I_f, W_i), axis=1)
T_e = l2_normalize(np.dot(T_f, W_t), axis=1)

# scaled pairwise cosine similarities [n, n]
logits = np.dot(I_e, T_e.T) * np.exp(t)

# symmetric loss function
labels = np.arange(n)
loss_i = cross_entropy_loss(logits, labels, axis=0)
loss_t = cross_entropy_loss(logits, labels, axis=1)
loss   = (loss_i + loss_t)/2
```

![模型训练伪代码及多模态特征提取与相似度计算流程图](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0011_00-10-45.jpg)

*CLIP 训练伪代码及多模态特征提取、投影归一化与对称相似度矩阵计算流程*

关键实现细节拆解如下：

1. **特征提取与线性投射**：图像 $I$ 与文本 $T$ 分别经各自编码器得到原始特征 $I_f \in \mathbb{R}^{n \times d_i}$ 和 $T_f \in \mathbb{R}^{n \times d_t}$，再通过可学习的线性投射矩阵 $W_i \in \mathbb{R}^{d_i \times d_e}$、$W_t \in \mathbb{R}^{d_t \times d_e}$ 映射到同一 $d_e$ 维空间，并沿特征维执行 $L_2$ 归一化得到单位向量 $I_e$ 与 $T_e$：
   $$I_e = \text{l2\_normalize}(I_f W_i),\qquad T_e = \text{l2\_normalize}(T_f W_t)$$
2. **余弦相似度与可学习温度系数**：完成 $L_2$ 归一化后，矩阵乘法 $I_e T_e^\top$ 即直接给出批次内任意图文对的两两余弦相似度矩阵（形状为 $n \times n$）。常规对比学习中通常将 logits 除以一个大于 0 的超参数温度系数 $\tau$ 来调节 Softmax 分布的陡峭程度——温度越高分布越平滑，温度越低分布越陡峭（区分度越尖锐）。CLIP 将温度参数 $t$ 直接设为**可学习参数**，并通过 $\exp(t)$ 保证缩放系数恒为正数：
   $$\text{logits} = (I_e T_e^\top) \cdot \exp(t)$$
3. **对称交叉熵损失（Symmetric Loss）**：由于批次内第 $k$ 张图片与第 $k$ 条文本互为正样本，真实标签恰好位于矩阵主对角线上（即 `labels = np.arange(n)`）。损失函数分别沿行维度（`axis=0`）和列维度（`axis=1`）计算图像到文本、文本到图像的交叉熵损失，最后取二者平均值：
   $$\mathcal{L} = \frac{\mathcal{L}_i + \mathcal{L}_t}{2}$$

## 零样本推理与 Prompt 工程 [13:15 - 15:22]

### 零样本（Zero-Shot）分类流程

训练完成后，CLIP 无需在下游数据集上更新任何参数即可进行分类推理，以 ImageNet 的 1000 个类别为例：

1. **用类别文本构建分类器权重**：将 1000 个类别名称分别填入句子模板（如 `A photo of a {object}.`），生成 1000 条描述语句（例如 `A photo of a dog.`），通过 `Text Encoder` 与线性映射层得到 1000 个类别文本向量 $T_1, T_2, \dots, T_N$。
2. **图像特征匹配预测**：对待预测图片经 `Image Encoder` 与线性映射层得到图像向量 $I_1$，计算其与所有类别文本向量的余弦相似度 $I_1 \cdot T_k$，相似度最大的类别（例如图中高亮的 $I_1 \cdot T_3$ 对应 `A photo of a dog.`）即为最终预测结果。

![模型推理阶段零样本预测流程图](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0012_00-13-26.jpg)

*CLIP 推理阶段零样本预测流程：将标签文本编码为分类器向量，再与待测图像向量比对相似度*

### Prompt Engineering 与 Prompt Ensembling

之所以要把孤立的类别单词嵌入到完整句子中再编码，是因为 CLIP 预训练阶段见到的都是完整自然语言句子而非单个词标签，且单个名词可能存在多义性或缺少场景上下文：

- **Prompt Engineering（提示词工程）**：仅将单个类别词改写为 `A photo of a {label}.`，即可使 ImageNet Zero-Shot 精度提升 **1.3%**；针对特定领域数据集还可进一步注入上下文，例如在宠物数据集上使用 `A photo of a {label}, a type of pet.`，进一步提升分类准确率。
- **Prompt Ensembling（提示词集成）**：为同一个类别构建多条不同描述角度的 Prompt 模板（例如 `A photo of a big {label}`、`A photo of a small {label}`、`A black white photo of a {label}`、`A blurry white photo of a {label}` 等），分别生成文本向量并与图像计算相似度后取均值（相当于对多模板特征做集成）。
- **收益对比**：如右侧精度-计算量曲线所示，相比直接输入无上下文类别名（Contextless class names, Li et al. 2017），联合使用 Prompt Engineering 与 Ensembling 在同等模型上可带来约 **5 个百分点（5 point improvement）**的精度提升，或等效实现 **4 倍计算效率提升（4X efficiency gain）**。

![Prompt Engineering与Ensembling的提示词模板及模型效率对比图](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0013_00-14-27.jpg)

*Prompt Engineering 与 Prompt Ensembling 的模板设计及相比无上下文类别名的精度与效率提升*

## 实验评估与分布外泛化能力 [15:22 - 17:38]

### Zero-Shot、Few-Shot 与 Linear Probe 对比

论文在 27 个下游数据集上系统对比了 CLIP 与经典监督/自监督视觉模型：

1. **Zero-Shot CLIP vs. ResNet-50 Linear Probe**：ResNet-50 在 ImageNet 预训练后冻结主干、并在目标数据集上微调一个线性分类头；而 Zero-Shot CLIP 完全不接触下游训练样本，仅通过 Prompt 预测。尽管比较条件对 ResNet-50 更有利，Zero-Shot CLIP 仍在**绝大多数数据集**上领先（例如 StanfordCars +28.9%、Country211 +23.2%、Food101 +22.5%、Kinetics700 +14.5%、SST2 +12.4%、ImageNet +1.9%），仅在少数细粒度/卫星遥感/计数/特定专业数据集（如 EuroSAT -37.1%、KITTI Distance -34.0%、CLEVRCounts -18.2% 等）上低于有监督微调。
2. **Few-Shot 对比**：若对 CLIP 的图像编码器同样加上线性分类头，在每类仅给 1、2、4、8、16 个样本的少样本微调设置下，Linear Probe CLIP 全面领先 BiT-M（ImageNet-21K）、SimCLRv2 与 ResNet-50；值得注意的是，仅用 CLIP 图像编码器做 4-shot 分类头微调的效果依然不如直接使用 Prompt 进行 Zero-Shot 预测。
3. **全量数据 Linear Probe**：使用下游全部数据微调线性分类头时，在 27 个数据集的平均得分与前向计算量（GFLOPs/image）权衡上，CLIP-ViT（尤其是 `ViT-L/14@336px` 达到约 85%）和 CLIP-ResNet 全面领先 EfficientNet-NoisyStudent、BiT-M、ViT (ImageNet-21k)、SimCLRv2、BYOL、MoCo 等所有基准模型。

![CLIP模型实验效果：Zero-Shot与Linear Probe对比及多数据集性能图表](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0014_00-15-27.jpg)

*CLIP 实验效果：Zero-Shot 对比 ResNet-50 Linear Probe（左）、少样本学习对比（中）及 27 个数据集全量 Linear Probe 效率曲线（右）*

### 分布外（Out-of-Distribution）鲁棒性

在 ImageNet 上准确率同为 **76.2%** 的有监督 `ResNet101` 与 `Zero-Shot CLIP`，迁移到同一类别（以“香蕉”为例）的不同风格或分布变体数据集时表现截然不同：

| 数据集变体 | 数据特征示例 | ImageNet ResNet-101 | Zero-Shot CLIP | 精度差值（$\Delta\text{ Score}$） |
|---|---|---|---|---|
| **ImageNet** | 标准自然图像 | 76.2 | 76.2 | 0% |
| **ImageNetV2** | 同分布新采样测试集 | 64.3 | 70.1 | **+5.8%** |
| **ImageNet-R** | 卡通、雕塑、艺术渲染图 | 37.7 | 88.9 | **+51.2%** |
| **ObjectNet** | 非典型视角、背景与摆放 | 32.6 | 72.3 | **+39.7%** |
| **ImageNet Sketch** | 黑白素描、简笔画 | 25.2 | 60.2 | **+35.0%** |
| **ImageNet-A** | 自然对抗样本（难例） | 2.7 | 77.1 | **+74.4%** |

![实验效果：不同数据集变体上的Zero-Shot CLIP与ResNet101性能对比](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0015_00-17-08.jpg)

*不同分布变体数据集上的鲁棒性对比：Zero-Shot CLIP 在渲染图、素描与自然对抗样本上大幅领先 ResNet-101*

ResNet-101 在脱离原分布后性能急剧坍塌（在 ImageNet-A 上仅剩 2.7%），而 Zero-Shot CLIP 依然极其稳健。根本原因在于：有监督分类网络往往只学会了拟合数据集里的表面统计“捷径”，而 CLIP 通过海量自然语言监督真正理解了“香蕉”的形状、大小、颜色与结构等本质语义特征。

## 对比学习核心原理、优势与语义检索应用 [17:38 - 20:09]

### 对比学习核心要点

CLIP 成功的关键方法论底座是**对比学习（Contrastive Learning）**，其核心要素包括：

- **无监督与代理任务**：无需预先定义离散类别，而是通过构造代理任务（在 CLIP 中即“配对图文为正样本、非配对图文为负样本”）来学习样本特征表示。
- **Anchor / Positive / Negative 样本组织**：拉近锚点（Anchor）与正样本（Positive）的特征距离，推远锚点与负样本（Negative）的特征距离。
- **编码器与损失函数**：训练产出的核心模型是特征编码器（Encoder），通常采用 **InfoNCE** 作为对比损失函数（CLIP 中的双向对称交叉熵本质即 InfoNCE 形式）。

### CLIP 带来的三大优势

1. **丰富的语义监督与更强泛化**：利用自然语言作为监督信号，促使视觉模型学到大量细节语义特征，真正理解图像内容。
2. **打通图像与文本双模态**：在同一嵌入空间对齐视觉与语言，既可以“以图搜文”，也可以“以文搜图”。
3. **摆脱固定标签束缚**：创新地通过 Prompt 完成分类与查询，无需预设固定类别即可识别任意新概念。

### 跨模态语义检索实战示例

在实际视频或监控检索场景中，可以先用 CLIP 将视频关键帧统一编码为图像向量库；查询时只需将任意自然语言描述编码为文本向量，即可检索出最匹配的画面，彻底摆脱传统目标检测/分类模型的固定标签限制：

- 查询 `A bicyclist with a blue shirt` $\to$ 精准召回穿着蓝色上衣骑自行车的监控画面。
- 查询 `A truck with the text "JCN"` $\to$ 精准召回车身印有 `"JCN"` 字样的卡车画面。
- 查询 `A white BMW car` $\to$ 精准召回白色宝马轿车画面。

![通过自然语言查询交通监控图像的应用示例](/coursenotes/rethinkfun-multimodal-llms/l02-clip/kf_0018_00-19-14.jpg)

*CLIP 跨模态语义检索应用示例：直接通过自然语言短语检索交通监控中的目标画面*

## 要点回顾

- **核心痛点与灵感**：传统视觉分类受限于固定类别与高昂标注成本；CLIP 借鉴 GPT 的自监督 + Prompt 范式，用 4 亿互联网自然语言图文对代替人工类别标签。
- **双编码器对比架构**：放弃一对多且难训练的“看图写话”生成式任务，采用图像编码器（最终优选 `ViT-L/14@336px`）与 63M 因果文本编码器（取 `[EOS]` 表征），在共享空间用对称交叉熵损失对齐 $N \times N$ 图文相似度矩阵对角线。
- **无预训练与简洁实现**：依托 4 亿数据量与 `32768` 超大 Batch Size，双编码器从零随机初始化训练且图像仅做随机裁剪；使用 $L_2$ 归一化点积与可学习温度系数 $\exp(t)$ 缩放余弦相似度。
- **Prompt 零样本推理**：将类别嵌入句子模板（如 `A photo of a {label}.`）编码为分类器权重，配合 Prompt Ensembling 可带来约 5 个百分点提升或 4 倍计算效率增益。
- **强泛化与跨模态能力**：Zero-Shot CLIP 在多数任务上超越微调分类头的 ResNet-50（且优于 4-shot 微调），在 ImageNet-R/Sketch/A 等分布外数据集上大幅领先 ResNet-101，并天然支持“以文搜图”等开放语义检索应用。

## 视频来源

https://www.bilibili.com/video/BV1pYmDYgEDW
