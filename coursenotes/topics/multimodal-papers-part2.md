---
title: "多模态论文串讲·下【论文精读·49】"
description: "多模态论文串讲·下【论文精读·49】 — 专题视频中文图文笔记"
---

# 多模态论文串讲·下【论文精读·49】

> **专题视频笔记** ｜ 跟李沐读论文 ｜ 63 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1fA411Z772)

## 核心结论

本讲延续上一讲的 Encoder-only 多模态表征学习，系统剖析兼顾**理解（Understanding）与生成（Generation）**的新一代 Encoder-Decoder / 混合架构工作，核心围绕 **BLIP → CoCa → BEiT-3** 展开，并延伸到开源数据清洗生态（Pokemon 微调、LAION-COCO）与更前沿的通用多模态方向（FLIP、Language-as-Interface 与 Generalist Model）。**BLIP** 将多模态模型拓展为支持生成任务的 MED 架构，并通过 **CapFilt（Captioner + Filter）** 自举清洗网络噪声数据，使合成图文数据成为业界广泛使用的通用工具；**CoCa** 基于类似 ALBEF 的双支结构将文本端统一为 Causal Text Decoder，用 Contrastive + Captioning 两个损失在一次前向传播内实现高效训练，并在 2.1B 参数与数十亿数据规模下刷榜多任务；**BEiT-3** 则把图像视为“外语（Imglish）”，仅用 **Multiway Transformer + 单一掩码数据建模（Mask-then-Predict）** 在全公开数据集上完成了视觉与视觉-语言的大一统（Big Convergence）。

---

## 一、BLIP：统一理解与生成，以及 CapFilt 数据自举 [00:00 - 32:53]

**BLIP**（*Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*，Salesforce Research）由 ALBEF 原班人马打造，其题目中的 **Unified** 与 **Bootstrapping** 正好对应论文的两大核心贡献。

![BLIP论文首页，包含标题、作者信息及Figure 1数据清洗示意图](/coursenotes/topics/multimodal-papers-part2/kf_0001_00-00-00.jpg)

### 1.1 研究动机：模型割裂与噪声网络数据

![论文Introduction部分，阐述现有方法的模型与数据视角局限性](/coursenotes/topics/multimodal-papers-part2/kf_0002_00-02-07.jpg)

1. **模型视角**：以往工作要么是 Encoder-only（如 CLIP、ALBEF），难以直接做文本生成任务（如 Image Captioning）；要么是传统 Encoder-Decoder（如 SimVLM），但缺乏统一结构，不便直接用于高效检索或图像-文本匹配理解任务。
2. **数据视角**：虽然靠扩大爬取数据规模能弥补一部分 `alt-text` 噪声（网页文本往往为搜索引擎堆砌地名/店名关键词而非描述画面，如蛋糕图片配文 `"blue sky bakery in sunset park"`），但这仍是**次优（Suboptimal）**监督信号。

### 1.2 MED 模型架构：参数共享的三分支统一框架

![BLIP预训练模型架构图，展示ITC、ITM和LM三个分支的编码器结构及手写笔记对比](/coursenotes/topics/multimodal-papers-part2/kf_0003_00-05-26.jpg)

结合 ALBEF 的双编码理念与 VLMo 的参数共享思想，BLIP 提出 **Multimodal Mixture of Encoder-Decoder（MED）** 架构。整体包含 1 个标准 $N$ 层 ViT 图像编码器，以及**高度共享参数**的 3 个文本功能分支（仅在对应层结构上做最小切换）：

![BLIP预训练模型架构图，展示Image Encoder、Text Encoder及ITC/ITM/LM三个目标分支的注意力机制结构](/coursenotes/topics/multimodal-papers-part2/kf_0004_00-14-49.jpg)

1. **Image-grounded Text Encoder（用于 ITC）**：即不含 Cross-Attention 的纯文本编码器（`Bi Self-Att + FFN`），取 `[CLS]` 特征与图像特征计算 **ITC 对比损失**（同样沿用 ALBEF 的动量模型蒸馏）。
2. **Image-grounded Text Encoder（用于 ITM）**：在 `Bi Self-Att`（双向自注意力）与 `FFN` 之间激活 `Cross Attention` 接入图像特征，输入前缀 `[Encode]`，计算 **ITM 二分类匹配损失**（同样基于 ITC 相似度做 Hard Negative Mining）。
3. **Image-grounded Text Decoder（用于 LM）**：将双向自注意力替换为 **Causal Self-Attention（因果自注意力）**，但**完全共享相同的 Cross-Attention 与 FFN 权重**，输入前缀 `[Decode]`，采用 **Language Modeling（LM）自回归损失**根据图像生成描述文本（不同于只做填空的 MLM，更适配生成任务）。

> **训练代价**：与 ALBEF/VLMo 类似，计算上述三个目标时图像编码器虽只需前向 1 次，但文本端需要针对不同分支和输入做 **3 次前向传播**，计算成本依然较高。

### 1.3 CapFilt：用 Captioner 与 Filter 自举清洗数据集

![BLIP学习框架图，展示CapFilter模块如何通过Captioner生成合成文本和Filter过滤噪声数据来增强数据集](/coursenotes/topics/multimodal-papers-part2/kf_0005_00-16-56.jpg)

为了清洗海量网页爬取图文对 $(I_w, T_w)$（如 CC12M/LAION），BLIP 设计了三阶段 **Dataset Bootstrapping（CapFilt）** 流程：
1. **Stage 1（初始预训练）**：在原始含噪网络数据 $(I_w, T_w)$ 与少量人工精标数据 $(I_h, T_h)$（如 COCO）上预训练一个基础 MED 模型。
2. **Stage 2（微调生成与过滤模块）**：从同一个预训练 MED 初始化两个专用工具，并分别在干净的 COCO 数据集 $(I_h, T_h)$ 上快速微调：
   - **Filter（过滤器）**：取图像编码器 + ITC/ITM 文本分支，计算图文匹配分数，剔除不匹配的网页文本，将噪声 $T_w$ 筛为更干净的保留子集；
   - **Captioner（描述生成器）**：取图像编码器 + LM 解码器，直接为网页图片 $I_w$ 重新生成合成描述文本 $T_s$；随后同样经过 Filter 过滤掉生成质量差、语义跑偏的合成句。
3. **Stage 3（重训更强模型）**：把过滤后的原网页数据、过滤后的合成数据 $(I_w, T_s)$ 与人工数据 $(I_h, T_h)$ 合并成更干净、更大规模的新数据集 $D$，重新从头预训练一个全新的 BLIP 模型。

![BLIP论文Table 1：不同预训练数据集与视觉骨干在检索和描述任务上的性能对比表，以及Figure 4的文本过滤示例](/coursenotes/topics/multimodal-papers-part2/kf_0006_00-22-40.jpg)

从 **Table 1** 消融实验（14M 与 129M 数据集、ViT-B/16 与 ViT-L/16）中可以得出两个重要洞察：
- 单独使用 **Filter（F）** 或 **Captioner（C）** 均能带来稳定提升，且 **Captioner 带来的数据多样性对大模型尤其显著**；**C + F 同时启用效果最佳**。
- **解耦复用的通用性**：数据生成（Stage 2）与最终模型训练（Stage 3）相互独立，可以用更大的 **ViT-L** 充当 CapFilt 来生成高质量合成数据，再反哺小模型（ViT-B）或其他任意多模态框架训练。

### 1.4 社区生态应用：Pokemon 微调与 LAION-COCO 600M

BLIP 的 Captioner 迅速成为了开源社区的“数据生成基础设施”：

![Lambda Labs博客文章《How To Fine Tune Stable Diffusion》的标题页及宝可梦风格生成示例图](/coursenotes/topics/multimodal-papers-part2/kf_0007_00-26-24.jpg)

![Lambda Labs博客中关于数据集准备的部分，展示了使用BLIP生成描述并加载HuggingFace数据集的代码片段](/coursenotes/topics/multimodal-papers-part2/kf_0008_00-27-07.jpg)

- **Stable Diffusion 微调实战（Lambda Labs Text-to-Pokemon）**：手头只有宝可梦图片而缺少配对文本时，无需在宝可梦领域微调，直接调用 BLIP 生成高度贴切的描述（如 `"a drawing of a green pokemon with red eyes"`），整理为 `lambdalabs/pokemon-blip-captions` 数据集后即可微调 Stable Diffusion 生成风格统一的宝可梦图像。

![LAION COCO项目主页，展示6亿合成描述数据集的介绍及作者信息](/coursenotes/topics/multimodal-papers-part2/kf_0009_00-28-19.jpg)

![LAION-400M数据集生成说明：使用BLIP、CLIP和T0模型进行多阶段筛选与修复的方法流程](/coursenotes/topics/multimodal-papers-part2/kf_0010_00-30-41.jpg)

- **LAION-COCO（6 亿合成描述数据集）**：LAION 团队从 LAION-2B 英文子集中抽取 6 亿张图片，利用 BLIP + CLIP 多阶段筛选清洗：
  1. 用 **BLIP L/14** 为每张图随机采样生成 **40 条**候选描述；
  2. 用 **OpenAI CLIP ViT-L/14** 打分排序选出前 **5 条**；
  3. 用 **OpenAI CLIP RN50x64** 进一步重排选出最优 **1 条**；
  4. 用微调过的小型 **T0** 模型修复语法与标点（超参数在 MS COCO 上网格搜索确定）。

![图像描述生成示例：红色高跟短靴的原始标题与模型生成的自然语言描述对比](/coursenotes/topics/multimodal-papers-part2/kf_0011_00-31-44.jpg)

经过该流水线处理后，原本电商关键词堆砌式的标题（`"Female Thick with Pointy Head High Heel Chelsea Ankle Boots"`）能转化为自然流畅的视觉描述（`"Red leather ankle boots with gold buckles."`），大幅提升了下游图文训练与文生图数据质量。

---

## 二、CoCa：单次前向统一对比学习与自回归生成 [32:54 - 42:06]

**CoCa**（*Contrastive Captioners are Image-Text Foundation Models*，Google Research，2022 年 5 月发布）可视为对 **ALBEF** 与 **SimVLM** 架构的进一步简化与大规模扩展（最大模型参数达 **2.1B**，在 **JFT-3B** 分类数据转化 + **ALIGN** 多模态数据共计数十亿样本上，使用 2,048 颗 CloudTPUv4 芯片训练约 5 天）。

![CoCa模型架构详解图，展示了图像编码器、多模态文本解码器及单模态文本解码器的连接关系与损失函数位置](/coursenotes/topics/multimodal-papers-part2/kf_0012_00-35-58.jpg)

### 2.1 架构与效率突破：用单一因果解码器取代多次前向

- **模型结构**：左侧是 **Image Encoder**（末尾接可学习的 **Attentional Pooling**，分别输出用于对比的单一 query 特征与用于交叉注意力的 $N$ 个特征）；右侧继承了 ALBEF“把文本端劈成两半”的设计，但**整个文本端统一改造成 Text Decoder**——前半部分是不带 Cross-Attention 的 **Unimodal Text Decoder**，后半部分是带 Cross-Attention 的 **Multimodal Text Decoder**。
- **为什么只用一个 Contrastive Loss + 一个 Captioning Loss（去掉 ITM）？**
  - ALBEF、VLMo 和 BLIP 之所以每个 iteration 要跑 2–3 次前向传播，是因为 ITC/ITM 与 MLM/LM 需要的自注意力掩码方式不一致；
  - CoCa 让文本端从最底层开始就采用 **Causal Self-Attention（因果自注意力掩码）**，并在文本末尾拼接一个 `[CLS]` token（不参与后续词的可见范围），这样**一次前向传播**就能同时从前半段拿到用于计算 **Contrastive Loss** 的全局文本向量，并从后半段直接输出用于计算 **Captioning Loss** 的自回归文本预测（损失权重 $\lambda_{\text{Cap}}=2.0, \lambda_{\text{Con}}=1.0$），计算量直接省去一半甚至三分之二。

### 2.2 雷达图与规模化性能表现

![CoCa与其他图文基础模型及SOTA专用模型的雷达图性能对比，涵盖ImageNet、Kinetics等多个数据集](/coursenotes/topics/multimodal-papers-part2/kf_0013_00-39-09.jpg)

![图像分类与视频动作识别任务的详细性能表格，列出了CoCa（冻结/微调）与其他模型在ImageNet和Kinetics上的具体得分](/coursenotes/topics/multimodal-papers-part2/kf_0014_00-41-16.jpg)

- 在 **Figure 4** 多边形/雷达图（展示全面泛化能力）和 **Table 2** 中，CoCa（紫色区域）全面包络了以往专用 SOTA 模型以及 Florence、SimVLM 等基础模型：
  - **ImageNet 图像分类**：冻结编码器即达 `90.6%`，微调后达到 **`91.0%`** Top-1 准确率；
  - **视频动作识别**：在 Kinetics-400 / 600 / 700 和 Moments-in-Time 上分别取得 **`88.9` / `89.4` / `82.7` / `49.0`** 的优异成绩，长期位居榜单前列。
- 讲师点评：当模型与数据规模做到足够大时，ALBEF/CoCa 这类分半结构与 VLMo/BLIP 这类共享参数多分支结构性能接近，此时拼的更多是训练数据量与工程规模。

---

## 三、BEiT-3：图像即外语，单一掩码建模实现大一统 [42:07 - 55:47]

**BEiT-3**（*Image as a Foreign Language: BEiT Pretraining for All Vision and Vision-Language Tasks*，微软团队，2022 年 8 月发布）以极其克制而统一的框架，仅靠**公开可复现数据集**在全线单模态视觉与多模态任务上刷新 SOTA。

![BEiT-3 在视觉和视觉语言基准测试上的性能对比表（Table 1）](/coursenotes/topics/multimodal-papers-part2/kf_0016_00-45-30.jpg)

### 3.1 Big Convergence（大一统）的三大支柱

![论文引言部分，介绍视觉语言预训练的“大融合”趋势及Transformer架构的统一性](/coursenotes/topics/multimodal-papers-part2/kf_0017_00-47-37.jpg)

![论文引言后续部分，阐述基于掩码数据建模的预训练任务及模型规模扩展策略](/coursenotes/topics/multimodal-papers-part2/kf_0018_00-50-47.jpg)

BEiT-3 引言将当前视觉-语言基础模型的趋势概括为 **The Big Convergence**，并从三个维度推进统一：
1. **统一骨干网络（Multiway Transformer）**：沿用团队此前在 VLMo 中提出的 MoME 结构并更名为 **Multiway Transformer**——共享 Multi-Head Self-Attention 层参数，仅通过不同模态的 FFN 专家（`V-FFN`、`L-FFN`、`VL-FFN`）区分视觉、语言与跨模态信号。
2. **统一预训练任务（Masked Data Modeling）**：不再需要 ITC + ITM + LM 多个互相耦合或需要繁琐调权重的损失，而是把图像看作一门外语（**Imglish**），把英文看作 **English**，把图文对视作双语**平行语料（Parallel Sentences）**。无论图像、文本还是图文对，**只用单一的 Mask-then-Predict（掩码预测）目标函数**进行预训练，大大降低了超参调节复杂度并提升了可扩展性。
3. **统一规模化扩展（Scaling Up on Public Data）**：将模型扩展到十亿级参数（ViT-G 规模），且全部采用学界公开可获取的数据资源完成训练，具备极强的可复现性。

### 3.2 灵活组装与全方位表现

![BEiT-3模型架构及其在视觉、语言及多模态下游任务中的五种应用模式示意图](/coursenotes/topics/multimodal-papers-part2/kf_0019_00-55-01.jpg)

训练完成的同一个 Multiway Transformer 就像一套乐高积木，可按下游任务需求灵活拆装为五种模式：
- **(a) Vision Encoder**：仅取 `MSA + V-FFN`，用于纯视觉分类（ImageNet **`89.6%`**，未用 JFT-3B 私有数据）、语义分割（ADE20K mIoU **`62.8`**）、目标检测（COCO AP **`63.7`**）与实例分割（COCO AP **`54.8`**）；
- **(b) Language Encoder**：仅取 `MSA + L-FFN`，用于自然语言理解任务；
- **(c) Fusion Encoder**：图文共同进入，后层切换为 `VL-FFN`，用于 VQAv2（**`84.0`**，+1.7）与 NLVR2（**`92.6`**，比 CoCa 高 **+5.6**）；
- **(d) Dual Encoder**：拆成双塔，用于高效图文检索（Flickr30K Zero-shot R@1 **`88.2`**，微调 COCO **`76.0`** / Flickr30K **`94.2`**）；
- **(e) Image-to-Text Generation**：文本端遮盖并自回归/掩码预测，用于 COCO Image Captioning（CIDEr **`147.6`**，无 CIDEr 专项优化）。

---

## 四、技术路线全景图与前沿展望 [55:49 - 63:26]

![多模态大模型发展脉络图，展示了从CLIP、ViT到BLIP-2及BEiT系列的演进关系](/coursenotes/topics/multimodal-papers-part2/kf_0020_00-56-05.jpg)

### 4.1 两讲多模态演进脉络总览

讲师手绘的演进关系梳理了多模态核心技术树：
- **表征主干**：`ViT` + `Oscar / UNITER` → `ViLT`（去目标检测器）；`CLIP` + `ViLT` → **`ALBEF`**（先对齐再融合 + MoD）；`ViLT` + `ALBEF` → **`VLMo`**（MoME 参数共享 + 分阶段训练）；
- **理解+生成分支**：`ALBEF` + `SimVLM` → **`CoCa`**（全 Causal Decoder 单次前向）；`ALBEF` + `VLMo` → **`BLIP`**（MED 三分支 + CapFilt 数据清洗）；
- **掩码与效率分支**：`ViT` + `BERT` → `BEiT` → `BEiT v2` / `VL-BEiT`，与 `VLMo` 汇流成 **`BEiT-3`**；`ViT` → **`MAE`**（只送未遮盖 patch 进编码器加速），其思想与 `CLIP` 结合诞生了 Meta 的 **`FLIP`**（*Fast Language-Image Pre-training*，随机扔掉大量图像 patch token 以大幅缩短序列长度、成倍提速训练）。

### 4.2 超越“拼积木”：通用接口与通才模型（Generalist Model）

尽管 BLIP、VLMo、BEiT-3 已经十分灵活，但针对不同下游任务仍需拆装不同分支或微调特定头部（分类头、检测头、分割头），仍不算彻底的“单一模型一统所有任务”。讲师在结尾指出两条正快速演进的真正大一统路线：
1. **Language-as-Interface（语言即接口）**：如微软 **MetaLM** 与 Google **PaLI**，采用 Encoder-Decoder 架构，无论预训练还是推理，都通过文本 Prompt 指定当前任务（问答、分类等），并统一直接输出自然语言文本结果（直接生成 `"dog"` / `"cat"` 而非类别编号）。
2. **Generalist Model（通才模型）**：如 **Unified-IO**、**Uni-Perceiver**（及 **Uni-Perceiver-MoE**、**Uni-Perceiver v2**），力求在预训练和所有下游任务上共用完全一致的模型结构与推理方式，不再额外挂载 task-specific head。

---

## 要点回顾

- **BLIP**：提出参数共享的 **MED** 架构兼顾检索、理解与生成；核心贡献 **CapFilt** 用 Captioner + Filter 自举清洗噪声网页数据，催生了 Pokemon 微调与 LAION-COCO 600M 等生态应用。
- **CoCa**：将文本端统一为 Causal Text Decoder，用 **Contrastive + Captioning** 两个目标在**单次前向传播**中完成训练，依托 2.1B 参数与数十亿图文/分类数据取得极强图像、视频与多模态表现。
- **BEiT-3**：以 **Multiway Transformer** + **Masked Data Modeling（Mask-then-Predict）** 实现模型结构、训练目标与规模扩展的“大一统”，仅靠公开数据全面刷新视觉与多模态 SOTA。
- **前沿趋势**：结合 MAE 丢弃遮盖 patch 加速 CLIP 的 **FLIP**，以及不再改动模型头部、以语言或统一接口应对一切任务的 **Language-as-Interface / Generalist Model**。

## 视频来源

https://www.bilibili.com/video/BV1fA411Z772
