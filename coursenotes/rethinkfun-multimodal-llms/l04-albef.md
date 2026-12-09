---
title: "第 4 讲 · 一次学懂多模态算法：ALBEF模型"
description: "RethinkFun 多模态大模型系列 中文图文笔记"
---

# RethinkFun-一次学懂多模态大模型系列教程 L04：一次学懂多模态算法：ALBEF模型

> **RethinkFun 多模态大模型系列 · L04** ｜ 17 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1uMUDYnEKu)

## 核心结论

传统多模态模型往往在未对齐单模态特征前直接进行融合，或融合结构过于简单而难以胜任图像问答、多模态推理等复杂任务，同时互联网采集的图文数据也普遍存在标注噪声。ALBEF（**Al**ign **be**fore **F**use）提出“先在融合前对齐，再深度跨模态融合”的架构设计：先通过 12 层 ViT 图像编码器和 6 层 BERT 文本编码器配合图文对比学习（ITC）及 MoCo 式动量队列对齐视觉与语言表示，再由 6 层基于交叉注意力（Cross Attention）的多模态编码器联合图像文本匹配（ITM，含困难负样本采样）与掩码语言建模（MLM）实现深度交互。针对噪声图文对的 one-hot 标签误导问题，ALBEF 进一步引入动量蒸馏（Momentum Distillation, MoD），将缓慢更新的动量模型作为教师模型生成软伪标签，并通过 KL 散度（权重 $\alpha = 0.4$）在 ITC 与 MLM 任务上指导主模型学习。实验表明，跨模态注意力能精准定位问题和单词对应的视觉区域，而“融合前对齐 + 困难负样本 + 动量蒸馏”的组合以及从 4M 到 14M 的数据扩展均能稳定提升检索、问答与推理任务表现。

## 论文背景与多模态模型架构演进 [00:00 - 04:44]

ALBEF 全称为 **Al**ign **be**fore **F**use，论文原题为 *Align before Fuse: Vision and Language Representation Learning with Momentum Distillation*（可译为《在融合前对齐：用动量蒸馏的办法进行视觉和语言的表示学习》），由 Salesforce Research 团队（Junnan Li、Ramprasaath R. Selvaraju、Akhilesh D. Gotmare、Shafiq Joty、Caiming Xiong、Steven C.H. Hoi）提出。视频开头指出，学习 ALBEF 前建议具备 **CLIP** 与 **MoCo** 的前置知识。

![ALBEF论文标题页，展示论文全名、作者列表及摘要开头](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0001_00-00-17.jpg)

图注：ALBEF 论文标题页，展示论文全名、Salesforce Research 作者列表及摘要开头。

多模态学习下游任务跨度较大：**文本-图像检索**属于相对简单的任务，只需用模型生成的文本向量检索图像向量（或反向检索）即可完成；而**图像问答（VQA）**、**多模态推理**等复杂任务则要求模型对视觉与语言信息进行更深度的融合理解。

图文多模态模型通常包含**图像编码器**、**文本编码器**和**融合编码器**三个部分。按各模块在整体参数中的占比，视频将其归纳为四种演进结构：

1. **重图像编码器 + 轻文本编码器 + 极简融合**：早期多模态模型常在图像端使用庞大的目标检测卷积网络提取检测框作为语义单元，文本端接 BERT，融合阶段仅计算余弦相似度等简单操作，导致训练和推理的计算开销主要集中在图像端。
2. **均衡双编码器 + 极简融合（如 CLIP）**：图像端改用 ResNet 或 ViT 后，图像与文本编码器参数规模相近，融合阶段仍仅计算特征向量的余弦相似度。视频回顾 CLIP 经验指出，增大图像编码器规模能提升精度，但增大文本编码器提升有限——因为图像输入是无语义的原始像素，需要更多层来提取高层语义；文本输入本身已是具备抽象语义的 token。由于融合过于简单，前两种结构尚可胜任检索任务，但在图像问答与多模态推理等复杂任务上表现有限。
3. **极简双编码器 + 重融合编码器**：图像端直接按 ViT 方式切分 patch 并经线性映射转为图像 token，文本端直接 tokenize 并经 embedding 转为文本 token，加上模态编码与位置编码后送入大型 Transformer 融合编码器。这种结构实现简单、推理较快，但效果一般。
4. **重图像编码器 + 适中文本编码器 + 深度融合编码器（ALBEF 采用）**：综合前三者优势，确立了三项设计原则——先分别用不同编码器对图文独立编码再融合、图像编码器规模大于文本编码器、融合编码器需具备足够深度以支撑复杂任务。

![多模态学习任务类型与四种模型结构对比图，展示图像编码器、文本编码器和融合编码器的不同组合方式](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0002_00-00-34.jpg)

图注：多模态任务类型与四种模型架构对比（从左到右依次对应上述四类组合方式）。

## ALBEF 模型架构：融合前对齐与跨模态交互 [04:45 - 07:46]

### 双编码器与融合前对齐

在单模态编码阶段，ALBEF 采用非对称的双塔结构：
- **图像编码器**：采用 **12 层 ViT** 结构（每层由 Self Attention 与 Feed forward 组成），将图像编码为特征序列并附带一个 `[CLS]` token 向量表示整幅图像。
- **文本编码器**：采用 **6 层 BERT** 结构（同样由 Self Attention 与 Feed forward 组成），网络层数少于图像编码器，也通过 `[CLS]` token 提取全局文本特征。

虽然基础对齐结构与 CLIP 类似，但文本端存在关键区别：CLIP 的文本编码器使用带掩码的单向注意力机制，并取**最后一个 token** 的向量作为文本表示；而 ALBEF 使用**双向注意力机制**，取**第一个 `[CLS]` token** 的向量代表整段文本。随后，模型基于图像与文本的 `[CLS]` embedding 计算余弦相似度并优化图文对比损失（Image-Text Contrastive Loss, ITC），在跨模态融合前先将两种模态的表示空间对齐。

![ALBEF模型基础结构图，展示图像编码器、文本编码器及图文对比损失模块](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0003_00-05-03.jpg)

图注：ALBEF 基础对齐模块，展示 12 层图像编码器、6 层文本编码器与基于 `[CLS]` embedding 的图文对比损失。

### 动量模型与对比队列机制

借鉴 **MoCo** 的思想，ALBEF 在主训练模型之外引入了一个**动量模型（Momentum Model）**，它同时包含图像编码器和文本编码器的动量副本。动量模型借助队列缓存历史特征，从而为对比学习提供数量充足且表示一致的负样本（negatives）：
- 主模型生成的**图像向量**与动量模型生成的**文本向量队列**进行对比；
- 主模型生成的**文本向量**与动量模型生成的**图像向量队列**进行对比；
- 每个 batch 主模型完成梯度更新后，按动量更新（momentum update）规则缓慢更新动量模型参数。

![ALBEF模型结构图，增加了动量模型（Momentum Model）和负样本（negatives）机制](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0004_00-06-11.jpg)

图注：在基础结构上引入动量模型（Momentum Model）与队列负样本（negatives）机制。

### 多模态融合编码器

完成单模态编码与对比对齐后，ALBEF 在 6 层文本编码器之上继续堆叠了 **6 层多模态编码器（Multimodal Encoder）**。新增加的每一层均包含 Self Attention、**Cross Attention** 与 Feed forward 三个子模块。

这里的 Cross Attention 沿用经典 Transformer 解码器（Decoder）中的交叉注意力形式：其中 **Query 来自文本编码器输出，Key 和 Value 来自图像编码器输出**，从而在融合过程中持续从图像模态汲取视觉信息。多模态编码器顶端连接了 **ITM** 和 **MLM** 两个任务头，并结合由对比阶段筛选出的**困难负样本（hard negatives）**开展联合训练。

![ALBEF完整模型结构图，包含多模态编码器、ITM/MLM任务头及困难负样本（hard negatives）路径](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0005_00-07-01.jpg)

图注：ALBEF 完整架构图，展示 6 层多模态编码器中的 Cross Attention 交互路径及顶端的 ITM、MLM 任务头。

## 三大预训练任务与基础损失函数 [07:47 - 10:31]

ALBEF 围绕三项互补的预训练任务构建优化目标：

1. **图文对比学习（Image-Text Contrastive, ITC）**：在融合前对齐单模态视觉和语言特征。设温度参数为 $\tau$、相似度函数为 $s(\cdot, \cdot)$，图像到文本及文本到图像的归一化相似度分布分别为：

$$
p_m^{i2t}(I) = \frac{\exp\big(s(I, T_m) / \tau\big)}{\sum_{m=1}^{M} \exp\big(s(I, T_m) / \tau\big)}, \qquad p_m^{t2i}(T) = \frac{\exp\big(s(T, I_m) / \tau\big)}{\sum_{m=1}^{M} \exp\big(s(T, I_m) / \tau\big)}
$$

对应损失为图像对文本与文本对图像两个方向交叉熵损失的平均（计算形式与 CLIP 一致）：

$$
L_{\text{ITC}} = \frac{1}{2}\Big(\text{cross\_entropy}\big(y^{i2t}(I), p^{i2t}(I)\big) + \text{cross\_entropy}\big(y^{t2i}(T), p^{t2i}(T)\big)\Big)
$$

2. **图文匹配（Image-Text Matching, ITM）**：是一个二分类任务，判断输入的图像与文本是否匹配，用于驱动多模态融合。ALBEF 在此任务中专门引入**困难负样本（hard negatives）**——直接利用 ITC 计算出的相似度，在一个 batch 内的非匹配图文对中挑选**相似度最高**的负例对送入 ITM 头，迫使模型聚焦细微差异、学到更有效的跨模态特征。其损失为二分类交叉熵：

$$
L_{\text{ITM}} = \text{cross\_entropy}\big(y^{itm}, p^{itm}(I, T)\big)
$$

3. **掩码语言建模（Masked Language Modeling, MLM）**：将输入文本中的部分 token 替换为 `[MASK]` 标记，要求模型在整个词表上做多分类以预测被遮蔽的词。相比仅有文本模态的 BERT（如面对“他在吃 `[MASK]`”时难以仅凭语境准确猜出“苹果”），多模态 MLM 可借助图片线索轻松推断出答案，从而促使融合层充分融合视觉与语言信息。其损失为词表多分类交叉熵：

$$
L_{\text{MLM}} = \text{cross\_entropy}\big(y^{msk}, p^{msk}(I, T_{msk})\big)
$$

在未引入动量蒸馏前，基础预训练总损失为三项之和（注：课件幻灯片中将 `cross_entropy` 误拼为 `corss_entropy`，此处笔记按正确拼写记录）：

$$
\text{Loss} = L_{\text{ITC}} + L_{\text{ITM}} + L_{\text{MLM}}
$$

![ALBEF模型Loss公式与整体架构图，包含ITC、ITM、MLM三个损失函数及模型结构](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0006_00-09-50.jpg)

图注：ALBEF 基础损失函数与整体架构图，汇总了 ITC、ITM、MLM 三个任务的损失公式及对比分布定义。

## 动量蒸馏（Momentum Distillation）与噪声数据应对 [10:32 - 13:44]

### 互联网图文数据的噪声问题

由于预训练图文对主要采集自互联网，文本标注经常不够准确或与画面不完全一致；如果直接用严格的 **one-hot 标签**强迫模型拟合这些噪声标注，反而会损伤模型性能。视频结合论文 Figure 2 展示了两类典型示例：
- **MLM 噪声示例（第 1 行）**：对于 `"polar bear in the [MASK]"`，数据中的标准答案（GT）是 `wild`（野外），而模型预测的前 5 个词分别是 `zoo`、`pool`、`water`、`pond`、`wild`——结合水中红球和圈养池场景，前 4 个预测比原始标注更合理；同理，在 `"a man [MASK] along a road in front of nature in summer"` 中，原标注为 `standing`，而模型预测的 `walks`、`walking`、`runs`、`running` 更符合图中男子在道路上行进的画面。（第 3 例 `"a [MASK] waterfall in the deep woods"` 的 GT 为 `remote`，模型则能捕捉到 `small`、`beautiful` 等视觉概念。）
- **ITC 噪声示例（第 2 行）**：面对女性从抛锚汽车旁走出的照片，原始文本标注仅为 `breakdown of the car on the road`（排在模型排序第 5 位），而模型匹配出的前几个文本（如 `young woman get out of the car near the road`、`a woman inspects her damaged car under a tree`）同样更贴合画面细节。

![数据中的噪声示例页，展示MLM和ITC的pseudo-targets如何捕捉真实文本未描述的视觉概念](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0007_00-10-58.jpg)

图注：论文 Figure 2 数据噪声示例，展示 MLM（第 1 行）与 ITC（第 2 行）的伪目标分布能够捕捉原始标注未涵盖的视觉概念。

### 动量蒸馏与最终损失函数

为解决噪声 one-hot 标签的局限，ALBEF 提出了**动量蒸馏（Momentum Distillation, MoD）**：将缓慢稳定更新的**动量模型视为教师模型（Teacher）**，将正在训练的**主模型视为学生模型（Student）**。在计算损失时，不仅拟合数据集的标准答案，还要求学生模型输出的概率分布 $p$ 与教师模型生成的软伪标签分布 $q$ 不能偏离太大，并使用 **KL 散度**度量二者差距（KL 散度非负，两分布完全一致时为 $0$，不一致时大于 $0$）。

具体而言，ALBEF 在 ITC 与 MLM 损失中分别加入学生分布与动量教师分布之间的 KL 散度项，并取平衡系数 $\alpha = 0.4$（即标准答案损失占 $0.6$，动量蒸馏 KL 散度损失占 $0.4$）：

$$
L_{\text{ITC}}^{\text{MoD}} = (1 - \alpha) \cdot L_{\text{ITC}} + \frac{\alpha}{2} \cdot \Big[\text{KL}\big(q^{i2t}(I) \parallel p^{i2t}(I)\big) + \text{KL}\big(q^{t2i}(T) \parallel p^{t2i}(T)\big)\Big]
$$

$$
L_{\text{MLM}}^{\text{MoD}} = (1 - \alpha) \cdot L_{\text{MLM}} + \alpha \cdot \text{KL}\big(q^{msk}(I, T_{msk}) \parallel p^{msk}(I, T_{msk})\big)
$$

最终，ALBEF 预训练的总损失函数为：

$$
\text{Loss} = L_{\text{ITC}}^{\text{MoD}} + L_{\text{ITM}} + L_{\text{MLM}}^{\text{MoD}}, \qquad \alpha = 0.4
$$

![ALBEF模型最终Loss计算公式与模型架构示意图](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0008_00-12-22.jpg)

图注：ALBEF 最终损失公式与完整架构图，右侧橙色箭头表示由动量模型向训练模型传递动量蒸馏信号。

## 实验验证：注意力可视化与消融实验 [13:45 - 16:51]

### Grad-CAM 跨注意力可视化

在图像问答（VQA）与细粒度词语对齐的可视化实验（Grad-CAM）中，ALBEF 展现出精确的跨模态定位能力：
- **VQA 跨注意力图（Figure 5）**：同一张图面对不同提问时，注意力会动态切换。对于米线汤照片，问“这是不是一碗米线汤？”（答 `yes`）时，注意力集中在碗内的食物上；问“汤的右边是什么？”（答 `chopsticks`）时，注意力随问题转向右侧筷子。对于街景照片，问“男人在干什么？”（答 `walking`）时，注意力集中在行走男子身上；问“左侧卡车在卖什么？”（答 `ice cream`）时，注意力则聚焦在冰淇淋卡车上。
- **逐词跨注意力图（Figure 6）**：对于描述 `"a little girl holding a kitten next to a blue fence"`，`"girl"` 聚焦在女孩身上，`"holding"` 聚焦在女孩抱猫的手部区域，`"kitten"` 聚焦在小猫身上，`"next"` 落在女孩与栅栏相邻处，`"blue"` 则精准落在蓝色栅栏区域。

![Grad-CAM可视化实验结果：VQA模型跨注意力图与逐词注意力图](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0009_00-13-46.jpg)

图注：Grad-CAM 跨注意力可视化结果，上方为 VQA 问答聚焦区域（Figure 5），下方为句子逐词注意力分布（Figure 6）。

### 消融实验与数据规模扩展

作者在 4M 与 14M 预训练图像规模下，对比了不同训练任务组合在图文检索（Flickr test 的 TR、IR）、视觉蕴含（SNLI-VE）、多模态推理（$\text{NLVR}^2$）以及图像问答（VQA）等任务上的表现：

| 预训练图像数 | 训练任务配置 | TR (flickr test) | IR | SNLI-VE (test) | $\text{NLVR}^2$ (test-P) | VQA (test-dev) |
|---|---|---|---|---|---|---|
| 4M | `MLM + ITM` | 93.96 | 88.55 | 77.06 | 77.51 | 71.40 |
| 4M | `ITC + MLM + ITM` | 96.55 | 91.69 | 79.15 | 79.88 | 73.29 |
| 4M | `ITC + MLM + ITM_hard` | 97.01 | 92.16 | 79.77 | 80.35 | 73.81 |
| 4M | `ITC_MoD + MLM + ITM_hard` | 97.33 | 92.43 | 79.99 | 80.34 | 74.06 |
| 4M | `Full (ITC_MoD + MLM_MoD + ITM_hard)` | 97.47 | 92.58 | 80.12 | 80.44 | 74.42 |
| 4M | `ALBEF (Full + MoD_Downstream)` | 97.83 | 92.65 | 80.30 | 80.50 | 74.54 |
| 14M | `ALBEF` | 98.70 | 94.07 | 80.91 | 83.14 | 75.84 |

![ALBEF模型相关实验结果对比表，展示不同预训练图像数量和训练任务组合在TR、IR、SNLI-VE、NLVR²、VQA等任务上的性能](/coursenotes/rethinkfun-multimodal-llms/l04-albef/kf_0010_00-15-03.jpg)

图注：ALBEF 消融实验与数据规模对比表，系统验证各个设计模块与训练数据量增长对性能的贡献。

从表中可以得出四点清晰结论：
1. **融合前对齐（ITC）收益最显著**：仅用 `MLM + ITM` 时各任务精度最低；加入 `ITC` 先对齐图文特征后，性能立刻提升约 2～3 个百分点（如 TR 从 93.96 升至 96.55，IR 从 88.55 升至 91.69）。
2. **难负例采样有效**：在 `ITM` 中引入困难负样本（`ITM_hard`），各任务精度进一步提升约 0.5 个百分点。
3. **动量蒸馏持续增效**：依次为 `ITC`、`MLM` 及下游任务（`MoD_Downstream`）加入动量蒸馏后，指标继续稳定上升。
4. **可扩展性强**：将预训练图像从 4M 扩增至 14M 后，模型在所有任务上均获得明显跃升，整体在图文检索、图像问答与多模态推理等任务上大幅超越了此前的方法。

## 要点回顾

- **核心思想**：**Align before Fuse**——多模态融合前先通过对比学习对齐单模态图像与文本表示，再用较深的跨模态编码器进行深度交互。
- **模型结构**：12 层 ViT 图像编码器 + 6 层双向 BERT 文本编码器 + 6 层 Cross Attention 多模态编码器（Query 来自文本，Key/Value 来自图像），配合 MoCo 动量模型队列提供丰富且一致的负样本。
- **预训练任务**：联合 `ITC`（融合前对比对齐）、`ITM`（利用 ITC 相似度筛选困难负样本做图文匹配二分类）和 `MLM`（借助图像上下文预测遮蔽词）。
- **动量蒸馏（MoD）**：把缓慢更新的动量模型当作教师模型，在 ITC 与 MLM 中以 $\alpha = 0.4$ 引入学生分布与教师分布的 KL 散度，缓解互联网图文对噪声及刚性 one-hot 标签的负面影响。
- **实验成效**：Grad-CAM 证实细粒度跨注意力可精准锚定物体与单词；消融实验验证 ITC 对齐、ITM 难负例、MoD 蒸馏及数据扩容（4M $\rightarrow$ 14M）均带来稳定性能提升。

## 视频来源

https://www.bilibili.com/video/BV1uMUDYnEKu
