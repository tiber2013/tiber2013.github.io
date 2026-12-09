---
title: "多模态论文串讲·上【论文精读·46】"
description: "多模态论文串讲·上【论文精读·46】 — 专题视频中文图文笔记"
---

# 多模态论文串讲·上【论文精读·46】

> **专题视频笔记** ｜ 跟李沐读论文 ｜ 72 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1Vd4y1v77v/)

## 核心结论

本讲聚焦**仅使用 Transformer Encoder** 的传统多模态表征学习路线（覆盖图文检索、VQA、视觉推理 NLVR2 与视觉蕴含 SNLI-VE 等任务），沿着 **VSE / CLIP / ViLBERT·UNITER / ViLT → ALBEF → VLMo** 的演进主线拆解架构设计与预训练目标。在多模态任务中，模型需要同时满足“**视觉编码强于文本编码**”以及“**深层模态交互**”两个条件，才能在分类推理任务上取得高准确率；**ALBEF** 通过在多模态融合前先做图文对比学习（Align Before Fuse）并结合动量蒸馏（Momentum Distillation）应对网络爬取图文对的噪声；**VLMo** 则进一步提出共享自注意力参数的 **MoME（Mixture-of-Modality-Expert）Transformer** 与三阶段分步预训练策略，将“双塔高效检索”与“融合编码器高精度理解”统一进同一套骨干网络中。

---

## 一、多模态表征范式演进与设计规律 [00:00 - 11:55]

早期的多模态学习通常根据**视觉嵌入（VE）**、**文本嵌入（TE）**与**模态交互（MI）**三部分的相对计算量，划分为 ViLT 论文 Figure 2 总结的四类结构：

![ViLT论文Figure 2：四类视觉-语言模型架构对比图，标注了VSE、CLIP、ViLBERT、UNITER及ViLT的计算量层级关系](/coursenotes/topics/multimodal-papers-part1/kf_0001_00-00-00.jpg)

1. **(a) VSE / VSE++（$\text{VE} > \text{TE} > \text{MI}$）**：视觉端采用目标检测器提取区域特征，文本端较轻，最后只做简单点乘或浅层交互，难以胜任复杂推理任务。
2. **(b) CLIP（$\text{VE} = \text{TE} > \text{MI}$）**：典型的双塔模型，通过对比学习将配对图文特征拉近、非配对图文拉远。检索时可以**预先离线抽取并缓存数据库图像与文本特征**，查询时仅做矩阵点乘/余弦相似度计算，推理极快、商用价值高；但由于模态交互过浅，在 VQA、视觉推理（VR）、视觉蕴含（VE）等需要细粒度交叉推理的任务上表现有限。
3. **(c) ViLBERT / UNITER / Oscar（$\text{VE} > \text{MI} > \text{TE}$）**：视觉端使用预训练目标检测器抽取 Region-based 特征，后面接较大规模的多模态 Transformer Encoder 做深层交互。精度高，但检测器笨重、训练和部署开销大，且常常依赖较慢的 Word-Patch Alignment（WPA）损失。
4. **(d) ViLT（$\text{MI} > \text{VE} = \text{TE}$）**：受 ViT 启发，直接用可学习的 Patch Embedding 替代预训练目标检测器，将大部分算力留给后面的模态交互 Transformer。虽然结构极简、推理很快，但因为视觉嵌入仅仅是一层随机初始化的线性投影（而文本端是分词嵌入），导致视觉表征偏弱、精度明显落后于 (c) 类方法；同时在 4M 数据集上仍需 64 张 32GB GPU 训练 3 天，训练成本并不低。

从上述四类模型的得失可以推导出一个理想的多模态 Encoder-only 架构规律：
- **视觉编码器要够强（用 ViT 取代目标检测器，且层数/容量应高于单模态文本编码器）**；
- **模态融合模块要够深（不能只做点乘，要用多层 Transformer 交互）**；
- **预训练目标由 ITC + ITM + MLM 组合**（跳过计算缓慢的 WPA）。

---

## 二、ALBEF：先对齐再融合与动量蒸馏 [11:57 - 51:21]

**ALBEF**（*ALign the image and text representations BEfore Fusing*，Salesforce Research）的架构与损失设计几乎精准印证了上述规律，代码开源且在 4M 数据集上用 8 卡仅需 3–4 天即可完成训练。

![ALBEF 论文摘要页，包含方法概述及 GitHub 链接](/coursenotes/topics/multimodal-papers-part1/kf_0003_00-12-48.jpg)

### 2.1 研究动机：未对齐特征直接融合的困难

与 ViLT 类似，ALBEF 也去掉了目标检测器（不再需要高分辨率区域标注）。但作者指出更深层的问题：如果视觉特征与文本特征在送入多模态编码器之前处于**互不对齐的语义空间**（例如冻住或独立预训练的目标检测器输出与文本嵌入之间语义相距很远），那么直接交给 Cross-Attention 融合模块去学习图文交互会非常吃力。因此，ALBEF 在送入融合编码器之前，先引入类似 CLIP 的对比损失把图像与文本表征对齐（Align Before Fuse）。

### 2.2 模型架构：12 层 ViT + 6/6 劈分 BERT + 动量模型

![ALBEF模型整体架构图，展示了图像编码器、文本编码器、多模态编码器及动量模型的连接关系与数据流向](/coursenotes/topics/multimodal-papers-part1/kf_0005_00-24-08.jpg)

- **Image Encoder**：标准 12 层 ViT-Base（使用 DeiT 在 ImageNet-1K 上的预训练权重初始化），预训练输入分辨率为 $256 \times 256$，输出特征维度为 $768$。
- **Text Encoder & Multimodal Encoder**：巧妙地将一个 12 层 BERT-Base **拆成两半**——前 6 层作为纯文本编码器（`Text encoder ×6`），后 6 层加入 Cross-Attention 作为多模态融合编码器（`Multimodal encoder ×6`）。这既保持了与双塔接近的总参数与计算预算，又同时满足“视觉编码器（12 层）强于文本编码器（6 层）”和“深层模态融合（6 层 Cross-Attention）”两项准则。
- **Momentum Model**：基于 MoCo 的思想，额外维护一套图像与文本编码器的指数移动平均（EMA）参数（动量系数 $0.995$），不仅能稳定地维护容量为 $65536$ 的负样本队列，还用于生成动量蒸馏的软伪标签。

### 2.3 三大预训练目标函数与两次前向传播

![ALBEF的完整预训练目标函数公式及动量蒸馏（Momentum Distillation）章节的文本介绍](/coursenotes/topics/multimodal-papers-part1/kf_0006_00-30-10.jpg)

ALBEF 的总预训练目标为三项之和：

$$\mathcal{L} = \mathcal{L}_{\text{itc}} + \mathcal{L}_{\text{mlm}} + \mathcal{L}_{\text{itm}}$$

1. **Image-Text Contrastive Loss（$\mathcal{L}_{\text{itc}}$）**：分别取图像与文本的 `[CLS]` 全局向量（$768 \times 1$），经线性降维与归一化映射为 $256 \times 1$ 向量；正样本拉近，并与动量模型维护的 $65536$ 个队列负样本计算交叉熵对比损失，完成融合前的语义对齐。
2. **Image-Text Matching（$\mathcal{L}_{\text{itm}}$）+ Hard Negative Mining**：在多模态编码器输出端接二分类头，判断输入图文是否匹配。由于随机抽到的负样本往往太容易区分，ALBEF（在 batch size = 512 时）利用 ITC 算出的余弦相似度，从同一 mini-batch 内为每张图挑选**除自身外相似度最高**的文本（以及同理为文本挑图）作为**困难负样本（Hard Negatives）**，显著提升 ITM 判别难度与收益。
3. **Masked Language Modeling（$\mathcal{L}_{\text{mlm}}$）**：沿用 BERT 的遮罩策略（$80\%$ 替换为 `[MASK]`、$10\%$ 替换为随机词、$10\%$ 保持不变），结合视觉特征预测被遮盖的文本 token。

> **工程细节**：计算 ITC 和 ITM 时输入的是原始图文 $(I, T)$，而计算 MLM 时输入的是 $(I, \hat{T}_{\text{masked}})$，因此每个训练 iteration 至少需要做**两次前向传播（Forward）**——这也是这类多模态框架训练耗时较长的常见原因。

### 2.4 Momentum Distillation（MoD）：应对网络噪声数据

从互联网大规模爬取的图文对（`alt-text`）往往为了搜索引擎关键词排名而堆砌地点、品牌等词，与画面内容仅呈**弱相关**甚至不匹配；此外在 MLM 中，同一空位也常常存在多个比 Ground Truth 更贴切的合理词汇。如果强行用非黑即白的 **One-hot 标签**去惩罚所有“非配对负样本”或“非标准答案词”，会严重误导模型。

![ITC_MoD损失函数定义及基于动量模型生成伪目标的机制说明](/coursenotes/topics/multimodal-papers-part1/kf_0007_00-32-35.jpg)

为此，ALBEF 利用慢更新的动量模型计算软相似度分布 $\boldsymbol{q}^{\text{i2t}}(I)$、$\boldsymbol{q}^{\text{t2i}}(T)$ 作为**伪目标（Pseudo-targets）**，用 KL 散度与原 one-hot 监督加权结合：

$$\mathcal{L}_{\text{itc}}^{\text{mod}} = (1 - \alpha)\mathcal{L}_{\text{itc}} + \frac{\alpha}{2}\mathbb{E}_{(I,T)\sim D}\left[\mathrm{KL}\left(\boldsymbol{q}^{\text{i2t}}(I)\parallel \boldsymbol{p}^{\text{i2t}}(I)\right) + \mathrm{KL}\left(\boldsymbol{q}^{\text{t2i}}(T)\parallel \boldsymbol{p}^{\text{t2i}}(T)\right)\right]$$

同理，MLM 也加上动量模型生成的软词表分布伪标签，而 ITM 因需要结合困难负样本挖掘进行显式真假二分类，不采用 MoD。最终预训练损失由 **2 个 ITC + 2 个 MLM + 1 个 ITM** 组成。

### 2.5 预训练数据、下游任务与消融洞察 [38:05 - 51:21]

- **标准数据规模设置**：
  - **4M 设置**：Conceptual Captions（CC3M）+ SBU Captions + COCO + Visual Genome（约 400 万张去重图像、500 多万图文对；注意 CC3M 与 SBU 以 URL 列表形式提供，实际下载常有链接失效）。
  - **14M 设置**：额外加入 CC12M，数据规模增至约 1400 万图像，噪声更高，也更能发挥 MoD 的抗噪优势。
- **下游评测任务（5 类）**：图文检索（Recall@1/5/10）、视觉蕴含 SNLI-VE（蕴含/矛盾/中立三分类）、视觉问答 VQA（ALBEF 将生成答案约束在 3192 个闭集候选答案内评价准确率）、视觉推理 NLVR2（判断文本能否同时描述两张图）、Visual Grounding（区域定位）。
- **消融实验关键结论**：
  - 相比 `MLM + ITM` 基线，加入 **ITC（先对齐）** 在各项任务上带来 2–3 个百分点以上的显著跃升，贡献最大；
  - 加入 **Hard Negative Mining** 稳定带来约 $0.5\%$ 的一致提升；
  - 加入 **MoD** 在 4M 预训练阶段本身提升约 $0.3\%\text{–}0.4\%$，但在扩展到 14M 更大、更嘈杂的数据集以及下游微调时收益更明显。
  - 检索对比中（注意 Flickr30K 零样本测评是在 COCO 微调后进行的，而 CLIP/ALIGN 为直接零样本），ALBEF 以 4M/14M 数据就在多个检索与 VQA/VR 基准上追平甚至反超 400M–1.8B 数据训练的大模型，且推理更快。

---

## 三、VLMo：MoME 统一架构与分阶段预训练 [51:22 - 72:20]

**VLMo**（微软团队，该团队后续连续推出 VL-BEiT、BEiT v2、BEiT-3 等工作）核心解决两个痛点：**架构的灵活性**与**单模态海量数据的利用**。

![论文引言部分，对比双编码器与融合编码器架构并引出VLMo模型](/coursenotes/topics/multimodal-papers-part1/kf_0008_00-53-06.jpg)

### 3.1 研究动机：双塔与融合编码器难以兼得 + 多模态数据匮乏

1. **双塔 vs. 单塔融合**：双塔（CLIP/ALIGN）适合大库快速检索，但浅层交互做不好 VQA/NLVR2；融合编码器（Fusion Encoder）理解分类很强，但检索时必须把所有图文候选两两拼接跑前向，推理慢到无法落地大规模检索。
2. **多模态数据规模受限**：在 LAION-400M/5B 尚未开源、CLIP 的 WIT 数据集不公开的背景下，学界手头只有 4M/14M 图文对，而单模态图像（如 ImageNet-21K 的 14M 或无监督海量图片）与单模态纯文本语料极其丰富。能否借助单模态数据先初始化模型，再做图文联合预训练？

### 3.2 MoME Transformer：共享自注意力 + 按模态切换专家 FFN

![VLMo模型架构图，展示了MoME Transformer结构及Image-Text Contrast、Matching和Masked LM三种预训练任务的数据流向](/coursenotes/topics/multimodal-papers-part1/kf_0011_01-00-20.jpg)

VLMo 提出 **Mixture-of-Modality-Expert（MoME）Transformer** 架构：在每一个 $L$ 层的 Transformer Block 中，**Multi-Head Self-Attention（MSA）层对所有模态完全共享参数**，只在后面的 Feed-Forward Network（FFN）中根据当前处理的模态切换不同的专家（**Switching Modality Expert**）：
- `V-FFN`（Vision Expert）：编码图像 Patch Token；
- `L-FFN`（Language Expert）：编码文本 Word Token；
- `VL-FFN`（Vision-Language Expert）：负责跨模态融合交互。

这一设计让同一组权重在训练和推理时都能**按需变形**：
- 做 **ITC 对比学习** 或 **高效双塔检索** 时：图像走 $L$ 层 `MSA + V-FFN`，文本走 $L$ 层 `MSA + L-FFN`，直接化身为标准 CLIP 双塔结构，可离线缓存特征；
- 做 **ITM / MLM** 或 **VQA / NLVR2 分类推理** 时：图文拼接进入前 $(L - F)$ 层（Base 版中 $L=12, F=2$，即前 10 层各自用 `V-FFN` 与 `L-FFN`），在最后 $F=2$ 层切换为 `VL-FFN` 完成深层跨模态融合，化身为 Fusion Encoder。

预训练目标仍沿用 **ITC + ITM（含 ALBEF 式 Hard Negative Mining）+ MLM**（每个 iteration 需 2–3 次前向传播；在 4M 数据上 Base 模型需 64 张 V100 训练约 2 天）。

### 3.3 分阶段预训练策略（Stagewise Pre-Training）

![VLMo分阶段预训练流程图，展示了从视觉预训练到语言预训练再到视觉-语言联合预训练的三步过程及参数冻结策略](/coursenotes/topics/multimodal-papers-part1/kf_0012_01-05-10.jpg)

为了充分利用海量纯图像和纯文本数据，VLMo 设计了三阶段预训练流程：
1. **Stage 1（Vision Pre-Training）**：在海量纯图像数据上，用 BEiT 的 Masked Image Modeling 方式同时训练 `MSA` 和 `V-FFN`。
2. **Stage 2（Language Pre-Training）**：**冻结已训好的 `V-FFN` 以及整个 `MSA` 自注意力层参数**，仅在海量纯文本语料上用 MLM 训练 `L-FFN`。实验表明，直接复用在图像 Patch 上学出来的 Self-Attention 权重来建模文本序列竟然也能取得极好效果（而反过来先训文本再冻结 MSA 训视觉则效果不好）。
3. **Stage 3（Vision-Language Pre-Training）**：放开所有参数（`MSA` 与三类专家 `V-FFN`、`L-FFN`、`VL-FFN`），在图文对上用 ITC + ITM + MLM 联合训练。

### 3.4 实验结果与 BEiT 系列演进路线

![VLMo与其他多模态模型在VQA和NLVR2数据集上的微调性能对比表，展示了Base、Large及大规模数据预训练版本的得分](/coursenotes/topics/multimodal-papers-part1/kf_0013_01-07-35.jpg)

- 在 4M 同等预训练数据下，**VLMo-Base** 在 VQA test-dev/test-std 达到 `76.64 / 76.89`，NLVR2 dev/test-P 达到 `82.77 / 83.34`，比同样 4M 的 ALBEF-Base（`74.54 / 74.70` 与 `80.24 / 80.50`）全线高出约 2–3 个点；
- **VLMo-Large**（4M）分别达到 `79.94 / 79.98` 与 `85.64 / 86.86`；扩展到 1.0B 噪声图文对的 **VLMo-Large++** 进一步达到 `82.88 / 82.78` 与 `88.62 / 89.54`，超越 SimVLM-Huge 与 Florence-Huge。

![VLMO论文结论页，总结模型架构与未来扩展方向（如BeiTv3, ViT-G）](/coursenotes/topics/multimodal-papers-part1/kf_0014_01-08-47.jpg)

更重要的是，VLMo 论文结论页提出的 4 项未来工作（扩大到 ViT-G 规模、拓展到 Image Captioning 等生成任务、探索跨模态与单模态相互促进、延伸至语音/视频/结构化知识与通用多模态预训练），在微软该团队随后的一系列工作中几乎一一兑现：

![论文参考文献页，右侧手写笔记列出了BeiT、VLMO等模型版本及编号](/coursenotes/topics/multimodal-papers-part1/kf_0015_01-11-12.jpg)

- **2021.06 BEiT**（视觉 MIM）→ **2021.11 VLMo**（MoME 架构 + 分阶段训练）→ **2022.06 VL-BEiT**（纯掩码建模做图文）→ **2022.08 BEiT v2**（视觉升级）→ **2022.08 BEiT-3**（MoME 架构扩展至 ViT-G 规模的大一统），此外还有语音方向的 **WavLM**、文档结构化方向的 **LayoutLMv3** 以及通用接口方向的 **MetaLM**。

> 注：由于 ViLT、CLIP、ALBEF 与 VLMo 均属于 Encoder-only 架构，缺少 Transformer Decoder，因此不太适合直接做 Image Captioning 等文本生成任务；这将在下集串讲（BLIP、CoCa、BEiT-3 等）中重点展开。

---

## 要点回顾

- **传统多模态规律**：用 ViT 取代目标检测器降本提速；视觉编码器容量应强于文本编码器，且后端需深层交叉融合。
- **ALBEF 核心**：`12 层 ViT` + `6/6 劈分 BERT`；先用 **ITC** 对齐特征再融合，配合 **Hard Negative Mining** 强化 **ITM**，并用 **EMA 动量模型（MoD）** 生成软伪标签缓解网络图文噪声。
- **VLMo 核心**：**MoME Transformer** 共享 Self-Attention、按模态切换 `V-FFN / L-FFN / VL-FFN`，推理时可在“双塔快速检索”与“融合高精度分类”间自由切换；并通过 **Vision →（冻结 MSA）Language → VL** 三阶段预训练吃透海量单模态语料。
- **局限**：Encoder-only 路线天然缺少文本 Decoder，图像描述生成等生成式任务需要引入 Encoder-Decoder 或混合结构（下集主题）。

## 视频来源

https://www.bilibili.com/video/BV1Vd4y1v77v/
