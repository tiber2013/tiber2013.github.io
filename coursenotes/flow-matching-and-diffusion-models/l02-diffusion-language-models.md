---
title: "第 2 讲 · 扩散语言模型——生成式 AI 的下一场大变革"
description: "Flow Matching 与扩散模型专题合集 中文图文笔记"
---

# Flow Matching and Diffusion Models L02：扩散语言模型——生成式 AI 的下一场大变革

> **Flow Matching 与扩散模型专题合集 · L02** ｜ 12 分钟 ｜ [原视频](https://www.youtube.com/watch?v=8BTOoc0yDVA)

## 核心结论

当前主流大语言模型多采用自回归（Autoregressive）架构，逐 token 从左到右串行预测，存在错误传播、难以显式控制和生成速度慢三大固有瓶颈；相比之下，以 Mercury 为代表的扩散语言模型（Diffusion Language Models）支持迭代精炼与并行采样，生成速度可达每秒 1,000 tokens。早期将扩散模型引入文本的连续空间路线（词嵌入加噪取整或段落潜空间扩散）受制于取整误差或仍需自回归解码器，而离散掩码扩散语言模型（MDLM/MDMs）直接将特殊词元 `[MASK]` 作为吸收态并在离散词表空间执行并行去掩码。配合 RDM、ReMDM 与 LLaDA 的重掩码（remasking）采样策略，离散扩散模型克服了“已预测词元无法改错”的缺陷，其中 LLaDA 8B 在多类基准测试中已可比肩 LLaMA 3 8B 并在反向诗歌补全任务中超越 GPT-4。缩放定律研究表明，尽管单轮训练下掩码扩散模型达到同等验证损失所需算力约为自回归模型的 16 倍，但在数据受限、需要多轮重复训练的真实场景下，扩散模型不易过拟合且在越过临界算力点后实现反超（数据复用效益可持续至约 100 个 epoch，而自回归模型仅约 4 个 epoch）。

---

## 一、自回归模型的三大瓶颈与扩散语言模型的速度优势 [00:00 - 00:52]

当前大多数领先的大语言模型（LLM）都属于**自回归模型（Autoregressive models, ARMs）**：给定输入提示词后，模型每次预测词表上关于下一个 token 的概率分布并采样一个词元，随后将该词元拼接回输入前缀，循环往复地预测后续词元。例如面对数学提问 `"Determine the sum of all the prime numbers between 20 and 30."`，模型会先输出 `"Okay"`，再基于新上下文输出 `"I"`，接着输出 `"need"`，严格按序推进。

![自回归模型（Autoregressive models）逐token生成的流程图，展示LLM根据已有输入逐步预测下一个token的概率分布](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0001_00-00-12.jpg)

> 图注：自回归模型逐 token 生成流程图，展示 LLM 随上下文逐步累积依次预测 `"Okay"`、`"I"`、`"need"` 的候选概率分布变化。

尽管自回归模型取得了巨大成功，其架构本身存在三项显著局限：

1. **错误传播（Error propagation）**：一旦当前 token 预测出错，该错误会被纳入后续全部条件上下文中并持续放大。
2. **控制难度大（Indirect control）**：难以在生成过程中对结构或内容施加直接、细粒度的显式控制。
3. **逐词串行速度慢（Token-by-token generation）**：模型必须等待此前所有 token 生成完毕后才能计算下一个 token，推理并行度受限。

与之相对，**扩散模型（Diffusion models）**天然具备**迭代精炼（iterative refinement）**、**显式控制（explicit control）**与**更快的采样（faster sampling）**能力。在视频展示的对比演示中，面对相同的面向对象编程（OOP）指南生成请求，扩散语言模型 **Mercury**（界面模型标识为 `mercury-coder-small-new`）展现出高达 **1,000 tokens/s** 的生成速度，大幅快于同屏对比的自回归对话模型 Claude（`Claude 3.5 Haiku`）与 ChatGPT。

![Claude、ChatGPT和Mercury三个AI工具对面向对象编程(OOP)的回复界面对比](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0002_00-00-50.jpg)

> 图注：Claude、ChatGPT 与扩散语言模型 Mercury 在撰写面向对象编程（OOP）指南任务中的实时生成界面对比。

---

## 二、早期探索：连续嵌入扩散与段落潜空间扩散 [00:52 - 03:41]

### 2.1 从图像扩散到文本离散化难题

在图像生成领域，扩散模型的工作机制非常直观：先从干净图像出发，通过**正向扩散过程（forward diffusion process）**逐步向像素值注入高斯噪声，直到图像退化为纯高斯噪声；再利用带噪样本训练去噪网络来学习逆过程，从而能够在推理阶段从纯随机噪声出发，经多次迭代去噪恢复出清晰的新图像。

![扩散模型的去噪与加噪过程示意图，展示从纯噪声到清晰图像的逐步生成流程](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0003_00-01-27.jpg)

> 图注：图像扩散模型示意图——黄色箭头表示逐步添加高斯噪声的正向过程，蓝色箭头表示从纯噪声逐步恢复清晰图像的反向去噪过程。

然而，这一思路不能直接套用于文本。语言模型在预处理阶段会通过**分词（Tokenization）**将输入切分为离散词元序列，并映射为词表中的整数 ID（如 `"I'll"` $\to 67504$，`"find"` $\to 1646$，`"a"` $\to 261$，`"way"` $\to 2006$，`"no"` $\to 860$，`"matter"` $\to 7165$，`"what"` $\to 1412$，`"!"` $\to 0$）。离散索引数字之间不具备连续度量意义，直接对其叠加高斯噪声无法成立。

![文本分词示意图，展示句子被切分为词元并映射为对应的数字ID](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0004_00-01-52.jpg)

> 图注：文本分词（Tokenization）示意图，展示句子被切分为词元并各自映射为词表中的离散数字 ID。

### 2.2 连续词嵌入扩散与取整（Rounding）误差

为绕开离散性限制，早期代表工作（如 **Diffusion-LM [Li et al. 2022]**）先将离散 token 映射为连续空间中的**词嵌入（word embeddings）**，把整段文本表示为一个干净的连续嵌入矩阵，随后在词嵌入空间内执行标准的高斯加噪与反向去噪。当去噪得到“干净嵌入”后，再通过**取整（Rounding）**操作把每个连续向量映射回词表中距离最近的 token。

![扩散语言模型从纯噪声到干净嵌入的逐步去噪过程示意图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0005_00-02-30.jpg)

> 图注：Diffusion-LM 的词嵌入级连续扩散流程——在连续嵌入矩阵上执行加噪与去噪，最终通过 Rounding 操作还原为离散文本。

但词元级连续扩散存在明显脆弱性：词嵌入空间中语义相近的词汇往往分布得非常紧凑（例如 `matter` 与 `issue`、`topic` 向量相近）。一旦去噪或 Rounding 步骤出现微小偏差，原始句子中的 `"no matter what!"` 就可能被映射成语义不通的 `"no topic what!"`，破坏整句可读性。

### 2.3 段落级潜空间扩散（Latent Diffusion）

针对词元级嵌入的脆弱性，另一条思路是先用编码器将句子或段落压缩到更高级别的连续潜空间中再做扩散：

- **编码压缩**：给定维度为 $d$、长度为 $n$ 的词嵌入矩阵（尺寸 $d \times n$），经编码器 $E$（Encoder）压缩为固定尺寸（$d \times k$）的连续段落表示（Paragraph embeddings）。
- **潜空间扩散与解码**：在段落潜空间中执行正向加噪与反向去噪，获得去噪后的段落嵌入后，再由**自回归解码器 $D$（Autoregressive Decoder）**将其解码为最终文本。

![扩散模型在文本生成中的架构流程图，展示了从词嵌入到编码器、自回归段落嵌入、解码器以及从纯噪声到干净嵌入的去噪过程](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0007_00-03-19.jpg)

> 图注：段落潜空间扩散架构——经 Encoder $E$ 将 $d \times n$ 词嵌入压缩为 $d \times k$ 段落潜表示以执行扩散去噪，再经自回归 Decoder $D$ 还原文本。

在潜空间中建模语义更丰富的段落单元，有效改善了文本连贯性；但它仍未摆脱**离散词元与连续空间之间的往返转换**，且解码端依旧依赖自回归模型。这促使研究者进一步追问：**能否直接把扩散过程定义在离散文本空间上？**

---

## 三、离散掩码扩散语言模型（MDLM）：原理与重掩码演进 [03:41 - 06:46]

### 3.1 `[MASK]` 吸收态与分类分布插值

要直接在离散空间构造扩散过程，可以先借用“在干净数据与纯噪声之间做线性混合”的直觉。在离散文本中：

- **干净数据 $\mathbf{x}$**：用词表上的 **one-hot 向量**表示一个确定 token，例如词表第 2 个 token 可写为 $\mathbf{x} = [0, 1, \dots, 0]^\top$。
- **纯噪声 $\mathbf{m}$**：引入特殊词元 `[MASK]` 作为纯噪声状态的 one-hot 向量 $\mathbf{m} = [0, 0, \dots, 1]^\top$。在正向扩散中，`[MASK]` 充当**吸收态（absorbing state）**——一旦某个 token 被替换为 `[MASK]`，在随后的所有步骤中都会保持为 `[MASK]`。
- **含噪中间状态 $\mathbf{z}_t$**：对干净向量 $\mathbf{x}$ 与吸收态向量 $\mathbf{m}$ 取权重和为 $1$ 的加权组合，使 $\mathbf{z}_t$ 始终保持为一个合法的**分类概率分布（categorical distribution）**。例如当滑块接近纯噪声端 $1$ 时，对应分布向量 $\mathbf{z}_t = [0.000, 0.007, \dots, 0.993]^\top$，即绝大部分概率质量集中在吸收态 `[MASK]` 上：

$$\mathbf{x} = \begin{bmatrix} 0 \\ 1 \\ \vdots \\ 0 \end{bmatrix}, \quad \mathbf{m} = \begin{bmatrix} 0 \\ 0 \\ \vdots \\ 1 \end{bmatrix}\ (\text{absorbing state } \texttt{[MASK]}), \quad \mathbf{z}_t = \begin{bmatrix} 0.000 \\ 0.007 \\ \vdots \\ 0.993 \end{bmatrix}$$

![扩散模型去噪过程示意图，展示从纯噪声到含噪数据再到干净数据的转换](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0010_00-04-34.jpg)

> 图注：离散空间的加噪与吸收态示意图——$\mathbf{x}$ 为干净 token 的 one-hot 向量，$\mathbf{m}$ 为吸收态 `[MASK]` 向量，$\mathbf{z}_t$ 为权重和为 1 的含噪分类概率分布。

### 3.2 正向掩码、反向去掩码与生成并行性

基于上述概率插值，离散掩码扩散的完整训练与采样流程如下：

1. **正向过程（Forward diffusion）**：从干净文本序列开始，每个正向时间步中各 token 以一定概率转移为 `[MASK]`；到终点时，所有位置均以概率 $1$ 处于 `[MASK]` 状态。
2. **反向过程（Reverse diffusion）**：推理时从全 `[MASK]` 序列起步。每一步去噪中，模型将当前部分掩码的序列作为整体输入，同时为所有仍为 `[MASK]` 的位置预测词表上的概率分布，并从中采样 token 填入。在基础版本中，一旦某位置被去掩码（unmasked），后续步骤便将其固定，仅对剩余 `[MASK]` 位置继续预测，直至全序列重构完成。

将生成过程与自回归模型对比，二者差异尤为明显：自回归模型严格沿从左到右单向阶梯推进；而以 **Masked Diffusion Language Model (MDLM) [Sahoo et al. 2024]** 为代表的掩码扩散模型从全掩码序列出发，支持按更灵活的顺序与并行度逐步填充文本，在**灵活性、并行计算与可控生成**方面具有结构性优势。

![自回归模型与掩码扩散语言模型的注意力掩码矩阵对比图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0011_00-06-01.jpg)

> 图注：自回归模型（严格从左到右阶梯生成）与掩码扩散语言模型（MDLM [Sahoo et al. 2024]）的序列生成次序对比。

### 3.3 “已预测词元锁定”缺陷与重掩码（Remasking）改进

基础掩码扩散模型存在一个关键短板：**一旦某个 token 被去掩码，其在后续步骤中便保持固定（Unmasked tokens stay fixed!）**。如果早期某一步采样出错，模型无法在后续迭代中回改，从而造成错误累积。为恢复迭代纠错能力，近年多项工作提出了在采样过程中**对已预测 token 重新掩码（remask）**的机制：

- **RDM [Zheng et al. 2024]**：在每个时间步为每个 token 引入潜在路由机制（latent routing mechanism），动态决定是否重新掩码并调整。
- **ReMDM [Wang et al. 2025]**：提出一种即插即用的概率性重掩码采样器（plug-and-play sampler with probabilistic remasking），无需重训即可在推理时纠正低质量预测。
- **LLaDA [Nie et al. 2025]**：在生成阶段结合置信度或分块策略（confidence/block strategies）执行重掩码，实现边生成边精炼。

![掩码扩散模型中RDM和ReMDM两种改进方法的要点说明](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0012_00-06-39.jpg)

> 图注：针对“已去掩码 token 固定导致错误累积”问题的改进方案——RDM 的逐 token 潜在路由机制与 ReMDM 的即插即用概率性重掩码采样器。

---

## 四、规模化离散扩散大模型代表：LLaDA 的训练范式与表现 [06:46 - 07:40]

**LLaDA**（Large Language Diffusion with mAsking，出自 **Large Language Diffusion Models [Nie et al. 2025]**）验证了离散掩码扩散模型能够从头按现代大模型范式进行规模化训练。其流程分为三个标准阶段：

1. **预训练（Pre-training）**：对输入序列的所有 token 独立随机施加掩码，掩码比例按均匀分布 $t \sim U(0, 1)$ 采样，训练核心网络（Mask predictor）预测被掩码的词元。
2. **监督微调（Supervised fine-tuning, SFT）**：采用提示—回复（Prompt–Response）成对格式，保持 Prompt 部分不掩码，仅对 Response 部分施加随机掩码，训练 Mask predictor 在给定提示的条件下补全回复。
3. **采样（Sampling）**：从 $t = 1$（Response 全为 `[MASK]`）逐步迭代到 $t = 0$。在中间步中，Mask predictor 预测各掩码位置后，会结合**重掩码（Remask）**策略把部分位置重新置回掩码状态，留待后续步根据更完整的上下文再次精炼，最终得到完整回复。

![LLaDA模型架构流程图，展示预训练、监督微调和采样三个阶段](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0013_00-07-04.jpg)

> 图注：LLaDA 的三阶段工作流——预训练独立随机掩码（$t \sim U(0, 1)$）、SFT 仅对 Response 掩码，以及包含 Remask 迭代精炼的采样过程。

在评估结果上，LLaDA 展现出足以挑战自回归主导地位的能力：

- **上下文学习（In-context learning）**：**LLaDA 8B Base** 在通用任务（MMLU、ARC-C、TruthfulQA）、数学推理（GSM8K、Math）、代码生成（HumanEval、MBPP）及中文评测（CMMLU、C-Eval）上取得了与 **LLaMA 3 8B Base** 相当的综合表现（并显著领先于 LLaMA 2 7B Base）。
- **指令遵循与“反转诅咒”突破**：经 SFT 后，LLaDA 具备出色的指令遵循能力；更值得关注的是，借助非单向的全局双向建模特性，LLaDA 有效克服了自回归模型常见的**反转诅咒（Reversal curse）**，在反向诗歌补全（reverse poem completion）基准测试中超越了 GPT-4。

---

## 五、单轮训练下的缩放定律对比（Scaling Laws） [07:40 - 08:33]

围绕“扩散语言模型是否同样满足良好的规模扩展规律”这一核心问题，**Scaling up Masked Diffusion Models on Text [Nie et al. 2025]** 在**单轮训练（single-epoch training，每条数据仅训练一次）**设定下，对自回归模型（ARMs）与掩码扩散模型（MDMs）进行了系统对比。

在固定计算预算（FLOPs 从 $6 \times 10^{18}$ 到 $1 \times 10^{20}$）时，分别绘制两类模型的验证损失（Validation Loss）随非嵌入参数量（Non-embedding Parameters）变化的曲线，可以看到 ARMs 与 MDMs 均呈现出规则的 U 型曲线，各自存在明确的计算最优参数规模。

![自回归模型与掩码扩散模型的验证损失随非嵌入参数变化对比图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0015_00-08-06.jpg)

> 图注：不同 FLOPs 计算预算下，自回归模型（左）与掩码扩散模型（右）的验证损失随非嵌入参数量变化的缩放曲线对比。

进一步将每个预算下的最优验证损失对计算量（FLOPs）作图可见：MDMs 的最优验证损失同样随算力增长呈现出清晰的**幂律缩放（power-law scaling）**，且曲线下降斜率与 ARMs 基本一致——说明在算力受限且最优化训练的前提下，扩散语言模型拥有与自回归模型同等的可扩展性。然而在单轮训练条件下，**MDMs 达到与 ARMs 相同验证损失大约需要 $16\times$ 的计算量**。

![ARMs与MDMs的验证损失随FLOPs变化的缩放定律对比图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0016_00-08-31.jpg)

> 图注：单轮训练下 ARMs 与 MDMs 的最优验证损失随 FLOPs 变化的幂律缩放对比，MDMs 达到同等损失需约 16 倍算力。

---

## 六、数据受限场景的反超与高数据复用机制 [08:33 - 12:27]

单轮训练假设存在取之不尽的全新数据，但现实大模型训练常常面临**高质量独立语料有限、必须在同一数据集上多轮（multi-epoch）重复训练**的约束。**Diffusion Beats Autoregressive in Data-Constrained Settings [Prabhudesai et al. 2025]** 揭示了扩散语言模型在这一现实设定下的显著反转。

### 6.1 帕累托前沿对比与临界算力点

在仅含 **50M 独立 token（50M unique data）** 的数据受限设定下，研究者对比了两类模型在不同 FLOPs 预算下训练至收敛的帕累托前沿（Pareto Frontier）：

- 在算力较小（重复轮数较少）的初期阶段，自回归模型验证损失更低。
- 但随着在有限数据上重复训练的轮数增加，ARMs 很快触及性能平台期并开始**过拟合（overfit）**，额外算力不再换来损失下降。
- 与此相反，扩散模型随计算预算提升持续改善，未见明显过拟合；一旦总算力跨过**临界算力点（Critical Compute Point）**，扩散模型的验证损失便跌破自回归前沿，实现反超（实验指出将训练数据规模翻倍时，同样的临界反超趋势依然成立）。

![5000万独立数据下扩散模型与自回归模型的帕累托前沿对比图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0017_00-09-08.jpg)

> 图注：50M 独立数据上的帕累托前沿对比——越过 Critical Compute Point 后，扩散模型前沿（橙线）跌破已趋于平台的自回归前沿（蓝线）。

### 6.2 参数量与训练轮数等高线对比

在 **100M 独立 token** 上同时扫描模型参数量（Params）与训练轮数（Epochs），可以更直观地看到两类模型的性能上限差异：

- **单轮算力最优点（1 Epoch）**：ARMs 在 $3\text{M}$ 参数时损失为 $7.07$，明显优于 MDMs 在 $0.68\text{M}$ 参数时的 $10.65$。
- **多轮极限最优损失（Lowest Loss）**：ARMs 在约 $50$ epochs、$144\text{M}$ 参数处取得最低验证损失 **$3.71$**（较单轮基线改进约 $48\%$）；而 MDMs 在 $500$ epochs、$416\text{M}$ 参数处取得了更低的最终损失 **$3.55$**（较单轮基线改进约 $67\%$）。

这表明：**扩散模型更擅长挖掘重复数据的潜能，但需要显著更多的训练轮数与计算预算才能兑现其在数据受限场景下的优势。**

![自回归模型与掩码扩散模型在参数量和训练轮数下的损失等高线对比图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0018_00-10-11.jpg)

> 图注：100M 独立 token 下 ARMs（左）与 MDMs（右）的损失等高线图对比——单轮时 ARMs 更优（$7.07$ vs. $10.65$），但充分多轮训练后 MDMs 达到更低损失（$3.55$ vs. $3.71$）。

### 6.3 机理剖析与 100 Epoch 数据复用容忍度

为何扩散模型在有限数据上表现出更高的数据效率？考虑一个仅包含 4 个 token 的短序列 $x_1, x_2, x_3, x_4$：

- **自回归模型**的训练样本构造方式被严格固定为从左到右的链式条件预测，对一条序列只能提供单一顺序的预测任务。
- **掩码扩散模型**则可以在同一序列上采样出**多种不同的随机掩码子集组合**，迫使模型从任意上下文子集中相互预测其余位置，从而从相同的有限语料中提取出丰富得多的监督信号。

![四个标记为x1到x4的方块序列示意图](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0019_00-11-13.jpg)

> 图注：以四词元序列 $x_1, x_2, x_3, x_4$ 为例说明数据利用差异——ARMs 仅按固定从左到右前缀学习，MDMs 则可从多种掩码组合中学习。

在“验证损失随总训练 token 数变化”的实验中，将真实多轮训练曲线与“假设重复数据与全新数据同等有效”的虚线（Unique Scaling）对比，两类模型对数据重复的耐受极限呈现出巨大鸿沟：

- **自回归模型**（`217M`、`425M`、`724M AR`）：重复训练仅在前约 **4 个 epoch** 内几乎能达到与新数据相当的收益，之后便迅速偏离理想曲线并停滞。
- **扩散模型**：数据重复几乎等同于新数据的有效收益可一直维持到约 **100 个 epoch**，展现出远超自回归架构的数据重复鲁棒性。

![自回归模型验证损失随训练长度变化的实验数据图表](/coursenotes/flow-matching-and-diffusion-models/l02-diffusion-language-models/kf_0020_00-11-38.jpg)

> 图注：自回归模型在多轮重复训练下的验证损失变化——重复训练约至 4 个 epoch 仍接近全新数据（Unique Scaling 虚线），随后快速饱和；视频进一步指出扩散模型可将该临界维持至约 100 个 epoch。

---

## 要点回顾

- **自回归模型的固有局限**：逐 token 串行生成带来错误传播、间接控制困难和生成速度受限三大瓶颈；扩散语言模型（如 Mercury，演示速率达 1,000 tokens/s）通过迭代优化与并行采样突破了这一限制。
- **文本扩散路线的演进**：从离散 ID 映射至连续词嵌入（Diffusion-LM，易受 Rounding 语义偏移误差影响）或编码至段落潜空间（仍依赖自回归解码器），进一步演进到以 `[MASK]` 为吸收态、直接在离散空间加噪与去噪的掩码扩散语言模型（MDLM/MDMs）。
- **重掩码（Remasking）与规模化突破**：RDM、ReMDM 与 LLaDA 通过在采样过程中对已预测 token 进行重掩码，解决了传统掩码扩散无法修改早期错误的问题；LLaDA 8B 在多领域基准上追平 LLaMA 3 8B，并在反向诗歌补全任务上超越 GPT-4，打破反转诅咒。
- **算力与数据的权衡（Scaling vs. Data-Constrained）**：在单轮训练下，MDMs 遵循与 ARMs 相似的幂律缩放斜率，但达到同等验证损失需约 $16\times$ 算力；而在数据受限的多轮训练场景中，ARMs 约在 4 个 epoch 后即迅速饱和并过拟合，而扩散模型的数据复用收益可持续至约 100 个 epoch，在越过临界算力点后取得更低的最终验证损失（如 100M 数据上 $3.55$ 优于 $3.71$）。

---

## 视频来源

https://www.youtube.com/watch?v=8BTOoc0yDVA
