---
title: "第 3 讲 · 一次学懂对比学习：MOCO"
description: "RethinkFun 多模态大模型系列 中文图文笔记"
---

# RethinkFun-一次学懂多模态大模型系列教程 L03：一次学懂对比学习：MOCO

> **RethinkFun 多模态大模型系列 · L03** ｜ 15 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1dtSuY7Evj)

## 核心结论

对比学习是一种无需人工标注标签的无监督表征学习方法，其核心瓶颈在于没有固定 Label 导致样本特征随训练不断变化，因而必须同时满足“负例足够多”和“负例特征高度一致”两个条件。MoCo（Momentum Contrast，动量对比）将对比学习建模为动态字典检索（Dictionary Look-up）问题，利用先进先出队列（Queue）缓存跨 Batch 的海量负样本，使字典规模脱离显存与 Batch Size 的限制。同时，MoCo 引入双编码器设计，Query 编码器按常规梯度下降更新，而 Key 编码器则采用动量系数 $m = 0.999$ 的指数移动平均（EMA）缓慢跟随 Query 编码器更新，从而保证队列中历史负样本特征的高度一致性。在损失函数上采用带温度系数 $\tau$ 的 InfoNCE（等价于 $K+1$ 分类的交叉熵损失），实验证明 MoCo 在队列长度为 $65536$ 时准确率达到 $60.6\%$，显著优于受显存限制的 `end-to-end` 方法与存在特征不一致问题的 `memory bank` 方法。

## 对比学习的核心概念与定义 [00:00 - 02:25]

MoCo（Momentum Contrast，动量对比）是一种经典的对比学习算法，其思想对后续包括多模态大模型在内的许多算法都产生了重要影响。

### 直观理解：宠物店识别猫品种

可以通过一个日常例子理解对比学习的机制：假设你不懂任何猫的品种，来到宠物店后，老板将不同品种的猫关在不同笼子里。你虽然不知道每个笼子里的品种名称，但知道**同一个笼子里的猫属于同一品种（正例），不同笼子里的猫属于不同品种（负例）**。

通过反复观察和比较，你会自行归纳出区分猫品种的关键视觉特征（例如毛发长短、颜色、花纹、脸型等），从而能够判断任意两只猫是否为同一品种。此时只要老板从每个品种中拿出一只猫并告诉你名称，你就能迅速将之前学到的特征表示映射到具体品种标签上，完成分类任务。

![对比学习概念示意图：用四组猫的图片展示正例对（同类相近）与负例对（异类远离）的关系](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0002_00-00-29.jpg)

*图：用四个象限分别代表不同品种的猫，同区域内的样本互为正例对，跨区域的样本互为负例对。*

### 对比学习的正式定义

- **学习范式**：对比学习是一种**无监督学习**，通过构建**正例对（正样本对）**和**负例对（负样本对）**来学习样本的特征表示。
- **优化目标**：在特征空间中，让正例对生成的特征向量距离尽可能**靠近**，让负例对生成的特征向量距离尽可能**远离**。
- **下游应用**：学到高质量的样本特征表示后，在下游任务上只需进行简单的微调（Fine-tuning）即可取得良好效果。

## 正负样本对的自动构造（无监督本质） [02:25 - 04:05]

对比学习之所以属于无监督学习，是因为正负样本对可以通过程序化的方式自动构造，而无需人工逐条打标签。常见模态的构造方式如下：

### 1. 图像领域：实例判别（Instance Discrimination）

对同一张原始图像施加拉伸、旋转等图像数据增强（Data Augmentation）生成新图像。由于语义并未发生改变，增强后的图像与原图像构成**正样本对**；原始图像与数据集中的其他不同图像之间则构成**负样本对**。

![实例判别中正样本对构造的示意图](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0005_00-02-56.jpg)

*图：图像实例判别中，同一只猫经旋转等数据增强后与原图构成正例，与其他猫的图片构成负例。*

### 2. 文本领域：翻译增强（回译）

在大量文本语料中，不同句子之间天然可以视为**负样本对**；为了得到字面表述不同但语义相同的**正样本对**，可以采用翻译增强——将一句话先翻译成另一种语言（如中文译为英文），再翻译回原语言。例如：`"请你务必悬崖勒马。"` $\rightarrow$ `"Please stop before it is too late."` $\rightarrow$ `"请在为时已晚之前停止。"`。

![对比学习中翻译增强构造正样本对的示例](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0006_00-03-10.jpg)

*图：通过“中文—英文—中文”翻译增强自动构造语义一致的正样本对。*

### 3. 多模态领域：图文对（Image-Text Pairs）

在收集到的海量图文配对数据中，每一张图片与其自身的文本描述自然组成**正样本对**（例如落叶图片配“深秋的路边满是落叶。”），而该图片与其他图片对应的文本（如“落日染红了天边。”、“大街上车水马龙。”）则构成**负样本对**。

![对比学习中图文对正负样本构造示意图](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0007_00-04-09.jpg)

*图：多模态场景下基于图文匹配关系构造正例与负例。*

## 对比学习的训练难点与两大核心要求 [04:05 - 06:52]

### 难点根源：没有固定的 Label

传统监督学习拥有固定不变的 Label，模型不断调整参数使输出逼近目标标签即可。但在对比学习中，互相拉近或推远的两个向量均由当前正在训练的模型生成；随着模型参数每一步的更新，**同一个样本在不同训练阶段生成的特征向量也在一直变化**。因此对比学习没有固定的 Label，一切都是在动态变化中调整的。

### 问题一：Batch Size 过小与显存限制的矛盾

当一个 Batch 内样本较少（例如只有 1 个正样本对和 3 个负样本对）时，模型可以在当前特征空间（示意为一个圆）中将这几个样本分开到合适位置。但到了下一个 Batch，由于模型看不到上一个 Batch 的样本，新分配的特征空间位置很可能与之前 Batch 中已分配的位置发生重合，导致本应远离的非正例样本在特征空间中距离过近。理想情况是每次用全部样本一起训练，但受限于显存容量，Batch Size 不可能无限增大。

![对比学习因无固定Label导致Batch Size过小问题的示意图](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0009_00-05-07.jpg)

*图：Batch Size 过小时，不同 Batch 独立优化易导致特征空间位置冲突。*

### 问题二：简单跨 Batch 积累导致特征不一致

另一种思路是在内存中缓存之前 Batch 生成的负样本特征向量，在计算 Loss 时这些缓存向量不记录梯度、不参与反向传播，从而不会额外占用大量显存梯度空间。但这种做法会引发新的问题：模型参数随着训练一直在演变，每个历史 Batch 的特征向量是由当时不同状态的旧模型生成的，**用过去旧模型生成的特征来约束当前新模型，会导致特征空间基准不一致，负样本失去训练意义**。

![对比学习没有固定Label的幻灯片，提出问题二：不同Batch模型不同导致生成特征不同，负样本没有意义，配有相同的Batch堆叠示意图](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0011_00-06-20.jpg)

*图：直接堆叠多个历史 Batch 的负样本时，因各 Batch 对应的编码器参数不同，生成的特征缺少一致性。*

### 对比学习的两个核心要求

综合上述两个矛盾，对比学习要取得理想效果，必须同时满足以下两个要求：

- **要求一：负例要尽可能多**——在特征空间内提供足够充分的对比对象，帮助模型把不同样本区分开。
- **要求二：负例要尽可能一致**——负样本特征最好由同一个模型生成，或由参数变化极其缓慢、差异极小的模型生成。

## MoCo 的核心思想与动量编码器架构 [06:52 - 10:18]

MoCo 论文全称为 *Momentum Contrast for Unsupervised Visual Representation Learning*（基于动量对比的无监督视觉表示学习），作者为 Kaiming He、Haoqi Fan、Yuxin Wu、Saining Xie、Ross Girshick（Facebook AI Research, FAIR）。MoCo 从**字典检索（Dictionary Look-up）**的角度重新审视对比学习：每次给定一个查询样本（Query）及编码后的查询向量 $q$，字典中存放着大量键向量（Keys：$k_0, k_1, k_2, \dots$），其中只有 1 个与 $q$ 对应的正样本，其余皆为负样本，训练任务就是在海量字典条目中检索出唯一匹配的正样本。

![MoCo论文首页，包含标题、作者、摘要及动量对比学习的基础架构示意图](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0013_00-07-04.jpg)

*图：MoCo 论文首页及基于“动态队列 + 动量编码器”的字典检索基础架构。*

### 指数移动平均（EMA）原理

为了保证跨 Batch 负样本的特征一致性，MoCo 引入了“动量”机制，即**指数移动平均（Exponential Moving Average, EMA）**。视频以股票分析中的均线作类比：股票每日价格波动剧烈，而 EMA 均线能过滤短期剧烈波动，反映长期平滑趋势。其公式为：

$$
EMA_t = \alpha \cdot EMA_{t-1} + (1 - \alpha) \cdot X_t
$$

其中 $X_t$ 为当前时刻的观察值，$\alpha$ 为动量系数（在 MoCo 中设为 $0.999$）。从公式可以看出，当前时刻的结果绝大部分取决于上一时刻自身的值（权重 $0.999$），受当前新观察值的影响极小（权重 $0.001$），因此演进过程非常稳定。

![指数移动平均(EMA)的公式及其在股票K线图上的应用示例](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0014_00-07-19.jpg)

*图：EMA 计算公式及其对价格剧烈波动的平滑跟踪效果。*

### MoCo 双编码器与队列架构

MoCo 通过**动态队列**与**双编码器动量更新**同时满足了对比学习的两大要求：

1. **动态队列（Queue）解决“负例多”**：维护一个专门的队列存放大量历史负样本编码结果 $k_0, k_1, k_2, \dots$，每个 Batch 产生的新编码特征入队、最早的特征出队，使负样本数量与单卡 Batch Size 解耦。
2. **双编码器 + 动量更新解决“负例一致”**：
   - **Query Encoder**：实际参与梯度优化的主干编码器，每个 Batch 根据 Contrastive Loss 通过优化器更新参数 $\theta_q$。
   - **Momentum Encoder（Key 编码器）**：
     1. 训练初始化时，直接从 Query Encoder 复制参数；
     2. 每个 Batch 不进行反向传播梯度更新，而是利用 Query Encoder 更新后的最新参数 $\theta_q^t$ 按 EMA 公式进行动量更新：

$$
\theta_k^t = 0.999 \cdot \theta_k^{t-1} + 0.001 \cdot \theta_q^t
$$

由于队列中的大量负样本向量全部由 Momentum Encoder 生成，它既跟随了 Query Encoder 的长期优化趋势，又保证了相邻 Batch 之间编码器参数变化微弱，使得队列中的负样本在数量和特征一致性上均能满足高效对比学习的要求。

![MoCo完整做法架构图，包含Query Encoder、Momentum Encoder、Queue及参数动量更新公式](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0015_00-08-18.jpg)

*图：MoCo 完整架构图，展示了 Query Encoder 的优化器更新路径与 Momentum Encoder 的动量更新公式。*

## InfoNCE 损失函数与温度系数解析 [10:18 - 11:56]

### InfoNCE 损失函数

MoCo 采用 InfoNCE 作为对比学习的损失函数，其形式如下：

$$
Loss_q = -\log \frac{\exp(q \cdot k_+ / \tau)}{\sum_{i=0}^{K} \exp(q \cdot k_i / \tau)}
$$

- **余弦相似度**：由于向量 $q$ 和 $k_i$ 在计算前均已归一化，因此点积 $q \cdot k_i$ 等价于两个特征向量之间的余弦相似度。
- **交叉熵本质**：真数部分是一个标准的 Softmax 形式——分子为查询向量 $q$ 与唯一正样本 $k_+$ 相似度的指数函数 $\exp(q \cdot k_+ / \tau)$，分母为 $1$ 个正样本和队列中 $K$ 个负样本（共 $K+1$ 个样本）的对应指数项之和；外层再取负对数 $-\log(\cdot)$。这等价于一个**共 $K+1$ 个类别、目标类别为正样本的交叉熵损失（Cross-Entropy Loss）**。

### 温度系数 $\tau$ 的作用

公式中的超参数 $\tau$ 称为**温度系数**，用于调节 Softmax 输出概率分布的平滑程度：

- **$\tau$ 越大（温度变高）**：Softmax 之后各类别的概率差别**越小**，分布更平缓；
- **$\tau$ 越小（温度变低）**：Softmax 之后各类别的概率差别**越大**，分布更尖锐。

以三个得分值 $X=1, Y=2, Z=3$ 为例：当 $\tau = 1$ 时为标准 Softmax；将温度调低至 $\tau = 0.5$ 时，最大值 $Z$ 与其余两项的概率差距被显著拉大；将温度调高至 $\tau = 2$ 时，三者之间的概率差距则明显缩小。

![InfoNCE损失函数公式及温度系数τ对softmax概率分布影响的柱状图对比](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0016_00-10-29.jpg)

*图：InfoNCE 损失函数公式及温度系数 $\tau \in \{0.5, 1, 2\}$ 对 Softmax 概率分布的影响对比。*

## MoCo 算法伪代码全流程解析 [11:56 - 13:13]

视频逐行讲解了 MoCo 原论文中给出的 PyTorch 风格伪代码（`Algorithm 1`）：

```python
# f_q, f_k: encoder networks for query and key
# queue: dictionary as a queue of K keys (CxK)
# m: momentum
# t: temperature

f_k.params = f_q.params  # initialize
for x in loader:  # load a minibatch x with N samples
    x_q = aug(x)  # a randomly augmented version
    x_k = aug(x)  # another randomly augmented version

    q = f_q.forward(x_q)  # queries: NxC
    k = f_k.forward(x_k)  # keys: NxC
    k = k.detach()  # no gradient to keys

    # positive logits: Nx1
    l_pos = bmm(q.view(N, 1, C), k.view(N, C, 1))

    # negative logits: NxK
    l_neg = mm(q.view(N, C), queue.view(C, K))

    # logits: Nx(1+K)
    logits = cat([l_pos, l_neg], dim=1)

    # contrastive loss, Eqn.(1)
    labels = zeros(N)  # positives are the 0-th
    loss = CrossEntropyLoss(logits/t, labels)

    # SGD update: query network
    loss.backward()
    update(f_q.params)

    # momentum update: key network
    f_k.params = m*f_k.params+(1-m)*f_q.params

    # update dictionary
    enqueue(queue, k)  # enqueue the current minibatch
    dequeue(queue)  # dequeue the earliest minibatch
```

![MoCo算法的PyTorch风格伪代码，展示动量更新、队列管理和对比损失计算流程](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0017_00-12-12.jpg)

*图：MoCo 算法的 PyTorch 风格伪代码（`bmm` 表示批量矩阵乘法，`mm` 表示矩阵乘法，`cat` 表示张量拼接）。*

伪代码核心流程可以拆解为以下五步：

1. **初始化与双视图增强**：用 Query 网络参数 `f_q.params` 初始化 Key 网络参数 `f_k.params`。每次从数据加载器读取一个包含 $N$ 个样本的 minibatch `x`，分别做两次随机数据增强 `aug(x)`，得到互为正样本对的 `x_q` 和 `x_k`。
2. **前向编码与截断梯度**：`x_q` 送入 `f_q` 得到形状为 $N \times C$ 的查询特征 `q`；`x_k` 送入 `f_k` 得到形状为 $N \times C$ 的键特征 `k`，并通过 `k = k.detach()` 将其从计算图中剥离，避免反向传播更新 `f_k`。
3. **计算正负样本 Logits**：
   - 使用批量矩阵乘法 `bmm` 计算每个查询向量与自身正样本键向量的相似度 `l_pos`（形状 $N \times 1$）；
   - 使用矩阵乘法 `mm` 计算查询特征与队列中 $K$ 个负样本特征（形状 $C \times K$）的相似度 `l_neg`（形状 $N \times K$）；
   - 沿第 1 维拼接得到形状为 $N \times (1 + K)$ 的 `logits`。
4. **计算损失并更新双编码器**：因为正例相似度被拼接在第 `0` 个位置，所以构造全零标签 `labels = zeros(N)`，将除以温度系数 `t` 后的 `logits/t` 输入 `CrossEntropyLoss` 计算损失；先反向传播并优化更新 `f_q.params`，再使用动量公式 `m * f_k.params + (1 - m) * f_q.params` 更新 `f_k.params`。
5. **维护负样本队列**：调用 `enqueue(queue, k)` 将当前 minibatch 的特征入队，同时调用 `dequeue(queue)` 将队列中最早入队的 minibatch 特征移除。

## 实验对比与动量系数消融分析 [13:13 - 14:38]

视频展示了论文中的两组关键实验，分别验证了**队列扩充负样本**与**动量更新机制**的有效性：

### 1. 不同负样本规模 $K$ 下的三种方法对比

对比了 `end-to-end`、`memory bank` 和 `MoCo` 三种方案在不同 $K$ 值下的准确率表现：

- **`end-to-end`（端到端）**：不借助队列缓存，完全依靠显存内的 Batch 样本构造负例。虽然小规模下准确率尚可（$K=256$ 时 $54.9\%$，$K=512$ 时 $56.3\%$，$K=1024$ 时 $57.3\%$），但受限于显卡显存上限，负样本数最多只能增至 $K = 1024$ 后便无法继续扩展。
- **`memory bank`**：使用缓存库记录大量历史负样本，可以将 $K$ 扩展至 $65536$，但由于缺乏动量模型，不同 Batch 的负样本特征由不同参数版本的模型生成、彼此不一致，导致整体精度偏低（从 $K=256$ 的 $50.0\%$ 升至 $K=65536$ 的 $58.0\%$）。
- **`MoCo`**：既利用队列将负样本数量扩充到 $K = 65536$，又依靠动量编码器保持特征空间一致，准确率随 $K$ 增大持续上升，从 $K=256$ 的 $54.7\%$ 稳步提升至 $K=65536$ 时的 **$60.6\%$**，显著高于另外两种方法。

### 2. 动量系数 $m$ 的消融实验

作者进一步测试了不同动量系数 $m$ 对准确率的影响：

| 动量系数 $m$ | $0$ | $0.9$ | $0.99$ | $0.999$ | $0.9999$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 准确率（%） | `fail` | $55.2$ | $57.8$ | **$59.0$** | $58.9$ |

- 当 $m = 0$ 时（相当于每个 Batch 直接用最新训练的 Query 编码器作为 Key 编码器，没有任何动量平滑），损失剧烈震荡而**无法完成训练（`fail`）**；
- 当动量系数取较大的 $0.999$ 时，模型收敛稳定并取得最高准确率 **$59.0\%$**，直接证明了动量编码器在保证负例特征一致性上的关键作用。

![MoCo实验结果：不同队列大小K下三种方法准确率对比折线图及动量m值对准确率影响的表格](/coursenotes/rethinkfun-multimodal-llms/l03-moco/kf_0018_00-13-25.jpg)

*图：左图为不同队列大小 $K$ 下 `end-to-end`、`memory bank` 与 `MoCo` 的准确率对比；右表为不同动量系数 $m$ 对准确率影响的消融结果。*

## 要点回顾

- **对比学习本质**：一种无监督表示学习方法，通过自动构造正负样本对（图像实例判别、文本翻译增强、多模态图文对），在特征空间中拉近正例、推远负例，方便下游微调。
- **核心训练瓶颈**：没有固定 Label 导致样本特征不断变化，要求训练时必须同时做到**负例足够多**且**负例特征足够一致**。
- **MoCo 两大关键设计**：
  - **动态队列（Queue）**：缓存多个历史 Batch 的键向量，使负样本数量 $K$ 突破单卡显存和 Batch Size 的限制；
  - **动量编码器（Momentum Encoder）**：从 Query 编码器初始化，训练中不计算梯度，而是以 $m = 0.999$ 的 EMA 方式缓慢平滑更新，确保队列中的历史负样本特征高度一致。
- **损失与实现**：采用带温度系数 $\tau$ 的 InfoNCE 损失函数（等价于 $K+1$ 分类交叉熵）；实现时需对 Key 特征执行 `detach()` 截断梯度，并在更新 Query 网络后执行动量更新与队列入队/出队操作。
- **实验验证**：MoCo 在 $K=65536$ 时准确率达到 $60.6\%$，优于 `end-to-end` 与 `memory bank`；消融实验表明 $m=0$ 会导致训练失败，而 $m=0.999$ 时效果最佳（$59.0\%$）。

## 视频来源

https://www.bilibili.com/video/BV1dtSuY7Evj
