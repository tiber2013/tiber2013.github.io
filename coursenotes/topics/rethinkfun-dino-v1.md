---
title: "RethinkFun-DINO L01：DINO v1 算法讲解"
description: "RethinkFun-DINO L01：DINO v1 算法讲解 — 专题视频中文图文笔记"
---

# RethinkFun-DINO L01：DINO v1 算法讲解

> **专题视频笔记** ｜ RethinkFun ｜ 23 分钟 ｜ [原视频](https://www.bilibili.com/video/BV18AULBjED6)

## 核心结论

DINO（**self-di**stillation with **no** labels）是一种无需人工标签、也不依赖负样本和大 batch size 的视觉自监督预训练框架，核心论文为 *Emerging Properties in Self-Supervised Vision Transformers*。它通过 **Multi-Crop 多尺度裁剪**与**学生-教师（Student-Teacher）自蒸馏结构**，迫使仅接收局部视图的学生网络去匹配接收全局视图的教师网络输出，从而学会高级语义特征。为解决无预训练教师网络导致的**模型坍塌（Model Collapse）**问题，DINO 联合采用**动量更新教师网络**、**中心化（Centering）**与**温度尖锐化（Sharpening）**三种机制稳定训练。实验表明，DINO 与 Vision Transformer（ViT）结合后特征纯度极高（无参数 $k$-NN 评估逼近线性探测精度），减小 patch 尺寸可进一步大幅提升性能，并会在自注意力图中自然涌现出无监督物体分割能力。

---

## 一、研究动机：自监督学习与 ViT 的预训练瓶颈 [00:00 - 05:48]

DINO 的名字取自 **self-di**stillation with **no** labels 中的 **DI** 与 **NO**，旨在不借助任何标签或大量负样本的前提下，训练出高质量的视觉特征提取器。作者在论文 *Emerging Properties in Self-Supervised Vision Transformers* 中指出，Transformer 虽在自然语言处理（NLP）领域以压倒性优势取代了 RNN/LSTM，但在计算机视觉（CV）中，早期 ViT 仅表现得与卷积神经网络（CNN）“能打”，并未形成代差优势。作者认为瓶颈不在 Transformer 架构本身，而在于**预训练方式**。

![DINO 论文首页，展示自监督 ViT 中涌现的注意力图可实现无监督目标分割的示例](/coursenotes/topics/rethinkfun-dino-v1/kf_0002_00-00-56.jpg)
*图注：DINO 论文首页及 Figure 1（使用 $8\times 8$ patch 的自监督 ViT 最后一层 `[CLS]` token 注意力图在无标签条件下自动聚焦前景物体）。*

从 Yann LeCun（杨立昆）经典的“蛋糕图”可以直观理解不同训练范式的监督信号密度差异：
- **强化学习（蛋糕上的樱桃）**：仅提供稀疏的标量奖励（好或不好），每个样本仅含极少 bit 的信息。
- **监督学习（蛋糕外层的糖霜）**：依赖人工标注的类别或少量数值（如猫狗二分类标签），单个样本通常只提供 $10 \to 10{,}000$ bits 信息，模型很难仅凭二元标签真正理解物体本质。
- **自监督 / 无监督预测学习（整个蛋糕主体）**：利用输入本身的任意部分去预测其余部分，所有输入均可转化为监督信号（每个样本包含数百万 bits 信息），且无需人工标注、训练数据规模充足。

![用蛋糕图类比强化学习、监督学习和自监督学习的监督信息差异](/coursenotes/topics/rethinkfun-dino-v1/kf_0003_00-01-39.jpg)
*图注：Yann LeCun 蛋糕图对比强化学习（奖励值）、监督学习（有限类别信号）与自监督学习（所有输入信号）的信息量差异。*

具体到 Transformer 在两大领域的训练范式对比：NLP 侧的 BERT 采用掩码语言建模（MLM，随机隐藏词让模型猜）和下一句预测（NSP），GPT 采用自回归语言建模（根据前文 token 预测下一个 token），二者均属于数据量大、监督信息丰富的**自监督学习**；而早期 ViT 仍沿用 ImageNet 与 JFT 数据集上的**有监督分类预训练**，数据与监督信号均受限。

![Transformer架构下NLP与CV领域不同模型的训练方式对比](/coursenotes/topics/rethinkfun-dino-v1/kf_0005_00-03-25.jpg)
*图注：Transformer 架构下 NLP（BERT/GPT 自监督预训练）与 CV（ViT 有监督预训练）的训练范式对比。*

在 DINO 之前，CV 领域也尝试过基于**实例判别（Instance Discrimination）**的对比学习：将每张图像视为独立类别，以同一图像经数据增强得到的视图作为**正例**、其余图像作为**负例**，迫使模型在数据增强不变性下拉近正例、推远负例。然而这类对比学习强依赖足够大的 batch size 以提供**大量负例**，训练成本与复杂度较高。DINO 转而探索无需标签、也无需构造负样本的自蒸馏方案。

![实例判别（Instance Discrimination）示意图，展示正例与负例的对比学习机制](/coursenotes/topics/rethinkfun-dino-v1/kf_0007_00-05-41.jpg)
*图注：实例判别（Instance Discrimination）对比学习示意图，需借助大量负例才能学到良好表征。*

---

## 二、DINO 核心架构与 Multi-Crop 训练策略 [05:48 - 08:29]

DINO 通过多尺度局部-全局视图对齐来构建无监督学习信号，整体训练流程由 **Multi-Crop 增强**、**双分支相同网络**以及**跨视图交叉熵损失**三部分组成：

1. **Multi-Crop 数据裁剪与增强**：对同一张原始图像裁剪出 **2 张全局视图**（尺寸 $224 \times 224$，占原图面积 $> 50\%$）和 **8 张局部视图**（尺寸 $96 \times 96$，占原图面积 $< 50\%$），并对所有裁剪视图施加灰度、色彩调整、水平翻转等图像增强。
2. **双流同构网络（Student & Teacher）**：学生网络（Student）与教师网络（Teacher）结构完全相同，均由两部分构成：
   - **Backbone**：可为 ViT 或 ResNet 等任意可输出全局图像表征的骨干网络；
   - **投影头与 Softmax**：Backbone 之后连接 **3 层全连接投影层**，将特征映射至同一 $65536$ 维向量空间，最后经 Softmax 将 logits 转化为概率分布。
3. **局部推断全局的交叉熵目标**：2 张全局视图同时输入 Teacher 与 Student，8 张局部视图仅输入 Student，最终对双方输出的 $65536$ 维概率分布计算**交叉熵损失（Cross-Entropy Loss）**。需要注意的是，对于全局视图，**Student 与 Teacher 必须使用不同全局视图的输出计算损失**。这样一来，只看到局部碎片的学生网络为了对齐看到全局图像的教师网络输出，就必须学会从局部推理整体语义，进而提取出高级语义特征。

![DINO模型架构中增加的交叉熵损失计算部分](/coursenotes/topics/rethinkfun-dino-v1/kf_0010_00-07-35.jpg)
*图注：DINO 双分支架构、Multi-Crop 输入策略（$96\times 96 <50\%$ 仅进 Student，$224\times 224 >50\%$ 同时进双方）及 $65536$ 维交叉熵损失计算流程。*

---

## 三、模型坍塌问题与三大防坍塌机制 [08:29 - 15:02]

### 3.1 为什么直接训练会发生模型坍塌？

在传统知识蒸馏中，教师网络是预先训练好的大模型，负责将知识迁移给学生网络；而在 DINO 中，Student 与 Teacher **结构完全相同且均为随机初始化**。若直接通过最小化交叉熵损失联合训练，网络会迅速找到一条平凡“捷径”：无论输入什么图片，Student 和 Teacher 的 Softmax 输出都恒定为某 1 个维度为 $1$、其余 $65535$ 个维度为 $0$ 的常向量，此时交叉熵损失直接降为 $0$，模型无法学到任何有效图像表征——这一现象称为**模型坍塌（Model Collapse）**。

![DINO模型架构示意图及模型坍塌风险提示](/coursenotes/topics/rethinkfun-dino-v1/kf_0011_00-09-29.jpg)
*图注：同构双网络直接自蒸馏极易触发模型坍塌（输出退化为与输入无关的常分布）。*

### 3.2 防止模型坍塌的三种协同机制

为彻底消除坍塌，DINO 设计了三项互相配合的策略：

#### 1. 非对称架构：停止梯度与动量更新 Teacher（EMA）

Teacher 不通过损失函数反向传播更新梯度（**不回传梯度**），仅 Student 通过交叉熵损失的反向传播更新参数。Teacher 的权重 $\theta_t$ 由自身历史权重与 Student 当前权重 $\theta_s$ 通过指数移动平均（动量更新）得到：

$$
\theta_t \leftarrow \lambda \theta_t + (1 - \lambda)\theta_s
$$

其中动量系数 $\lambda$ 在训练过程中由 $0.996$ 逐步增大至 $1$。由于 $\lambda$ 极其接近 $1$，Teacher 每次仅吸收极少量的 Student 更新，从而能为 Student 提供平滑稳定的监督信号；作者还发现，在整个训练过程中，Teacher 的表征性能始终优于 Student。

![DINO模型架构图，展示Student与Teacher网络结构、多裁剪输入及动量更新机制](/coursenotes/topics/rethinkfun-dino-v1/kf_0012_00-11-00.jpg)
*图注：DINO 通过截断 Teacher 梯度并采用动量公式 $\lambda\theta_t + (1-\lambda)\theta_s = \theta_t$ 更新 Teacher 参数，构成非对称蒸馏。*

#### 2. 中心化（Centering）

仅靠非对称更新仍可能出现“某一个固定输出维度在所有样本上始终极大”的坍塌。**中心化**通过在 Teacher 的投影层输出后减去一个历史均值向量 $c$（逐维度减均值），抑制固定偏置维度主导输出。均值向量 $c$ 同样采用动量更新：

$$
c \leftarrow m c + (1 - m)\frac{1}{B}\sum_{i=1}^{B} g_{\theta_t}(x_i), \qquad t = t - c
$$

其中 $m$ 为中心动量系数，$B$ 为 batch size，$g_{\theta_t}(x_i)$ 为 Teacher 在中心化前的输出向量（记作 $t$）。

#### 3. 尖锐化（Sharpening）

中心化虽然消除了单维独大的坍塌，但可能引发另一种退化——所有维度输出几乎相等的**均匀分布**，同样学不到判别信息。为此，DINO 在 Softmax 中引入**温度系数（Temperature）$t$** 进行尖锐化处理：

$$
\text{标准 Softmax: } p(x_i) = \frac{e^{x_i}}{\sum_{j=1}^n e^{x_j}}, \qquad \text{带温度系数 Softmax: } p(x_i) = \frac{e^{x_i / t}}{\sum_{j=1}^n e^{x_j / t}}
$$

当 $t=1.0$ 时退化为标准 Softmax；$t$ 越小（如 $T=0.1$），输出概率分布越尖锐，几乎全部概率集中到最大值位置；$t$ 越大（如 $T=10.0$），概率分布越趋向均匀。

![不同温度系数(T=0.1, 1.0, 10.0)下的Softmax概率分布对比图](/coursenotes/topics/rethinkfun-dino-v1/kf_0014_00-12-54.jpg)
*图注：示例 logits 在不同温度系数（$T=0.1, 1.0, 10.0$）下的 Softmax 概率分布对比，温度越小分布越尖锐。*

在 DINO 的实际设置中，Teacher 的 Softmax 温度系数设为 $0.04 \sim 0.07$（训练过程中逐步增大），Student 的 Softmax 温度系数设为 $0.1$。Teacher 使用更低的温度，输出高置信度的尖锐硬目标，从而与中心化形成制衡：中心化防止某维长期独占，尖锐化防止输出趋同为均匀分布，迫使 Student 必须明确选择最具语义代表性的特征维度。

![DINO模型的学生网络与教师网络架构及防止模型塌陷的三种方法](/coursenotes/topics/rethinkfun-dino-v1/kf_0015_00-14-25.jpg)
*图注：DINO 防止模型坍塌的完整架构图：1. 非对称动量更新 Teacher；2. Teacher 端 Centering 中心化；3. 双方温度系数设置（Student $t=0.1$，Teacher $t:0.04\text{--}0.07$）实现尖锐化。*

---

## 四、DINO 核心算法 PyTorch 伪代码解析 [15:02 - 16:31]

论文给出了不含 Multi-Crop 的双视图版 DINO 核心 PyTorch 伪代码（Algorithm 1），清晰展示了前向计算、对称损失、参数动量更新及 Centering + Sharpening 的实现细节：

```python
# gs, gt: student and teacher networks
# C: center (K)
# tps, tpt: student and teacher temperatures
# l, m: network and center momentum rates
gt.params = gs.params
for x in loader: # load a minibatch x with n samples
  x1, x2 = augment(x), augment(x) # random views
  s1, s2 = gs(x1), gs(x2) # student output n-by-K
  t1, t2 = gt(x1), gt(x2) # teacher output n-by-K
  loss = H(t1, s2)/2 + H(t2, s1)/2
  loss.backward() # back-propagate
  # student, teacher and center updates
  update(gs) # SGD
  gt.params = l*gt.params + (1-l)*gs.params
  C = m*C + (1-m)*cat([t1, t2]).mean(dim=0)

def H(t, s):
  t = t.detach() # stop gradient
  s = softmax(s / tps, dim=1)
  t = softmax((t - C) / tpt, dim=1) # center + sharpen
  return - (t * log(s)).sum(dim=1).mean()
```

伪代码关键步骤拆解：
1. **初始化与视图生成**：先同步 `gt.params = gs.params`；对每个 minibatch 生成两个随机增强视图 `x1, x2`，分别送入 `gs` 与 `gt` 得到 $n \times K$ 维 logits。
2. **交叉视图对称损失**：计算 `H(t1, s2)/2 + H(t2, s1)/2`，即永远用教师在视图 1 上的输出去指导学生在视图 2 上的输出（反之亦然），避免同视图直接对齐。
3. **梯度与动量分离更新**：反向传播后仅用优化器更新 `gs`；随后用动量率 `l` 更新教师参数 `gt.params`，并用动量率 `m` 对当前 batch 教师输出均值 `cat([t1, t2]).mean(dim=0)` 更新中心向量 `C`。
4. **损失函数 `H(t, s)` 内部**：首先通过 `t.detach()` 阻断教师网络梯度回传；学生输出仅除以温度 `tps`（论文设为 $0.1$）做 Softmax；教师输出先减去 `C` 完成中心化，再除以温度 `tpt` 完成尖锐化后做 Softmax，最终返回交叉熵均值。

![DINO算法的PyTorch伪代码实现（不含多裁剪）](/coursenotes/topics/rethinkfun-dino-v1/kf_0016_00-15-10.jpg)
*图注：论文 Algorithm 1 给出的 DINO PyTorch 伪代码（不含 Multi-Crop 版本）。*

---

## 五、ViT Backbone 架构与推理阶段的特征提取 [16:31 - 17:43]

当采用 Vision Transformer（ViT）作为 DINO 的 Backbone 时，图像首先被拆分为固定大小的 patch（如 $16\times 16$ 或 $8\times 8$），展平后经过线性映射得到 patch embedding，并与位置编码（Position Embedding）相加。在所有 patch token 序列最前端，还会拼接一个可学习的 `[CLS]` token，用于汇聚整张图片的全局信息。

序列输入包含 $L$ 层的 Transformer Encoder（每层由 LayerNorm、Multi-Head Attention、残差连接及 Norm、MLP、残差连接组成）进行编码后，取出**最后一层 `[CLS]` token 的输出特征**作为 Backbone 的输出。

![Vision Transformer (ViT) 的网络结构及Transformer Encoder内部模块](/coursenotes/topics/rethinkfun-dino-v1/kf_0017_00-16-41.jpg)
*图注：Vision Transformer（ViT）网络结构与 Transformer Encoder 内部残差模块。*

需要特别区分**训练阶段**与**推理/下游使用阶段**的结构差异：
- **DINO 训练阶段**：在 ViT Backbone 输出的 `[CLS]` 特征之后，拼接 3 层 MLP 投影层和 Softmax（$65536$ 维）以完成自蒸馏对齐。
- **训练完成后（特征提取与下游任务）**：直接丢弃后面的 3 层 MLP 投影层与 Softmax，仅保留 ViT Backbone 输出的 `[CLS]` 特征作为整张图片的全局表征。

---

## 六、模型评估、Patch 尺度影响与涌现分割特性 [17:43 - 22:36]

### 6.1 无参数 $k$-NN 评估与架构性能对比

在 DINO 之前，评估预训练模型主要有两种方式：**线性分类器（Linear Probing）**（冻结骨干参数，只训练线性分类头）和**全量参数微调**。DINO 作者指出这两种方法都引入了可学习参数且受超参数设置影响，无法最纯粹地反映特征质量，因此引入了**无任何训练参数的 $k$-NN 分类器**：直接提取全部训练集图片的特征向量与待测图片特征向量计算相似度，找出最相似的 $k$ 张训练图片并按其标签投票分类。

![DINO 模型与其他自监督学习方法的性能评估对比表格](/coursenotes/topics/rethinkfun-dino-v1/kf_0018_00-18-12.jpg)
*图注：三种模型评估方式及 DINO 与其他自监督方法在 RN50、ViT-S、ViT-B 等不同架构及 patch size 下的 Linear 与 $k$-NN 准确率对比。*

从实验对比表中可以得出四项关键结论：
1. **在 `RN50` 上表现最优但差距有限**：当骨干同为 ResNet-50（23M 参数，$1237\text{ im/s}$）时，DINO 取得 Linear $75.3\%$（与 SwAV 持平）与 $k$-NN $67.5\%$（高于 SwAV 的 $65.7\%$、DCv2 的 $67.1\%$ 和 BYOL 的 $64.8\%$），为自监督方法最优，但各方法间差距并不悬殊。
2. **与 `ViT-S` 结合性能跃升**：当骨干替换为 ViT-S（21M 参数，$1007\text{ im/s}$）时，DINO 达到 Linear $77.0\%$、$k$-NN $74.5\%$，大幅超越同样迁移到 ViT-S 的 $\text{SwAV}^*$（$73.5\%$ / $66.3\%$）、$\text{MoCov2}^*$（$72.7\%$ / $64.4\%$）和 $\text{BYOL}^*$（$71.4\%$ / $66.6\%$）。
3. **Linear 与 $k$-NN 精度高度接近**：DINO + ViT-S 的 $k$-NN 准确率（$74.5\%$）非常接近线性分类器精度（$77.0\%$），这一高纯度特征性质在 ResNet-50 上并不存在（ResNet-50 两者相差近 $8$ 个百分点）。
4. **减小 Patch Size 带来显著增益与算力权衡**：将 patch 从 $16\times 16$ 缩小到 $8\times 8$ 可大幅提升表征精度——参数仅 21M 的 `ViT-S/8`（Linear $79.7\%$、$k$-NN $78.3\%$）甚至超越了参数量 85M 的 `ViT-B/16`（Linear $78.2\%$、$k$-NN $76.1\%$），而 `ViT-B/8` 达到 Linear $80.1\%$、$k$-NN $77.4\%$。但其代价是图像切分后的 token 序列长度成倍增长，导致 Transformer 推理吞吐量（$\text{im/s}$）大幅下降（ViT-S 从 $1007$ 降至 $180\text{ im/s}$，ViT-B 从 $312$ 降至 $63\text{ im/s}$）。

### 6.2 涌现特性：自监督下的无监督语义分割

除分类精度外，DINO 训练出的 ViT 还展现出此前监督预训练或 CNN 模型不具备的“涌现特性”：在没有任何像素级分割标注的情况下，ViT **最后一层 `[CLS]` token 对图像各 patch token 的多头自注意力图**天然具备物体轮廓与前景/背景分割能力。可视化不同注意力头的高响应区域可以发现，**不同的头会自动聚焦到不同的语义实体**——例如将画面中的不同蔬菜用不同颜色区分开，甚至能将马的缰绳与马的本体精确分离。

![模型注意力机制可视化，展示不同注意力头关注的图像区域](/coursenotes/topics/rethinkfun-dino-v1/kf_0019_00-21-13.jpg)
*图注：ViT 多头注意力可视化展示——不同注意力头自动聚焦到图像中不同的物体及局部部件（如不同蔬菜、路牌、马与缰绳）。*

---

## 要点回顾

- **无标签、无负例的自蒸馏范式**：DINO（self-distillation with no labels）摆脱了有监督预训练的标签瓶颈，也摆脱了对比学习对大 batch size 和海量负样本的依赖。
- **Multi-Crop 局部到全局对齐**：2 张全局裁剪（$224\times 224$，$>50\%$）输入 Teacher 与 Student，8 张局部裁剪（$96\times 96$，$<50\%$）仅输入 Student，并通过交叉比对不同全局视图计算交叉熵损失，迫使模型从局部推断全局语义。
- **三大机制防止模型坍塌**：通过**不回传梯度 + 动量更新 Teacher**（$\lambda: 0.996 \to 1$）保持目标稳定；通过 **Centering**（减动态更新均值 $c$）防止单维独大；通过 **Sharpening**（Teacher 温度 $0.04\text{--}0.07$、Student 温度 $0.1$）防止输出退化为均匀分布。
- **DINO + ViT 特征纯度高且涌现分割能力**：训练后仅保留 ViT Backbone 的 `[CLS]` 特征即可在无参数 $k$-NN 评估中获得接近线性探测的精度；减小 patch 尺寸（$16\to 8$）显著提分但降低推理速度；最后一层 `[CLS]` 多头自注意力会自然学会物体级语义分割，可广泛用于下游任务。

## 视频来源

https://www.bilibili.com/video/BV18AULBjED6
