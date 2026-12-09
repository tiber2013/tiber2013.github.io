---
title: "第 18 讲 · Princeton Intro to Robotics Lecture 18：视觉-语言-动作模型（VLA）笔记"
description: "Princeton 机器人学导论（Fall 2026） 中文图文笔记"
---

# Princeton Intro to Robotics Lecture 18：视觉-语言-动作模型（VLA）笔记

> **Princeton 机器人学导论（Fall 2026） · L18** ｜ 50 分钟 ｜ [原视频](https://www.youtube.com/watch?v=pCOfEgPaIts)

**核心结论**：本讲把视觉-语言-动作模型（Vision-Language-Action Model, VLA）理解为“预训练视觉语言模型（Vision-Language Model, VLM）+ 机器人动作输出”的迁移学习问题：先利用互联网规模图文数据获得语义与世界知识，再用机器人数据微调出动作策略。为了讲清 VLA，课程先复习 Transformer 的 token、自注意力、掩码与键值缓存（KV-cache），再讨论动作表示——离散动作 token、FAST 压缩以及流匹配（flow matching）。最后以 π0 为例，说明“VLM 主干 + 动作专家（action expert）+ 分块因果掩码 + KV-cache + 流匹配动作块”的现代 VLA 架构，并指出规划、评估与数据仍是开放问题。

## 一、课程定位：从单任务策略到通用策略 [00:00 - 04:44]

本讲仍处于机器人学习模块。前两讲分别讲了模仿学习与生成式架构：第 16 讲用交叉熵损失处理离散动作空间的行为克隆（behavior cloning），第 17 讲用流匹配处理连续动作空间。VLA 正好把这两条线索与预训练 VLM 结合起来。

课程先回顾单任务策略的局限。以“推 T 形块”为例，数据集只包含该任务的专家演示，训练出的策略只会在不同初始位姿下把 T 形块推到正确朝向；如果换任务，例如“翻杯子”或“倒酱汁”，就需要另外训练一个策略。单任务策略的缺点是只适用于特定任务，而机器人研究的“圣杯”是通用策略：把机器人放进任意环境，用语言提示它完成任意任务。

要实现通用策略，模型需要两类信息。第一类是机器人遥操作数据，告诉模型“如何抓取、如何操作、如何与世界交互”；这类数据规模有限。第二类是互联网规模的图像—文本数据，提供“物体是什么、语义关系是什么”等世界知识；VLM 非常擅长这一类信息。因此，VLA 的基本思路是：把 VLM 的语义知识迁移到机器人策略中。

![机器人学习课程模块概览，高亮视觉-语言-动作模型主题](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0001_00-00-50.jpg)
图注：课程模块概览，VLA 位于机器人学习部分，承接模仿学习与生成式架构。

![通用策略（Generalist Policies）的多个机器人操作场景展示](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0002_00-04-06.jpg)
图注：通用策略示意——同一个策略在未见过任务上执行“打开锅盖、把葡萄放进锅里”等操作。

## 二、从 VLM 到 VLA：迁移学习思路 [04:44 - 07:48]

VLM 是能够同时理解图像与文本的机器学习模型，通常基于 Transformer。它输入图像和文本提示，输出文本回答。例如桌上有蓝色衬衫，问“桌上有什么”，训练良好的 VLM 应回答“桌上有一件蓝色衬衫”。日常使用的 GPT、Claude、Gemini 等聊天机器人只要能理解图像和文本，也可视为 VLM。

VLA 的想法很直接：不再让 VLM 输出文本 token，而是训练它输出机器人动作。为什么这样做？因为 VLM 权重中已经包含大量世界知识，我们希望从预训练 VLM 出发，在机器人数据上微调，把互联网知识迁移到机器人策略中。这里的关键词是迁移学习：互联网知识 → 机器人策略。也正因为如此，必须先理解 VLM 的骨架——Transformer。

![视觉-语言-动作模型(VLA)的介绍页，说明VLA是将VLM适配为输出机器人动作，核心思路是迁移学习](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0003_00-07-29.jpg)
图注：VLA 的定义页：将 VLM 适配为输出机器人动作，核心动机是迁移学习。

## 三、Transformer 与 token 表示 [09:00 - 11:55]

Transformer 处理的是 token 序列。token 是输入的基本单位：文本中可能是子词或词片，图像中是一个图像块（patch）。每个 token 被表示为一个向量 $\bar e_j \in \mathbb{R}^d$，其中 $d$ 是模型宽度（嵌入维度）。在 Gemma 2B 中，$d=2048$；不同 VLM 的宽度不同，但通常都是较大的数。

文本转 token 分两步。第一步是分词（tokenization）：用一个预先构建好的分词器把文本切成固定词表 $\mathcal V$ 中的子词单元。词表大小在训练前固定，例如 Gemma 使用 SentencePiece 分词器，词表约 256,128 个片段。第二步是嵌入（embedding）：用一个学习到的嵌入矩阵 $E \in \mathbb{R}^{|\mathcal V| \times d}$ 把每个词表索引映射到 $d$ 维向量；索引为 $c$ 的 token 取 $E$ 的第 $c$ 行。嵌入矩阵与网络其余部分联合训练。

图像转 token 的方式类似。把图像切成不重叠的方形 patch，例如 $224\times224$ 图像切成 $16\times16$ 的 patch 网格，得到 256 个图像块；每个 patch 经预训练图像编码器（如 SigLIP）处理后，再通过一个学习到的线性投影映射到与文本相同的维度 $d$。图像 token 与文本 token 拼接成一个序列，后续 Transformer 层对二者一视同仁。通常图像 token 排在序列前面，文本 token 紧随其后。PaliGemma 就是这种结构：SigLIP 图像编码器（约 400M 参数）+ Gemma 2B 语言模型，在约 10 亿图像—文本样本上训练。

![Transformer模型处理图像和文本token的输入输出示意图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0004_00-09-00.jpg)
图注：Transformer 接收图像与文本 token，输出 token；token 之间通过注意力建立上下文关系。

![图像通过SigLIP编码器转换为token的处理流程图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0005_00-11-38.jpg)
图注：图像经 SigLIP 编码器与线性映射变成图像 token，与文本 token 进入同一序列。

## 四、注意力机制：软可微查找 [11:55 - 15:49]

先看一个直觉类比。Python 字典是精确查找：给定查询（query），与键（key）比较，找到匹配键后返回对应的值（value）。例如查询是“一个颜色词？”，键包括动作、方向、冠词、颜色、物体等，匹配到“颜色”这个键后返回值“红色”。

注意力是这种查找的“软化、可微”版本：查询与每一个键都比较，每次比较得到一个权重，输出是所有值的加权平均。权重不是 0/1，而是连续值，因此可以通过梯度下降学习。

具体地，对每个 token $\bar e_j$，用三个学习到的权重矩阵 $W_Q,W_K,W_V \in \mathbb{R}^{d_k \times d}$ 计算：

$$
\bar q_j = W_Q \bar e_j,\qquad
\bar k_j = W_K \bar e_j,\qquad
\bar v_j = W_V \bar e_j.
$$

其中 $\bar q_j$ 是查询，表示 token $j$ “想从其他 token 获取什么”；$\bar k_j$ 是键，表示 token $j$ “能提供什么”；$\bar v_j$ 是值，表示 token $j$ 被关注时贡献的信息。三者维度为 $d_k$，即注意力维度。单头注意力中通常取 $d_k=d$，于是三个权重矩阵都是 $d\times d$。

![注意力机制作为软性可微查找的类比图，展示字典精确匹配流程](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0006_00-13-18.jpg)
图注：注意力作为软可微查找：查询与所有键比较，输出为值的加权组合，而不是字典式精确匹配。

## 五、自注意力的计算步骤与矩阵形式 [14:57 - 16:57]

以命令“pick up the red cup”为例，五个 token 分别是 pick、up、the、red、cup。对 token $i$ 的输出分三步。

第一步，计算分数：

$$
s_{ij}=\frac{\bar q_i^\top \bar k_j}{\sqrt{d_k}}.
$$

分数衡量查询 $i$ 与键 $j$ 的匹配程度。除以 $\sqrt{d_k}$ 是为了防止分数幅度随维度 $d_k$ 增大而过大。

第二步，用 softmax 归一化得到注意力权重：

$$
\alpha_{ij}=\frac{e^{s_{ij}}}{\sum_{l=1}^{n} e^{s_{il}}}.
$$

权重非负，且对 $j$ 求和为 1。

第三步，输出为值的加权平均：

$$
\bar y_i=\sum_{j=1}^{n}\alpha_{ij}\bar v_j.
$$

若以“cup”为查询 $i=5$，假设分数为 $(1.2,0.1,-0.6,2.0,1.3)$，softmax 后权重约为 $(0.21,0.07,0.03,0.46,0.23)$，则输出主要由“red”的值贡献：

$$
\bar y_5=0.21\bar v_1+0.07\bar v_2+0.03\bar v_3+0.46\bar v_4+0.23\bar v_5.
$$

这符合直觉：“cup”应更多关注“red”。

把所有 token 的查询、键、值分别堆成矩阵 $Q,K,V$，所有 token 可并行计算：

$$
Y=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
$$

其中 softmax 逐行施加。每一行对应一个查询 token，每一列对应一个键 token；注意力权重矩阵的每一行和为 1。并行化使大模型训练更高效。

![自注意力机制Step 3：查询与键的点积计算匹配分数示意图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0007_00-14-57.jpg)
图注：自注意力第 3 步：查询与每个键做点积，得到匹配分数。

![自注意力机制Step 6：加权求和生成输出的完整计算流程图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0008_00-15-47.jpg)
图注：自注意力第 6 步：softmax 权重对值做加权求和，得到输出；“cup”的输出主要由“red”主导。

## 六、位置信息、Transformer 块与注意力掩码 [17:00 - 20:00]

上面的注意力公式不依赖 token 在序列中的位置：自注意力是置换等变的，打乱输入 token 的顺序，输出也只按同样方式打乱。因此仅靠注意力无法区分“把杯子放在桌子上”和“把桌子放在杯子上”。必须显式加入位置信息。原始 Transformer 给每个 token 嵌入加一个位置编码 $\bar p_j$；现代模型常用旋转位置编码（Rotary Position Embedding, RoPE），把每个查询和键按位置旋转一个角度，使分数只通过相对位置 $i-j$ 依赖位置。

一个 Transformer 块由两个带残差连接的子层组成：

$$
\bar h_i \leftarrow \bar h_i + W_O \bar y_i \quad \text{(self-attention)},
$$

$$
\bar h_i \leftarrow \bar h_i + \operatorname{MLP}(\bar h_i) \quad \text{(MLP)}.
$$

其中 $\bar h_i$ 是当前层 token $i$ 的表示，初始为 $\bar e_i$；$\bar y_i$ 是自注意力输出；$W_O\in\mathbb{R}^{d\times d_k}$ 是输出投影，把注意力输出映射回 $d$ 维。每个子层前还有归一化，这里省略。关键点是：自注意力是唯一跨 token 混合信息的操作；MLP 对每个 token 独立处理，所有 token 共享同一套 MLP 权重。多个结构相同、权重独立的块堆叠起来，就是完整的 Transformer。

注意力掩码决定“谁能看谁”。若要阻止 token $i$ 关注 token $j$，可在 softmax 前把分数设为 $s_{ij}=-\infty$，于是 $\alpha_{ij}=0$，该行剩余权重仍和为 1。本讲涉及三种掩码：

- 双向（bidirectional）注意力：每个 token 可关注所有 token；
- 因果（causal）注意力：token $i$ 只能关注 $j\le i$，不能看未来；
- 分块因果（block-wise causal）注意力：序列分成块，每个 token 可关注自己所在块及之前所有块，但不能关注后续块。

![三种注意力掩码对比幻灯片：双向（全可见）、因果（不可窥视未来）、分块（可见自身块及更早块）](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0009_00-19-56.jpg)
图注：三种注意力掩码对比：双向全可见、因果不可窥视未来、分块因果只看自身块与更早块。

## 七、语言建模 = 离散行为克隆；推理用 KV-cache [20:00 - 22:15]

语言模型定义 token 序列 $w_1,\dots,w_n$ 的概率分布，并用链式法则分解：

$$
p_\theta(w_1,\dots,w_n)=\prod_{j=1}^{n}p_\theta(w_j\mid w_1,\dots,w_{j-1}).
$$

每个因子是在词表 $\mathcal V$ 上的分类问题：给定前文预测下一个 token。带因果掩码的 Transformer 在每个位置输出词表上的 softmax 分布，用交叉熵损失训练。因此，语言模型训练本质上就是离散动作空间的行为克隆：动作是“下一个 token”，类别数是 $|\mathcal V|$。训练时每个位置的输入是真实 token 序列，而不是模型自己预测的 token，这叫教师强制（teacher forcing）；由于因果掩码，位置 $j$ 的预测只依赖前面的 token，一次前向就能得到所有位置的预测和损失。

推理时，语言模型自回归地逐 token 生成。朴素做法是每生成一个新 token，就把整个序列重新前向一遍；但因果掩码带来两个节省计算的事实：第一，下一个 token 只由最后一个位置的输出预测，只需最后一个 token 的查询；第二，没有 token 会关注后面的 token，因此追加新 token 不会改变前面 token 的键和值。于是可以把每一层所有历史 token 的键和值存起来，这就是 KV-cache。每生成一个新 token，只计算它自己的查询、键、值，把键和值追加到缓存，再让它的查询与缓存中所有键值做注意力。

成本上，设一层宽度为 $d$、注意力维度 $d_k=d$，当前序列有 $n$ 个 token。无缓存时，生成下一个 token 要重算整个序列：投影与 MLP 为 $O(nd^2)$，所有查询对全部键的分数为 $O(n^2d)$，合计每 token $O(nd^2+n^2d)$。有缓存时只处理最新 token：投影与 MLP 为 $O(d^2)$，查询对 $n$ 个缓存键为 $O(nd)$，合计每 token $O(d^2+nd)$。生成长度为 $N$ 的序列，每层总成本从 $O(N^2d^2+N^3d)$ 降为 $O(Nd^2+N^2d)$；代价是内存，每层缓存 $2Nd$ 个数（每 token 一个键和一个值）。π0 的采样也利用同一机制。

## 八、动作表示之一：把动作变成 token [23:48 - 27:14]

最简单的 VLA 是把动作也当作 token：给某些 token ID 赋予动作含义，模型像语言模型一样自回归预测动作 token，再离线“去 token 化”成机器人可执行的指令。视频以 Widow X 机械臂为例：7 个自由度，包括 $x,y,z$ 方向相对位移、滚转/俯仰/偏航（roll, pitch, yaw）以及夹爪开合，记为

$$
\bar a=\{dx,dy,dz,d\phi,d\theta,d\psi,d_g\}.
$$

动作是相对位移。要对每个动作维度做 token 化，先统计整个数据集中该维度的分布，取第 1 和第 99 百分位数，裁掉离群值；再把区间归一化到 $[-1,1]$，然后分桶。以 $B=256$ 个桶为例，可把归一化动作 $a_{\text{norm}}$ 映射为桶编号：

$$
b=\operatorname{clamp}\left(\left\lfloor \frac{a_{\text{norm}}+1}{2}B \right\rfloor,0,B-1\right).
$$

例如归一化后的 $\Delta x=0.37$，映射到约 175 号 token。对每个自由度重复该过程，就得到动作 token 序列。实践中，人们常取词表中最不常见的 token 作为动作 token；原则上选哪些 token 不重要，只要固定映射即可。

![视觉语言模型(VLM)到视觉语言动作模型(VLA)的输出对比架构图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0010_00-23-48.jpg)
图注：从 VLM 到 VLA：同一个 VLM 在机器人数据上微调，输出从文本 token 改为动作 token，再经去 token 化得到动作。

![动作表示：数据集中单一动作维度的分布直方图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0011_00-25-45.jpg)
图注：动作 token 化的数据基础：统计单一动作维度在数据集中的分布，用 1% 与 99% 分位数裁掉离群值后分桶。

## 九、动作 token 的问题与 FAST 压缩 [27:14 - 33:10]

朴素动作 token 有三个问题。第一是精度：连续动作被离散化，精度受桶宽限制，桶数是需要权衡的超参数。第二是速度：自回归逐 token 生成很慢，机器人控制需要快速响应。第三是高频数据下的“复制”捷径：如果控制频率很高，相邻动作 token 往往非常相似，模型可能学会直接复制上一个 token，而不是真正学习动作，这会让策略退化。

FAST（Efficient Action Tokenization for VLA Models）用压缩思路缓解这些问题。对一个动作块（例如 50 步、1 秒、50 Hz）先做离散余弦变换（Discrete Cosine Transform, DCT），类似 JPEG 的做法；低频系数携带绝大部分信息，高频系数可量化或丢弃；然后把稀疏频率矩阵按低频优先展平，再用字节对编码（Byte Pair Encoding, BPE）压缩成少量 token。这样既压缩了序列长度，也对动作数据去相关，使模型学到更有信息量的表示，同时保留精细运动。

但 FAST 不能解决速度问题：它仍然要自回归地逐 token 通过大模型。幻灯片给出的量级是：π0-FAST 每个动作块约 750 ms，而流匹配版 π0 约 100 ms；二者成功率相近，FAST 训练更快。对需要实时控制的机器人来说，这个差距很关键。

![动作压缩原理：利用离散余弦变换（DCT）将动作序列转换为低频系数以压缩Token](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0012_00-29-54.jpg)
图注：动作压缩直觉：一个 50 步动作块若逐步 token 化需要 50 个 token；DCT 后少数低频系数即可承载大部分信息。

![FAST动作分词器（Action Tokenization）的完整处理流程图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0013_00-32-25.jpg)
图注：FAST 动作 token 化流程：归一化动作块 → DCT → 量化 → 稀疏频率矩阵 → 低频优先展平 → BPE 压缩。

## 十、动作表示之二：流匹配动作块 [32:35 - 34:00]

现代 VLA 更常采用连续动作表示与流匹配。流匹配直接建模连续动作块，能自然表示多模态动作分布，精度不受离散桶限制；采样时用 $K=10$ 步欧拉积分，一次性并行生成 $H$ 个动作，而不是逐 token 自回归，因此每个动作块约 100 ms。对比表总结得很清楚：

| 维度 | 动作 token（离散行为克隆） | 流匹配 |
|---|---|---|
| 多模态动作 | 是（softmax） | 是（flow） |
| 精度 | 受桶宽限制 | 连续 |
| 每块成本 | 逐 token，约 750 ms | $K=10$ 步，$H$ 个动作并行，约 100 ms |
| 代表模型 | RT-2、OpenVLA、π0-FAST | π0 |

这正是大多数现代 VLA 采用流匹配的原因。

![动作表示方法对比：离散动作Token与流匹配（Flow Matching）的优劣势分析](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0014_00-33-14.jpg)
图注：动作表示对比：离散动作 token 与流匹配在多模态、精度和每块推理成本上的差异。

## 十一、π0：VLM 主干 + 动作专家 [34:00 - 37:11]

π0 是本讲的核心案例：预训练 VLM 主干 + 流匹配动作头。观测为

$$
\bar o=(I_1,\dots,I_m,l,\bar x),
$$

包括 $m$ 张相机图像、语言命令 $l$ 和机器人状态 $\bar x$。输出是长度为 $H=50$ 的动作块：

$$
\bar A=[\bar a_1,\dots,\bar a_H]\in\mathbb{R}^{H\times d_a}.
$$

训练用第 17 讲的流匹配损失，作用于动作块：

$$
\mathcal L(\theta)=\mathbb E_{t\sim p(t),\ \bar A_0\sim\mathcal N(\bar 0,I),\ (\bar o,\bar A)\sim\mathcal D}
\left[\left\|\bar U^\theta_t(\bar A_t,t,\bar o)-(\bar A-\bar A_0)\right\|^2\right],
$$

$$
\bar A_t=(1-t)\bar A_0+t\bar A.
$$

输入序列由三部分组成。第一部分是图像与命令：最多三张图像经 VLM 的图像编码器编码，后接命令 $l$ 的文本 token；这是预训练 VLM 原本的输入格式。第二部分是状态：$\bar x$ 经一个学习到的线性投影变成单个 token。第三部分是噪声动作：$\bar A_t$ 的 $H=50$ 个动作各变成一个 token；每个噪声动作通过一个小 MLP 映射，该 MLP 同时接收流匹配时间 $t$，使网络知道噪声水平。只有 $H$ 个动作位置上的输出会被使用，每个输出经线性投影映射到 $\mathbb R^{d_a}$，得到速度场 $\bar U^\theta_t(\bar A_t,t,\bar o)\in\mathbb{R}^{H\times d_a}$。

架构上，图像与文本 token 由预训练 VLM 权重处理（约 3B 参数，PaliGemma）；状态与动作 token 由第二套较小的 Transformer 权重处理，即动作专家（约 300M 参数，随机初始化）。模型是一个单 Transformer：每一层中，每个 token 用自己的专家权重处理，两个专家只通过自注意力交互。两个专家必须在两点上一致：层数相同（π0 为 18 层），注意力维度相同（$d_k=256$），这样动作 token 的查询才能与 VLM token 的键比较，两个专家的值才能一起加权平均。其余可以不同：VLM 宽度 $d=2048$，动作专家宽度 $d=1024$，MLP 大小也不同。每个专家用自己的投影把自身宽度映射到共同注意力维度，例如 $W_Q^{\text{exp}}\in\mathbb{R}^{d_k\times1024}$，$W_K^{\text{VLM}}\in\mathbb{R}^{d_k\times2048}$。

![π0模型内部组件交互架构图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0015_00-34-54.jpg)
图注：π0 架构：预训练 VLM 权重（PaliGemma，3B）与动作专家（300M）通过每层注意力交互，输入图像、命令、状态与噪声动作块。

## 十二、π0 的注意力掩码与动作 token 的注意力 [36:33 - 39:15]

π0 使用三块的分块因果掩码：第一块是 [图像, 命令]，第二块是 [状态]，第三块是 [动作]。

- 图像与命令 token 只互相注意。这样 VLM 收到的输入形式与预训练时一致，不会看到陌生的噪声动作 token 而产生异常输出。
- 状态 token 注意图像、命令 token 以及自己。
- 动作 token 注意所有 token，包括其他动作 token。

关键性质是：前两块不关注动作 token，因此它们的键和值既不依赖噪声动作 $\bar A_t$，也不依赖时间 $t$。这正是后面 KV-cache 能复用的原因。

在每一层 $\ell$，动作 token $i$ 用自己的动作专家权重计算查询、键、值；图像与文本 token 用 VLM 权重计算；状态与动作 token 用动作专家权重计算；所有向量都在共同维度 $d_k$ 中。动作 token 的查询与以下集合中的所有键比较：

$$
\{\text{图像与文本 token}\}\cup\{\text{状态 token}\}\cup\{\text{全部 }H\text{ 个动作 token}\}.
$$

输出仍是这些 token 值的加权平均，然后经动作专家的 MLP 处理并传入下一层。因此，动作 token 在每一层都能“看到”VLM 对图像和命令计算出的键与值，同时也能看到状态和其他动作 token。

![π0模型的注意力掩码机制示意图](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0016_00-36-33.jpg)
图注：π0 的分块因果掩码：图像与命令只看彼此；状态看图像、命令和自己；动作看所有 token，包括其他动作。

## 十三、π0 的训练与采样：KV-cache 与动作块执行 [37:11 - 42:30]

训练算法就是第 17 讲流匹配算法应用于动作块。每次迭代：从数据集采样一个演示 $(\bar o,\bar A)$；采样噪声 $\bar A_0\sim\mathcal N(\bar 0,I)$；采样时间 $t\sim p(t)$；构造 $\bar A_t=(1-t)\bar A_0+t\bar A$；计算损失

$$
\mathcal L(\theta)=\left\|\bar U^\theta_t(\bar A_t,t,\bar o)-(\bar A-\bar A_0)\right\|^2,
$$

再做梯度下降。注：第 17 讲从 $[0,1]$ 均匀采样 $t$，π0 则从 Beta 分布采样，使小 $t$（更噪的输入）概率更大。

采样一个动作块需要 $K=10$ 步欧拉积分，即十次速度场评估。由于掩码，图像、命令和状态 token 的键与值在每一步、每一层都完全相同，因此只需计算一次并缓存：

1. 对图像、命令、状态 token 做一次前向，把每层键值存入 KV-cache；
2. 采样噪声动作 $\bar A\sim\mathcal N(\bar 0,I)$；
3. 对 $k=0,\dots,K-1$，令 $t=k/K$，执行
   $$
   \bar A\leftarrow \bar A+\frac{1}{K}\bar U^\theta_t(\bar A,t,\bar o),
   $$
   其中动作专家只处理 $H$ 个动作 token，并关注缓存；
4. 输出动作块 $\bar A=[\bar a_1,\dots,\bar a_H]$。

机器人不会执行整个动作块，而是执行前一半（$H=50$ 中的前 25 个动作），然后从当前观测重新采样新块。这体现一致性（consistency）与反应性（reactivity）的权衡：动作块越长，轨迹越平滑一致；但执行太久，环境可能变化，需要重新规划。预测长块、只执行一部分、再重规划，类似模型预测控制，实践中效果很好。

![Mixture-of-Transformer VLA在流匹配步骤中的KV缓存与注意力掩码可视化](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0017_00-39-03.jpg)
图注：π0 采样时的 KV-cache：图像、命令、状态只前向一次并缓存；流匹配每一步只更新动作 token 的查询、键、值。

## 十四、总结、后续模型与开放问题 [42:18 - 49:37]

本讲把现代 VLA 概括为一个组合：

$$
\text{behavior cloning}+\text{flow matching}+\text{pretrained VLM}=\pi_0.
$$

其中行为克隆来自第 16 讲，流匹配来自第 17 讲，预训练 VLM 提供互联网知识。为什么从 VLM 出发？为了迁移学习，把世界知识注入策略。为什么用 Transformer？因为 VLM 通常就是 Transformer。实现上的关键细节是 token、注意力与掩码；π0 的具体配方是 VLM + 动作专家、分块掩码 + KV-cache、流匹配动作块。

π0 之后，Physical Intelligence 还推出 π0.5 与 π0.7。视频提到 π0.5 基本沿用同一架构，加入一些改进并提升数据集质量；π0.7 在实时、高灵巧操作（如使用工具）上更强，但架构抽象几乎不变，说明“VLM + 侧边动作专家 + 联合训练”这一范式很有扩展性。关键帧显示 π0.7 由高层策略与世界模型协作，预训练组件包括 SigLIP 400M + Gemma 4B、动作专家 860M，以及基于 BAGEL 14B 的世界模型；这属于课程末尾的前沿展示，细节不在本讲展开。

![π0 模型总结幻灯片，展示了行为克隆、流匹配与预训练视觉语言模型的组合公式及核心技术要点](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0018_00-42-18.jpg)
图注：π0 总结：行为克隆 + 流匹配 + 预训练 VLM；核心实现是 VLM、动作专家、分块掩码、KV-cache 与流匹配动作块。

![π0.7视觉-语言-动作模型架构图，展示高层策略与世界模型的协作流程](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0019_00-46-15.jpg)
图注：π0.7 的前沿架构示意：高层策略与世界模型协作，动作专家与预训练视觉语言组件配合。

开放问题主要有三类。第一是规划：目前的重采样只是隐式规划，如何超越行为克隆，真正根据观测选择动作，仍与 world model、奖励学习、agentic systems 相关。第二是评估：如何判断机器人 A 是否优于机器人 B？仿真有 sim-to-real gap，真实世界 rollout 昂贵且硬件可能不配合，离线指标又很难设计，还需要统计保证。第三是数据：应该只用专家演示，还是加入人类第一视角数据、视频建模、合成数据与硬件创新？例如 UMI 让操作者用手持夹爪高效采集数据。这些都是机器人学习仍在面对的问题。

![领域开放问题总结页，涵盖规划、评估和数据三个维度的挑战](/coursenotes/princeton-robotics-2026/l18-vision-language-action-models-vlas/kf_0020_00-48-11.jpg)
图注：开放问题总结：规划、评估与数据三个方向，覆盖世界模型、仿真/真实评估、第一视角数据与合成数据等。

## 要点回顾

- VLA 的核心是迁移学习：从预训练 VLM 出发，用机器人数据微调，使其输出动作而不是文本。
- Transformer 处理 token 序列；文本经分词与嵌入矩阵 $E\in\mathbb{R}^{|\mathcal V|\times d}$ 变成 token，图像经 patch 切分与图像编码器映射到同一维度。
- 自注意力是软可微查找：$s_{ij}=\bar q_i^\top\bar k_j/\sqrt{d_k}$，$\alpha_{ij}=\operatorname{softmax}(s_{ij})$，$\bar y_i=\sum_j\alpha_{ij}\bar v_j$；矩阵形式 $Y=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$。
- 注意力本身忽略位置，需要位置编码或 RoPE；Transformer 块由自注意力、MLP、残差与归一化组成。
- 掩码控制可见性：双向、因果、分块因果；把不允许看的分数设为 $-\infty$，softmax 后权重为 0。
- 语言建模就是离散动作空间的行为克隆，动作为下一个 token；推理用 KV-cache 避免重复计算历史键值。
- 动作 token 化简单但存在精度、速度与高频复制问题；FAST 用 DCT + 量化 + BPE 压缩动作块，但仍受自回归速度限制。
- 现代 VLA 多采用流匹配动作块：连续、多模态、$K=10$ 步并行去噪，每块约 100 ms。
- π0 = 预训练 VLM（约 3B）+ 动作专家（约 300M）；两者层数相同、注意力维度相同（$d_k=256$），宽度可不同（2048 vs 1024），仅通过每层自注意力交互。
- π0 用三块分块因果掩码：图像/命令只看彼此，状态看前两者与自己，动作看所有；前两块不依赖动作，因此可 KV-cache。
- 训练用流匹配损失，π0 的时间 $t$ 从偏向小 $t$ 的 Beta 分布采样；采样用 $K=10$ 步欧拉积分，执行前 25 个动作后重规划。
- 开放问题：超越行为克隆的规划、可靠的机器人策略评估、以及数据来源与规模。

## 视频来源

https://www.youtube.com/watch?v=pCOfEgPaIts
