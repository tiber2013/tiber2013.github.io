---
title: "第 2 讲 · VAE算法讲解（变分自编码器 Variational Auto-Encoder）"
description: "RethinkFun 生成算法系列 中文图文笔记"
---

# RethinkFun-生成算法 L02：VAE算法讲解（变分自编码器 Variational Auto-Encoder）

> **RethinkFun 生成算法系列 · L02** ｜ 30 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1xFxMz1EMS)

## 核心结论

图像像素空间维度极高且分布极其复杂，真实图像仅集中在极少数低维流形上，无法直接求解或采样其概率密度函数 $p(x)$；通过引入服从简单分布（如标准正态分布）的低维隐变量 $z$，即可交由神经网络学习从隐变量到真实图像分布的生成映射。与普通自编码器（Auto-Encoder）将每张样本压缩为隐空间中离散确定点不同，变分自编码器（VAE）让编码器输出正态分布的均值 $\mu$ 与对数方差 $\log \sigma^2$，并利用 KL 散度约束各样本分布靠近多元标准正态分布 $\mathcal{N}(0, I)$，从而使隐空间连续可采样、能够插值生成训练集中不存在的新样本。训练时通过重参数化技巧（$z = \mu + \sigma \cdot \epsilon,\ \epsilon \sim \mathcal{N}(0, I)$）将随机性剥离至独立噪声，使梯度能够顺畅反向传播。无论是基于直觉演化还是通过最大似然与 Jensen 不等式推导，VAE 的优化目标都统一为「重建损失（MSE）+ KL 散度损失」之和，并可借助 PyTorch 卷积网络在人脸数据集上实现稳定重建与随机人脸生成。

---

## 图像生成的本质与隐变量的引入 [00:00 - 02:40]

从概率视角看，一张黑白人脸图像由几万个像素组成，每个像素的灰度值都可视作一个随机变量，整张图像就是这数万个随机变量的联合分布。然而在整个高维像素空间中，真正对应人脸图像的点极其稀疏（集中在一条弯曲的低维流形上），空间里绝大部分点都是无意义的噪声。

如果能直接求得人脸图像的概率密度函数 $p(x)$，就可以从中随机采样生成人脸。但直接对 $p(x)$ 建模存在两大难点：

1. **分布极度复杂，难以求解**：不像正态分布、均匀分布或二项分布那样只需少数几个参数即可刻画，$p(x)$ 复杂到无法直接求解。
2. **即便得到 $p(x)$，也难以采样**：在高维稀疏空间中直接从复杂分布采样非常困难。

![人脸图片分布P(x)的示意图：高维空间中人脸样本集中在低维流形上，周围为噪声](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0001_00-01-01.jpg)
*图：高维空间中人脸图片概率分布 $P(x)$ 示意图，真实样本仅落在弯曲的低维流形上，其余区域均为噪声。*

为解决这一问题，生成模型引入了**隐变量（Latent Variable）** $z$。以一张 $100 \times 100$ 像素的彩色人脸为例，像素空间需要 $30{,}000$ 维来表达；但如果抽象为高层次特征（例如头发长短、脸部宽度、眼睛大小、鼻子高度等），只需约 $128$ 个低维隐变量即可描述。这些隐变量无需人工定义，可由神经网络自动学习，并约束其服从一个简单易采样的分布（如标准正态分布），再由另一个神经网络拟合从隐变量 $z$ 到真实图像分布的映射。

---

## 自编码器（Auto-Encoder）及其生成局限 [02:40 - 05:05]

自编码器（Auto-Encoder，AE）是一类用于无监督表示学习的模型，训练时包含**编码器（Encoder）**与**解码器（Decoder）**两部分：编码器将高维输入映射为低维隐变量向量（Code），解码器再将该向量映射回高维输入空间，并以重建特征与原始输入之间的误差作为训练目标。

![Auto-Encoder自编码器结构图，包含Encoder、Code和Decoder三部分](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0002_00-03-02.jpg)
*图：自编码器（Auto-Encoder）基本结构，通过 Encoder 将 Input 压缩为低维 Code，再经 Decoder 重建 Output。*

一个经过充分训练的自编码器能够很好地完成图像压缩与重建，但**不能直接取出其解码器来随机生成图像**。原因在于：对于每张训练图像，普通自编码器在隐空间中生成的都是一个**确定的点**。隐空间内只有极少部分点或局部区域能被解码器还原出有效图像；如果在绝大部分未覆盖区域随机采样一个隐变量向量，解码器输出的几乎全是噪声。

![自编码器（Auto-Encoder）的结构与隐空间映射示意图](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0003_00-05-03.jpg)
*图：自编码器隐空间映射示意图，蓝点为训练样本对应的确定编码位置，红色随机采样点经过 Decoder 后仅生成噪声。*

---

## VAE 的核心思想与直觉构建 [05:05 - 13:24]

### 从「映射为点」到「映射为分布」

为了扩大隐空间中可采样的有效区域，VAE 让编码器不再输出一个确定点，而是输出一个**正态分布**，训练时从该分布中随机抽取一点作为隐变量传入解码器并要求其还原出原图。这样每张样本覆盖了隐空间的一片区域；当两个样本生成的分布存在重叠时，位于重叠区的采样点会被训练同时兼顾两者的特征，从而生成训练集中不存在的新人脸。

![变分自编码器（VAE）的隐空间概率分布示意图](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0004_00-06-04.jpg)
*图：VAE 隐空间概率分布示意图，重叠分布区域的采样点可融合多张人脸特征并生成新样本。*

然而，如果各训练样本生成的分布均值和方差不受约束、随意分布在隐空间各处，仍然会存在大量未被覆盖的空白区域，导致随机采样失败。因此，VAE 进一步要求：**所有训练样本经过编码器生成的多元正态分布，都应尽量靠近各维度相互独立的标准多元正态分布 $\mathcal{N}(0, I)$**（即每一维均值为 $0$、方差为 $1$）。对齐后，推理生成时只需直接从 $\mathcal{N}(0, I)$ 采样即可稳定得到人脸图像。

### 概率参数化、符号定义与解码简化

要让编码器网络输出一个正态分布，只需让其输出决定该分布的两个参数：均值 $\mu$ 与方差 $\sigma^2$。其中 $\mu$ 可取任意实数，而方差必须恒为正数。因此，设神经网络原始输出为可正可负的 $\alpha$，通过指数变换用 $e^\alpha$ 表示方差 $\sigma^2$，即网络实际输出对数方差：

$$\sigma^2 = e^\alpha \iff \alpha = \log \sigma^2$$

为方便后续分析与推导，定义如下符号体系：

- $x$：输入的训练图像样本；
- $z$：隐空间中的隐变量；
- $q_\phi(z|x)$：参数为 $\phi$ 的编码器网络，表示给定样本 $x$ 时将其映射到不同 $z$ 的概率密度函数；
- $p(z)$：期望的隐变量先验分布（即标准多元正态分布 $\mathcal{N}(0, I)$），生成阶段直接从中采样；
- $p_\theta(x|z)$：参数为 $\theta$ 的解码器网络，表示给定隐变量 $z$ 时将其映射回图像 $x$ 的概率密度函数。

![变分自编码器（VAE）的符号定义与基础架构图](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0005_00-08-35.jpg)
*图：VAE 的符号定义与基础架构，$q_\phi(z|x)$ 对应 Encoder，$p(z)$ 为先验隐空间，$p_\theta(x|z)$ 对应 Decoder。*

理论上，解码器将采样的 $z$ 映射回图像空间也是一个概率分布（同样可假设为正态分布，输出均值与方差并从中采样出最终图像）；但在实际应用中没有必要再次采样，直接只让解码器输出该正态分布的均值作为最终生成图像即可。

![VAE中Decoder输出正态分布均值与方差的细节结构图](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0006_00-09-36.jpg)
*图：VAE 中 Decoder 直接输出像素正态分布的均值作为最终重建与生成图像。*

### 重参数化技巧（Reparameterization Trick）

普通自编码器是全连接/卷积的确定性网络，梯度可直接反向传播；但在 VAE 中，编码器输出正态分布的参数 $(\mu, \sigma^2)$，解码器的输入则是从该分布中采样得到的 $z$。**采样操作本身不可导**，会导致反向传播在采样节点处中断。

为解决可导性问题，VAE 引入**重参数化技巧（确定性函数 + 独立噪声）**：

1. 先从标准正态分布中采样一个独立的随机噪声变量 $\epsilon \sim \mathcal{N}(0, I)$；
2. 再将编码器输出的 $\mu$ 与 $\sigma$ 同 $\epsilon$ 结合生成 $z$：

$$z = \mu + \sigma \cdot \epsilon$$

此时随机性完全转移到了与网络参数无关的 $\epsilon$ 中，$z$ 对 $\mu$ 和 $\sigma$ 而言是一个确定且可导的函数，从而恢复了端到端梯度回传。

![重参数化技巧的原理与公式](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0007_00-11-07.jpg)
*图：重参数化技巧原理，将随机性剥离至标准正态噪声 $\epsilon$，使 $z$ 对 $\mu$ 和 $\sigma$ 成为可导的确定性函数。*

### 直觉视角下的损失函数与博弈平衡

与自编码器相比，VAE 不仅要求重建输出尽量贴近原始输入（重建损失 $\mathcal{L}_{rec}$，可用像素级 MSE 计算），还必须约束每个样本映射出的分布靠近标准多元正态分布（通过 KL 散度损失 $\mathcal{L}_{KL}$ 度量）。因此，VAE 总损失函数为两者之和：

$$\mathcal{L}_{VAE} = \mathcal{L}_{rec} + \mathcal{L}_{KL}$$

在实际训练中，这两项损失构成了一个互相博弈的过程：$\mathcal{L}_{rec}$ 希望在隐空间中将不同人脸样本尽可能区分开以保证精准重建；而 $\mathcal{L}_{KL}$ 则将所有样本的分布拉向同一个中心 $\mathcal{N}(0, I)$，最终在重建保真度与隐空间连续可采样性之间取得平衡。

![VAE的Loss函数结构图](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0008_00-12-37.jpg)
*图：直观视角下的 VAE 损失函数构成，由图像重建损失 $\mathcal{L}_{rec}$ 与分布相似损失 $\mathcal{L}_{KL}$ 相加构成。*

---

## 变分下界（ELBO）与 VAE 损失函数推导 [13:24 - 17:23]

从概率生成模型的数学角度，同样可以严格推导出完全一致的损失函数。对于输入样本集 $x_1, x_2, \dots, x_n$，我们希望解码器生成所有样本的联合概率 $\prod_{i=1}^n p_\theta(x_i)$ 尽可能大。利用对数单调性将连乘化为连加，优化目标写作最大化对数似然：

$$\arg\max_\theta \prod_{i=1}^n p_\theta(x_i) = \arg\max_\theta \log \prod_{i=1}^n p_\theta(x_i) = \arg\max_\theta \sum_{i=1}^n \log p_\theta(x_i)$$

![变分自编码器（VAE）的优化目标：包含编码器-解码器结构、隐空间分布示意图及联合概率最大化公式](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0009_00-14-08.jpg)
*图：VAE 概率视角优化目标，通过最大化训练样本联合概率的对数似然求解解码器参数 $\theta$。*

加上负号后，最大化问题转化为最小化负对数似然损失 $-\log p_\theta(x)$。任取一个样本 $x$，其边缘概率 $p_\theta(x) = \int p(z)p_\theta(x|z)\,dz$，引入编码器分布 $q_\phi(z|x)$ 进行恒等变形并应用 **Jensen 不等式**（对凹函数 $\log$ 有 $\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$，取负号后不等号反向为 $\le$）：

$$
\begin{aligned}
-\log p_\theta(x)
&= -\log \int p(z) p_\theta(x|z)\,dz \\
&= -\log \int \frac{q_\phi(z|x)}{q_\phi(z|x)} p(z) p_\theta(x|z)\,dz \\
&= -\log \int q_\phi(z|x) \frac{p(z) p_\theta(x|z)}{q_\phi(z|x)}\,dz \\
&= -\log \mathbb{E}_{q_\phi(z|x)}\!\left[\frac{p(z) p_\theta(x|z)}{q_\phi(z|x)}\right] \\
&\le \mathbb{E}_{q_\phi(z|x)}\!\left[-\log \frac{p(z) p_\theta(x|z)}{q_\phi(z|x)}\right] \\
&= \mathbb{E}_{q_\phi(z|x)}\!\left[\log \frac{q_\phi(z|x)}{p(z) p_\theta(x|z)}\right] \\
&= \mathbb{E}_{q_\phi(z|x)}\!\left[\log \frac{q_\phi(z|x)}{p(z)} - \log p_\theta(x|z)\right] \\
&= \mathbb{E}_{q_\phi(z|x)}\!\left[\log \frac{q_\phi(z|x)}{p(z)}\right] - \mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right] \\
&= \mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big) - \mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right]
\end{aligned}
$$

通过最小化上述负对数似然的上界（即最大化变分下界 ELBO），得到 VAE 损失函数的标准表达：

$$\mathcal{L}_{VAE} = \mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big) - \mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right] = \mathcal{L}_{rec} + \mathcal{L}_{KL}$$

- 第一项 $\mathrm{KL}(q_\phi(z|x)\,\|\,p(z))$ 对应 $\mathcal{L}_{KL}$，约束编码器对每张图片输出的隐分布靠近先验 $p(z)$；
- 第二项 $-\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]$ 对应 $\mathcal{L}_{rec}$：因前面带负号，最小化损失即让编码分布内任意采样的 $z$ 经解码生成原图 $x$ 的概率尽量大（$\log$ 不改变单调性，在工程实现中可用像素级的 MSE 损失来计算）。

![VAE损失函数的简化形式：重建损失与KL散度之和](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0012_00-17-10.jpg)
*图：基于负对数似然与 Jensen 不等式的 VAE 损失函数完整推导及简化形式 $\mathcal{L}_{VAE} = \mathcal{L}_{rec} + \mathcal{L}_{KL}$。*

---

## KL 散度损失项的闭式推导 [17:23 - 22:25]

重建损失可直接由输入图像与输出图像的 MSE 计算，下面继续推导 $\mathcal{L}_{KL} = \mathrm{KL}(q_\phi(z|x)\,\|\,p(z))$ 的具体可计算表达式。首先将 KL 散度展开为积分形式：

$$\mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big) = \int q_\phi(z|x)\log\frac{q_\phi(z|x)}{p(z)}\,dz = \int q_\phi(z|x)\big(\log q_\phi(z|x) - \log p(z)\big)\,dz$$

### 1. 展开 $\log q_\phi(z|x)$

假设 $d$ 维隐变量 $z$ 各维度相互独立，每个维度服从一元正态分布 $z_i \sim \mathcal{N}(\mu_i, \sigma_i^2)$。多元正态密度可写为各维密度之积，取对数后将连乘转化为连加：

$$
\begin{aligned}
\log q_\phi(z|x)
&= \log \mathcal{N}(z; \mu, \sigma^2) \\
&= \log \prod_{i=1}^d \frac{1}{\sqrt{2\pi \sigma_i^2}} \exp\!\left(-\frac{(z_i - \mu_i)^2}{2\sigma_i^2}\right) \\
&= \sum_{i=1}^d \left[-\frac{1}{2}\log(2\pi \sigma_i^2) + \log \exp\!\left(-\frac{(z_i - \mu_i)^2}{2\sigma_i^2}\right)\right] \\
&= -\frac{1}{2}\sum_{i=1}^d \log(2\pi \sigma_i^2) - \frac{1}{2}\sum_{i=1}^d \frac{(z_i - \mu_i)^2}{\sigma_i^2} \\
&= -\frac{d}{2}\log(2\pi) - \frac{1}{2}\sum_{i=1}^d \log(\sigma_i^2) - \frac{1}{2}\sum_{i=1}^d \frac{(z_i - \mu_i)^2}{\sigma_i^2}
\end{aligned}
$$

![VAE的Loss函数推导：将连乘转化为连加](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0013_00-18-41.jpg)
*图：利用隐变量各维度独立性，将多元正态概率密度连乘转化为对数连加展开。*

### 2. 展开 $\log p(z)$ 并代入积分

先验 $p(z) = \mathcal{N}(z; 0, I)$ 各维独立且均值为 $0$、方差为 $1$，同理展开得：

$$\log p(z) = \log \mathcal{N}(z; 0, I) = -\frac{d}{2}\log(2\pi) - \frac{1}{2}\sum_{i=1}^d z_i^2$$

![VAE的Loss函数KL散度公式及其概率密度函数展开](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0014_00-19-42.jpg)
*图：整理后的 $\log q_\phi(z|x)$ 表达式与标准多元正态先验 $\log p(z) = \log \mathcal{N}(z; 0, I)$。*

将 $\log q_\phi(z|x) - \log p(z)$ 代入 KL 散度积分，$-\frac{d}{2}\log(2\pi)$ 相互抵消，积分拆分为三项逐一求解：

$$
\mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big) = \int q_\phi(z|x)\left(\frac{1}{2}\sum_{i=1}^d z_i^2 - \frac{1}{2}\sum_{i=1}^d \log(\sigma_i^2) - \frac{1}{2}\sum_{i=1}^d \frac{(z_i - \mu_i)^2}{\sigma_i^2}\right)dz
$$

- **第一项积分**：交换求和与积分，得到各维度平方期望之和 $\frac{1}{2}\sum_{i=1}^d \mathbb{E}_{q_\phi(z|x)}[z_i^2]$。由方差公式 $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$ 可知 $\mathbb{E}[X^2] = \mathrm{Var}(X) + \mu^2$，故该项化简为：

$$\frac{1}{2}\sum_{i=1}^d \left(\sigma_i^2 + \mu_i^2\right)$$

- **第二项积分**：$\sum_{i=1}^d \log(\sigma_i^2)$ 对 $z$ 而言是常数，常数的期望仍为自身，故该项化简为：

$$-\frac{1}{2}\int q_\phi(z|x)\sum_{i=1}^d \log(\sigma_i^2)\,dz = -\frac{1}{2}\mathbb{E}_{q_\phi(z|x)}\!\left[\sum_{i=1}^d \log(\sigma_i^2)\right] = -\frac{1}{2}\sum_{i=1}^d \log(\sigma_i^2)$$

- **第三项积分**：各维度 $\mathbb{E}_{q_\phi(z|x)}[(z_i - \mu_i)^2]$ 即为方差 $\sigma_i^2$，与分母相消后每维为 $1$：

$$-\frac{1}{2}\sum_{i=1}^d \frac{1}{\sigma_i^2}\mathbb{E}_{q_\phi(z|x)}\!\left[(z_i - \mu_i)^2\right] = -\frac{1}{2}\sum_{i=1}^d 1 = -\frac{d}{2}$$

![VAE损失函数KL散度项的最终化简结果](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0015_00-21-12.jpg)
*图：KL 散度积分拆分为三项后，分别利用二阶矩与方差性质及常数期望性质进行化简。*

### 3. 最终闭式表达式

将三项结果合并，得到可直接由编码器输出 $(\mu, \sigma^2)$ 计算的 KL 散度损失与总损失：

$$\mathcal{L}_{KL} = \frac{1}{2}\sum_{i=1}^d \left(\sigma_i^2 + \mu_i^2 - \log(\sigma_i^2) - 1\right)$$

$$\mathcal{L}_{VAE} = \mathcal{L}_{rec} + \mathcal{L}_{KL}, \quad \mathcal{L}_{rec} = \mathrm{MSE}$$

---

## PyTorch 卷积 VAE 实战与训练效果 [22:25 - 30:17]

### 1. 数据加载（CelebA 数据集）

实战采用包含二十多万张人脸图像的 CelebA 数据集。自定义 `CelebADataset` 继承 PyTorch `Dataset`，在 `__init__` 中读取目录下全部 `.jpg` 路径，并在 `__len__` 与 `__getitem__` 中完成 RGB 图像读取与预处理（通过 PyTorch 的 `ToTensor` 将 `[0, 255]` 整数像素值归一化到 `[0, 1]` 区间浮点数），随后交给 `DataLoader` 批量打乱加载：

```python
# ========== Dataset ==========
class CelebADataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.paths = sorted(glob.glob(os.path.join(root, "*.jpg")))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

dataset = CelebADataset(root=data_root, transform=transform)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                    num_workers=8, pin_memory=True)
```

![CelebADataset类的Python实现代码，包含__init__、__len__、__getitem__方法以及DataLoader的配置](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0016_00-22-57.jpg)
*图：`CelebADataset` 类实现及 `DataLoader` 配置（`shuffle=True, num_workers=8, pin_memory=True`）。*

### 2. 卷积网络模型定义（`ConvVAE`）

整体采用对称的卷积自编码器结构：

- **Encoder 下采样**：输入 RGB 三通道图像（默认 `image_size=64, ch=64, latent_dim=128`），经过 4 个 `kernel_size=4, stride=2, padding=1` 的卷积层下采样，每层使特征图宽高减半、通道数翻倍（`3 -> ch -> ch*2 -> ch*4 -> ch*8`），配合 `BatchNorm2d` 与 `ReLU` 激活。随后用 `torch.no_grad()` 前向一个 dummy 张量动态获取展平后的特征维度 `feat_dim` 及末层特征图形状 `self._feat_shape`，再分别通过线性层 `fc_mu` 和 `fc_logvar` 映射至隐空间维度 `latent_dim`。

```python
class ConvVAE(nn.Module):
    def __init__(self, latent_dim=128, ch=64, image_size=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.ch = ch
        self.image_size = image_size

        # Encoder
        self.enc = nn.Sequential(
            nn.Conv2d(3, ch, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(ch, ch * 2, 4, 2, 1),
            nn.BatchNorm2d(ch * 2),
            nn.ReLU(True),
            nn.Conv2d(ch * 2, ch * 4, 4, 2, 1),
            nn.BatchNorm2d(ch * 4),
            nn.ReLU(True),
            nn.Conv2d(ch * 4, ch * 8, 4, 2, 1),
            nn.BatchNorm2d(ch * 8),
            nn.ReLU(True)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            feat_dim = self.enc(dummy).view(1, -1).size(1)

        self.fc_mu = nn.Linear(feat_dim, latent_dim)
        self.fc_logvar = nn.Linear(feat_dim, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, feat_dim)
        self._feat_shape = self.enc(dummy).shape[1:]
```

![ConvVAE类的模型定义代码，包含Encoder卷积层结构](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0017_00-24-42.jpg)
*图：`ConvVAE` 类初始化结构，包含 4 层下采样卷积 Encoder、动态特征维度推导与线性映射层定义。*

- **Decoder 上采样、`encode` 与 `reparameterize`**：
  - `self.dec` 采用 4 层 `ConvTranspose2d(kernel_size=4, stride=2, padding=1)` 执行与编码器对称的上采样（每层特征图尺寸翻倍、通道数减半），末层输出 3 通道后接 `nn.Sigmoid()`，将生成图像的像素值归一化到 `[0, 1]`，与输入预处理 `ToTensor` 的范围相对应。
  - `encode(x)` 将输入特征提取并展平后输出 `mu` 和对数方差 `logvar`；
  - `reparameterize(mu, logvar)` 通过 $\sigma = \exp(\frac{1}{2}\log \sigma^2)$ 计算标准差 `std`，采样标准正态噪声 `eps` 后返回 `mu + eps * std`；
  - `decode(z)` 将隐变量 `z` 经 `self.fc_dec` 变换维度并重塑为 `self._feat_shape` 后输入 `self.dec` 上采样得到图像；`forward(x)` 串联 `encode`、重参数化采样与 `decode`，返回 `(recon_x, mu, logvar)`。

```python
        # Decoder with Sigmoid output
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch * 8, ch * 4, 4, 2, 1),
            nn.BatchNorm2d(ch * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, 2, 1),
            nn.BatchNorm2d(ch * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1),
            nn.BatchNorm2d(ch),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch, 3, 4, 2, 1),
            nn.Sigmoid()  # 添加Sigmoid激活
        )

    def encode(self, x):
        h = self.enc(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
```

![ConvVAE模型定义代码，新增encode方法和reparameterize重参数化技巧实现](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0018_00-27-16.jpg)
*图：`ConvVAE` 的对称转置卷积 Decoder（末层接 `Sigmoid`）、`encode` 方法及重参数化函数实现。*

### 3. 损失函数与训练循环

在 `vae_loss` 中，重建损失使用 `F.mse_loss(..., reduction='sum')` 对各维像素误差求和；KL 散度项直接对应前文推导公式 $\frac{1}{2}\sum (\sigma_i^2 + \mu_i^2 - \log(\sigma_i^2) - 1) = -\frac{1}{2}\sum (1 + \log \sigma_i^2 - \mu_i^2 - e^{\log \sigma_i^2})$，其中 `logvar` 即 $\log \sigma^2$、`logvar.exp()` 即 $\sigma^2$：

```python
def vae_loss(recon_x, x, mu, logvar):
    # 使用 MSE 重建损失
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld, recon_loss, kld
```

![VAE损失函数代码，由MSE重建损失和KL散度两部分构成](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0019_00-28-38.jpg)
*图：VAE 损失函数实现，将逐像素求和的 MSE 重建损失与闭式 KL 散度相加作为总损失。*

训练循环使用 `Adam` 优化器，在每个 epoch 内统计总损失、重建损失与 KL 损失并在结束时输出平均值；同时定期（如第 1 轮及每隔 5 轮）保存模型检查点，并切换至 `model.eval()` 与 `torch.no_grad()` 保存两类可视化结果：一类是原图与重建图像的拼接对比 `recon_epoch{epoch}.png`，另一类是从标准正态分布 `torch.randn(num_sample_images, latent_dim)` 随机采样隐变量后经 `model.decode(z)` 生成的全新人脸图 `sample_epoch{epoch}.png`：

```python
def train():
    model = ConvVAE(latent_dim=latent_dim, image_size=image_size).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    global_step = 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_kld = 0.0

        for batch_idx, imgs in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            optim.zero_grad()
            recon_imgs, mu, logvar = model(imgs)
            loss, recon_l, kld = vae_loss(recon_imgs, imgs, mu, logvar)
            loss.backward()
            optim.step()

            epoch_loss += loss.item()
            epoch_recon += recon_l.item()
            epoch_kld += kld.item()
            global_step += 1

            if batch_idx % 100 == 0:
                print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                      f"Epoch {epoch}/{num_epochs} Batch {batch_idx}/{len(loader)} "
                      f"Loss {loss.item():.4f} "
                      f"(recon {recon_l.item():.4f}, kld {kld.item():.4f})")

        n_samples = len(loader.dataset)
        print(f"=== Epoch {epoch} finished. Avg loss: {epoch_loss / n_samples:.4f} "
              f"(recon {epoch_recon / n_samples:.4f}, kld {epoch_kld / n_samples:.4f}) ===")

        # 保存样本
        if epoch % sample_every == 0 or epoch == 1:
            # 保存检查点
            ckpt_path = os.path.join(save_dir, f"vae_epoch{epoch}.pth")
            save_checkpoint(model, optim, epoch, ckpt_path)
            model.eval()
            with torch.no_grad():
                # 重建样本
                imgs = next(iter(loader))
                imgs = imgs.to(device)[:num_sample_images]
                recon_imgs, _, _ = model(imgs)
                combined = torch.cat([imgs, recon_imgs], dim=0)  # 不再需要clamp
                save_image_grid(combined, os.path.join(save_dir, f"recon_epoch{epoch}.png"), nrow=8)

                # 生成样本
                z = torch.randn(num_sample_images, latent_dim).to(device)
                samples = model.decode(z)
                save_image_grid(samples, os.path.join(save_dir, f"sample_epoch{epoch}.png"), nrow=8)
            model.train()

    print("Training complete.")
```

经过 300 轮训练后，模型不仅能够较还原地重建输入人脸图像（`recon_epoch300.png`），还能直接从标准正态隐空间随机采样生成全新的人脸样本（`sample_epoch300.png`）。

![VAE模型训练300轮后的重建结果与随机生成样本对比](/coursenotes/rethinkfun-generative-models/l02-vae/kf_0020_00-30-03.jpg)
*图：训练 300 轮后的可视化效果，上方 `recon_epoch300.png` 为原图与重建对比，下方 `sample_epoch300.png` 为隐空间随机采样生成的新人脸。*

---

## 要点回顾

- **问题动机**：高维像素空间中真实图像分布 $p(x)$ 极度复杂且稀疏，引入低维隐变量 $z$ 并约束其服从简单分布 $\mathcal{N}(0, I)$ 是实现可控图像生成的关键。
- **AE vs. VAE**：普通自编码器将样本编码为隐空间离散点，空白区采样只能产出噪声；VAE 将样本编码为正态分布并用 KL 散度将所有分布拉向 $\mathcal{N}(0, I)$，保证隐空间连续性与可采样性。
- **可微采样机制**：编码器输出均值 $\mu$ 与对数方差 $\alpha = \log \sigma^2$（保证 $\sigma^2 = e^\alpha > 0$），再通过重参数化 $z = \mu + \sigma \cdot \epsilon\ (\epsilon \sim \mathcal{N}(0, I))$ 保持梯度可导。
- **损失函数统一**：由负对数似然与 Jensen 不等式导出上界（ELBO 取反），与直觉推演共同收敛到 $\mathcal{L}_{VAE} = \mathcal{L}_{rec} + \mathcal{L}_{KL}$；在各维独立高斯假设下，KL 项闭式解为 $\frac{1}{2}\sum_{i=1}^d (\sigma_i^2 + \mu_i^2 - \log(\sigma_i^2) - 1)$。
- **工程实现要点**：采用对称卷积/转置卷积构建 `ConvVAE`，解码器末层用 `Sigmoid` 将输出约束在 `[0, 1]` 以匹配 `ToTensor` 归一化范围，通过 `MSE + KLD` 在 CelebA 数据集上训练 300 轮即可完成重建与新样本生成。

---

## 视频来源

https://www.bilibili.com/video/BV1xFxMz1EMS
