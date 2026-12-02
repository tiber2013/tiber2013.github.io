---
title: "第 1 讲 · 从「拟合均值」到「固定去噪映射」：扩散模型为什么胜出"
description: "MIT 6.S183：扩散模型实践导论（IAP 2026） 中文图文笔记"
---

# 第 1 讲｜从「拟合均值」到「固定去噪映射」：扩散模型为什么胜出

> **MIT 6.S183：扩散模型实践导论（IAP 2026） · L01** ｜ 53 分钟 ｜ [原视频](https://www.youtube.com/watch?v=1RbYA_eAt-A)

## 核心结论

本讲是 MIT 6.S183《A Practical Introduction to Diffusion Models》（IAP 2026）的开篇，由 Daniel 讲授，定位是「数学友好」的最小入门：只要求基础概率与期望，不要求测度论，目标是听完就能训练一个扩散模型并从它采样，严格推导留到第二讲。全讲沿一条历史论证推进：经典监督学习只建模条件均值、丢掉不确定性；变分自编码器（Variational Autoencoder, VAE）用证据下界（Evidence Lower Bound, ELBO）逼近似然，却带来模糊生成与后验坍塌；生成对抗网络（Generative Adversarial Network, GAN）改在全变差（Total Variation, TV）距离上做 min-max 博弈，数学更干净却极难训练。扩散模型的取胜之处不是找到了「最优」的噪声到数据映射，而是固定一个去噪过程作为映射、只专心学它——于是既没有似然下界的近似，也没有判别器与对抗。落到实现上，训练几乎全浓缩为一个去噪器的均方误差损失 $L(\theta)=\mathbb{E}\|\epsilon_\theta(x_0+\sigma\epsilon,\sigma)-\epsilon\|^2$，配上 $\sigma_{\min}=0.01$ 到 $\sigma_{\max}=100$ 的对数噪声调度；训练一次得到的 $\epsilon$ 网络，可换用 DDIM、DDPM 等不同采样器而不必重训。

## 一、导论与全讲路线图：为什么把扩散作为主线 [00:03 - 02:35]

开场先定坐标：这是 6.S183 的第二届（IAP 2026），讲者 Daniel 负责前两讲，其余讲次由共同授课的同事们分担。他给出本讲四件事：为什么生成模型有用、连续数据上生成模型的简史（VAEs → GANs → Diffusion → ???）、课程后勤、以及「什么是扩散模型」的短 primer；并说明会先给 VAE 与 GAN 一个很高层的概览，重点落在「扩散里的哪些成分让它比前人好得多」。

课程基调被反复强调为 math friendly：只要具备基础概率与期望的知识就够，不要求测度论或更复杂的统计与概率论。本讲结尾的 primer 只给「如何训练、如何采样」的最小配方，甚至不要求理解背后的数学；真正的数学放到下一讲。这种「先能跑、再懂理」的安排，也决定了本讲大量使用直觉、对比与几何图像，而不是定理证明。

![课程大纲页，列出四个主要议题及生成模型发展脉络 VAEs→GANs→Diffusion](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0001_00-00-53.jpg)

大纲页把四个议题与 VAEs→GANs→Diffusion→??? 的演进写成一条主线，正好对应本讲「先立动机、再评历史、最后落到扩散结构」的叙事顺序，也预告了后续讲次会补上被本讲刻意省去的数学。

## 二、生成式 vs 判别式：从「拟合均值」到「学习整个分布」 [02:35 - 07:59]

经典监督学习（classical supervised learning）的问题设定很简单：给定输入与输出、给定数据，用神经网络或某个函数去拟合，得到能预测结果的模型。几十年来它在无数领域都好用——只要你有历史结果的数据，就能对一组变量预测期望结果。但讲者指出它的根本局限：它只建模了「给定输入时输出的均值」，数据里的其余信息被丢掉了；单看一个均值，你并不知道预测的不确定性有多大。生成时代之前有不少 hack，典型的是训 10 个不同随机种子的模型、看预测方差，可这只是一厢情愿地「希望」不同初始化能替你捕捉方差，并没有真正对数据里的方差建模。

生成式建模（generative modeling）从同样的输入输出对出发，却要学整个分布：给定输入，输出不再是一个点，而是一个可以采样的分布。有了分布，你才能正当地问「输出的方差是多少」「它有几个众数（modes）」；讲者因此说它在很多意义上严格泛化了人们做了几十年的监督式输入—输出配对。这也是它率先在图像生成上起飞的原因：文本到图像本质是多对一（many-to-one）映射。用回归式模型按「微笑」「戴眼镜」这类属性去 prompt，响应是模糊的——因为模型在不同戴眼镜的人之间取平均，眼镜这个属性还在，背景、发色、头发纹理都被冲淡了；换用潜扩散模型（latent diffusion model）则能得到锐利清晰的细节。

生成式模型还解锁了几类回归式模型不易做到的能力：把一个分布的样本变换成另一个分布的样本，例如草图转图像（sketch-to-image），而且可以在非配对（unpaired）数据上做——只有一堆草图和一堆图像、彼此没有对应关系，也能学出变换；图像编辑与合成，一旦有了完整的图像分布，就可以查询「只重采样这一块、那一块」；以及图像修复（image restoration）等。适用条件也随之清楚：当条件到输出本质是多对一、且需要保留高频细节与不确定性时，逐点回归会系统性地模糊，而生成式模型给的是分布而非点估计。

![生成式学习示意图，展示模型输出为概率分布（带置信区间）而非单一确定值](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0002_00-05-16.jpg)

图中输出侧那片表示分布的阴影，把「模型给的是一整条带置信区间的曲线」画了出来，正是本章「不再只给单点、而是学到可采样分布」这一论断的直观对应。

![Sketch-to-Image 粗粒度控制演示，展示草图到生成图像的转换过程](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0003_00-06-39.jpg)

Sketch-to-Image 是正文所说「跨分布、可非配对」能力的具体一例：草图只提供粗粒度（coarse-grained）控制，其余细节由生成模型补全，回归式模型很难这样工作。

## 三、生成模型的形式化定义与最大似然起点 [07:59 - 09:25]

讲者随后给一个「非常不正式」的定义。设数据集 $\mathcal{D}=\{(x,\ell)\}$，样本 $x$ 条件于标签 $\ell$；$\ell$ 可以是离散的图像类别（这是狗、这是猫），也可以是连续随机变量（想生成的人像的年龄），总之很灵活。要学的是带参数 $\theta$ 的模型 $p_\theta(x\mid \ell)$，使得数据对在其中有高似然（high likelihood）。没有标签时就退化成无条件模型（unconditional model）：手里只有一堆数据，只求再来一些同类样本；本讲统一讲条件情形，是为了强调「总可以把它条件化到文本或任何别的东西上」。

最自然的做法，是最大化概率，或等价地最大化对数概率；取对数在那些概率极低的样本上数值更稳定（numerically stable）。讲者说这恰恰也是人们最早想到的路线，直接得到 2013 年的变分自编码器。这一步把「生成」写成了一个可优化的统计目标，也埋下了后面所有麻烦的根源：因为 $p_\theta(x\mid \ell)$ 里含一个难以直接处理的积分，最大化它并不像写出来那么简单。

## 四、VAE 与 ELBO：把似然改写成可优化下界 [09:25 - 14:05]

变分自编码器（VAE，Kingma & Welling, 2013）的第一步是引入隐变量 $z\sim\mathcal{N}(0,I)$，把边缘似然改写成恒等式：

$$\log p_\theta(x\mid \ell) = \log\int p_\theta(x\mid z,\ell)\,p(z)\,dz$$

只是添了一个变量、随即把它积分掉，本身没有近似。接着用解码器（decoder）$h_\theta(z,\ell)\to x$ 去建模 $p_\theta(x\mid z,\ell)$：给它一个 $z$，它预测 $x$ 的均值或分布；再用编码器（encoder）$g_\theta(x,\ell)\to z$ 给出 $q_\theta(z\mid x,\ell)$。可光有解码器时，这个积分很难直接最大化，于是用 Jensen 不等式取证据下界（ELBO），把 log 挪进积分、得到关于 $z\sim q_\theta$ 的期望，重排成两项：

$$\log p_\theta(x\mid \ell) \ge -D_{\mathrm{KL}}\big(q_\theta(z\mid x,\ell)\,\|\,p(z)\big) + \mathbb{E}_{z\sim q_\theta(z\mid x)}\big[\log p_\theta(x\mid z,\ell)\big]$$

第一项 KL 散度（Kullback–Leibler divergence）是分布空间里的一种「距离」，它让编码器产生的 $z$ 去匹配我们自选的先验 $p(z)$；第二项是重构／自编码：把 $x$ 编成 $z$ 再解回 $x$，尽量让两者一致。讲者评价这两个成分都很自然。而且理论上若同时对 $Q$ 与 $P$（即 $g$ 与 $h$）做优化，这个不等式是紧的（tight），被丢掉的那一项可以被压到零，于是最大化 ELBO 就等价于最大化对数似然。

把分布具体化就能得到可计算的形式：取 $p(z)=\mathcal{N}(0,I)$、$p_\theta(x\mid z,\ell)=\mathcal{N}(h_\theta(z,\ell),\sigma_1^2 I)$、$q_\theta(z\mid x,\ell)=\mathcal{N}(g_\theta(x,\ell),\sigma_2^2 I)$，下界化简为

$$\log p_\theta(x\mid \ell) \ge -\frac{1}{2}\|g_\theta(x,\ell)\|^2 - \frac{1}{2\sigma_1^{2}}\,\mathbb{E}_{\epsilon\sim\mathcal{N}(0,I)}\Big[\big\|h_\theta\big(g_\theta(x,\ell)+\sigma_2\epsilon,\ \ell\big)-x\big\|^2\Big] + C$$

第一项是对编码器输出的正则（别让它 blow up）；当 $\sigma_2=0$ 时，第二项干脆就是「编码再解码要还原回原 $x$」的重构误差。到这里，一个抽象的概率目标被彻底翻译成了一个能写进代码的损失函数。

![VAE (2013) 架构定义：编码器、解码器及边缘似然积分公式](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0004_00-10-32.jpg)

这一页把编码器 $g_\theta$、解码器 $h_\theta$ 与那个边缘似然积分摆在一起，是本章整条推导的起点。

![ELBO分解为KL散度项（匹配先验）和重构期望项（自编码）的公式](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0005_00-12-17.jpg)

ELBO 在这里被拆成「匹配先验」的 KL 项与「自编码」的期望项，对应正文里两个自然成分各自的来历。

![假设高斯分布后简化得到的VAE具体损失函数形式](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0006_00-14-02.jpg)

高斯假设下的具体损失把抽象下界变成可计算的正则项加重构项，正是前面「翻译进代码」那一步的结果。

## 五、VAE 的两大困境：模糊生成与后验坍塌 [14:05 - 17:00]

麻烦随即出现，而且是两个互相咬合的问题。第一，生成模糊、抓不住细粒度细节。直觉原因正是自编码本身：$x$ 被压进低维 $z$，相当于把图像投影到某个流形（manifold）上，特征相似的人脸会被编到相近的 $z$；解码器从 $z$ 回到人脸时，不得不对所有映射到同一个 $z$ 的 $x$ 取平均，于是头发纹理这类高频细节被平均掉、糊掉。这其实是上一章「多对一」在隐空间里的翻版。

一个自然的补救是换更强的解码器，指望它能把相近的 latent 区分开、补回高频细节。但讲者立刻指出此路不通，因为还有第二个问题：后验坍塌（posterior collapse）。回头看 ELBO，没有任何一项强制模型使用 $z$——解码器 $p_\theta(x\mid z,\ell)$ 完全可以独立于喂进来的 $z$ 去生成 $x$，独自扛下整个数据分布；这时编码器的输出根本没被「看」，也就没有梯度告诉它该预测什么 latent，于是 $q_\theta(z\mid x)=p(z)$，隐变量变得不含信息。

最反直觉、也最致命的一点是：解码器越强，这个失败模式越严重。所以「用更强解码器修模糊」这条路被同时堵死，第一个问题也就没了廉价的解法。讲者说正是这两个孪生问题，让 VAE 研究在 2010 年代末触到天花板、逐渐淡出。它留给下一代的教训很直接（下一章开头会点明）：不要再去优化数据似然的界，改到分布层面直接优化。适用条件也因此清楚：凡是目标里含「可忽略的隐变量 + 逐点重构损失」，都要警惕后验坍塌与平均模糊。

![VAE后验坍塌问题及ELBO损失函数推导，指出解码器无需查看z即可捕获分布](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0007_00-15-48.jpg)

这一页把 $q_\theta(z\mid x)=p(z)$ 写进公式，并点明「解码器不看 $z$ 也能捕获整个分布、模型越强越糟」，是本章两个困境合流的直接证据。

## 六、GAN：在分布层面用 TV 距离做 min-max 博弈 [17:00 - 21:32]

2015 年的生成对抗网络（GAN）正是对模糊问题的修正，而它从 VAE 学到的教训被课件写成一句话：不要用数据似然的界，去优化分布本身。所用的度量是全变差距离（Total Variation distance, TV），它衡量学到的模型分布与真实分布在概率上的总差异：

$$TV(p_\theta, p^\star) = \int \big|p_\theta(x\mid \ell) - p^\star(x\mid \ell)\big|\,dx$$

直接对着这个积分优化看着很难，但它有一个可优化的对偶（dual）改写：

$$TV(p_\theta, p^\star) = \sup_{f,\ |f|\le 1}\ \mathbb{E}_{p_\theta}\big[f(x)\big] - \mathbb{E}_{p^\star}\big[f(x)\big]$$

对 $|f|\le 1$ 的函数取上确界；使上式最大的那个 $f$，正是最会分辨「样本来自 $p_\theta$ 还是 $p^\star$」的分类器。讲者说对偶机制的细节对理解扩散并不重要，重要的是它把一个看似不可优化的量变成了可优化的形式。

把它组装成生成模型：生成器 $G_\theta(z,\ell)$ 把噪声 $z$ 映成数据 $x$，判别器 $D_\psi(x,\ell)\in[-1,1]$ 判断输入是真还是生成（假 $-1$、真 $1$，或反过来），损失为

$$L(x,\ell) = D_\psi(x,\ell) - D_\psi\big(G_\theta(z,\ell),\ \ell\big)$$

整体是一个 min-max 目标：

$$\min_\theta\ \max_\psi\ \mathbb{E}_{x,\ell}\Big[D_\psi(x,\ell) - D_\psi\big(G_\theta(z,\ell),\ell\big)\Big]$$

几何上，在「所有从噪声分布到数据分布的映射」构成的空间里，当前生成器给出的映射还不够像数据，判别器则提供梯度、告诉生成器该往哪个方向改才更接近数据分布。数学上这很干净：真的在优化 TV 距离，没有下界、没有 ELBO 那种近似。

代价在工程上。生成器的梯度来自判别器，二者目标天然冲突：任一方容量过大都会压过另一方；盯着损失曲线也常常看不出到底有没有在 work；要让它跑起来需要大量 hack 与精心调参。讲者仍给了它一个公平的评价：调得好的 GAN 在很多设定下依旧是 SOTA，按参数量算生成质量很有竞争力；人们少用它不是因为效果差，而是因为太难训。课件那张方法对比表也把取舍摆得很直白——GAN 一栏的 NFE（函数求值次数）是 1，diffusion/flow 一栏则是 $250\times2$ 这类多步，后者用更多步数换来了训练稳定性与质量。

![GAN的TV距离替代公式及生成器与判别器的定义](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0008_00-19-18.jpg)

这一页把 TV 距离的积分式与对偶上确界式并排，再接上生成器／判别器的损失，是本章 min-max 目标最完整的出处。

## 七、扩散为何胜出：固定去噪映射，无近似、无对抗 [21:32 - 22:50]

于是轮到本系列的主角。讲者列出两篇奠基论文：Score-based generative modeling through stochastic differential equations（2019，Song 等）与 Denoising Diffusion Probabilistic Models（DDPM，2020，Ho 等）。他特意补了一句研究品味上的观察：后者出得稍晚，但实证效果（empirics）好得多，因此反而更流行。

课件把核心思想压成两行：Fix a specific map from noise → data in the form of a denoising process；No approximations, no min/max or discriminator。与 GAN 的对照最见功力——GAN 是在「所有噪声→数据映射」里优化一个任意映射；扩散不去找最优映射，而是先固定一个由去噪过程给出的特定映射，然后只专心学这一个映射。讲者承认它可能不是最优的映射，但换来的是结构上的极大简化：没有似然下界的近似（绕开 VAE 的 ELBO）、没有 min-max 对抗、没有判别器（绕开 GAN）。换句话说，VAE 的模糊／坍塌与 GAN 的训练不稳，不是被更复杂的技巧治好的，而是被「固定映射」这个设计选择在根上绕开了；生成目标退化成一个普通的监督回归——从加噪样本预测被加进去的噪声。

课程推荐阅读补了另一层视角：Yang Song 的教程把生成模型分为似然型（likelihood-based，要么限制架构让归一化常数可算、要么用代理目标近似最大似然）与隐式型（implicit，如 GAN，用采样过程隐式表示分布，常需对抗训练且易 mode collapse）；score-based／扩散走的是第三条路——改去建模对数密度的梯度（score）或用去噪目标，既避开难算的归一化常数，也不需要对抗。Lilian Weng 的教程同样强调扩散用固定过程学习、隐变量与数据同维，因而兼具可解析处理与灵活拟合复杂结构的能力。适用条件也就清楚了：当你要的是「训练稳定、能规模化、采样器可替换」而不是「单步出样最快」时，这个固定映射的取舍才最划算。

![扩散模型（Diffusion）的起源介绍，列出了两篇奠基性论文及核心思想](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0009_00-21-32.jpg)

这一页把两篇论文与 "No approximations, no min/max or discriminator" 放在同一张幻灯片上，是本章「扩散为何胜出」最直接的证据。

## 八、课程安排与后勤：六讲脉络、评分与实践资源 [22:50 - 28:57]

进入正题前先交代课程地图。全课六讲：1 Introduction（Daniel，本讲）；2 Interpretations / perspectives（Daniel，扩散的不同数学视角与更多数学）；3 Conditioning and guidance（Cole，如何组合两个模型、以及当今生成建模的诸多技巧）；4 Score distillation and additional topics（Artem，修复扩散速度问题的较新模型）；5 Additional applications（Chenyang，机器人等不同领域）；6 Generalization and conclusion（Chris，退一步问「扩散模型为什么会泛化、为什么不只会复述训练数据」）。课堂问答里还补了一句：应用讲次上一届覆盖过 video、点云／3D 生成、蛋白质生成等综述，今年会按各领域进展更新，robotics 肯定在其中，但当时具体清单尚未定。

行政信息很密。共有 5 位 course staff，都是博士生或已毕业，Daniel 讲前两讲、其余每人一讲，可邮件提问。课程排在 M/W/F 10:00–11:00（1 月 5 日至 16 日，教室 32-144），课件与录像课后挂到网页，讨论用 Piazza，课后发反馈表，方便把大家加进 GradeScope 并登记出勤。评分是 P/D/F，18 分及以上及格：出勤与参与 6 分，Problem Sets 12 分（两个 pset，各含一道理论题加一个 Google Colab Python notebook 填空，按完成度给分、不必紧张；pset 1 课后上线、本周五截止），Mini Project 4 分（开放选题，可以训一个扩散模型做自己感兴趣的任务，也可以用预训练模型加 guidance 做点新东西，报告期末交、时间可灵活顺延，而且不是拿满分的必需项）。另有两次 office hours（周四、周二）主要面向 pset 与 mini project。课程主页补充的先修是 Python、基础线性代数、概率与数学成熟度（如 18.06 / 18.02 / 6.042），有 PyTorch 经验更好；目标是让人说清扩散模型的组件、理解其理论视角、能控制预训练模型的采样、并能在自定义数据上训练。

![课程大纲页面，列出了六个主要章节及其对应的讲师](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0010_00-23-41.jpg)

六讲目录页把口述的章节顺序与讲师分工固定下来，也预告了第二讲补数学、第三讲起讲条件与蒸馏，正好解释本讲为何刻意停在直觉层面。

![课程评分标准幻灯片，列出出勤、作业和迷你项目的具体分值要求](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0011_00-27-12.jpg)

评分页给出 6／12／4 的分值拆分与 18 分及格线，对应正文里「按完成度给分、mini project 可选」的行政细节。

## 九、扩散模型的直觉：前向加噪、反向去噪与去噪器训练目标 [28:57 - 32:50]

讲者明说接下来是「非常不正式、不严谨」的版本：只给最小知识，让人能训练、能采样，却未必真正理解背后的数学；细讲留到第二讲。灵感来自物理中的扩散过程、也就是布朗运动（Brownian motion）：他提到 2019 年那篇「原始去噪扩散论文」之外还有一篇 2015 年更早的工作，已具备多数要素却没能跑通（课程资料把这条脉络列为 Sohl-Dickstein 等 2015 的《Deep Unsupervised Learning using Nonequilibrium Thermodynamics》），核心设问始终是——能不能把一个加噪过程反过来。

于是有前向过程（forward process）：从一张猫图开始逐步加噪，直到只剩纯噪声；以及要学的反向过程（reverse process）：从纯噪声出发，慢慢走回数据点。课件把它写成「扩散模型学习逆过程以从噪声恢复数据」。落到实践，真正要估计的是一个噪声向量：给定噪声水平 $\sigma>0$（决定加多少噪）和加噪输入 $x_\sigma\in\mathbb{R}^n$，对数据流形 $\mathcal{K}$ 上某个 $x_0$ 有

$$x_\sigma \approx x_0 + \sigma\epsilon$$

任务是从 $x_\sigma$ 回到 $x_0$，做法就是预测被加进去的 $\epsilon$。于是训练目标收敛成一个去噪器（denoiser）$\epsilon_\theta$ 的最小二乘——它把 $\mathbb{R}^n$ 中的加噪样本与噪声水平 $\sigma\in\mathbb{R}_+$ 映射为同维的 $\mathbb{R}^n$ 向量：

$$L(\theta) := \mathbb{E}_{x_0,\ \sigma,\ \epsilon}\Big[\big\|\epsilon_\theta(x_0+\sigma\epsilon,\ \sigma)-\epsilon\big\|^2\Big]$$

其中 $x_0$ 取自训练数据、$\sigma$ 取自训练噪声调度、$\epsilon\sim\mathcal{N}(0,I_n)$ 是独立同分布高斯。讲者强调「这一个损失几乎就是训练扩散模型所需的全部」，简单得惊人。一旦预测出 $\epsilon$，就能「在某种意义上」回到 $x_0$；他还预告预测目标有若干等价写法——不一定非预测 $\epsilon$，也可以直接预测 $x_0$，等价性下一讲再讲，而 DDPM 的原始形式就是预测 $\epsilon$。

值得停一下对比：这个目标里既没有 VAE 的 KL 项与积分，也没有 GAN 的判别器，它只是一个有干净损失曲线的标准监督回归。上一章「固定映射」所承诺的稳定性，到这里第一次变成了看得见的形式。

![布朗运动模拟路径图，展示扩散过程的随机轨迹及分布](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0012_00-29-50.jpg)

布朗运动模拟路径把「扩散过程」这个物理灵感画成 $X_t,\ t\in[0,T]$ 的随机轨迹，正是本章前向加噪、反向去噪的直觉来源。

![去噪器训练目标幻灯片，展示最小化均方误差的损失函数 L(θ) 及采样策略](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0013_00-32-28.jpg)

这一页把 $L(\theta)$ 与 $x_0,\sigma,\epsilon$ 三处采样来源并列，是本章训练目标与下一章噪声调度之间的衔接点。

## 十、噪声调度、玩具模型与网络架构 [32:50 - 40:40]

有了损失，第一个待定问题是 $\sigma$ 怎么选。讲者给的范围是 0.01 到 100（课件写作 $\sigma_{\min}=0.01$、$\sigma_{\max}=100$）；把区间离散成一组调度 $\sigma\sim\{\sigma_1,\dots,\sigma_N\}$，课件给的典型值是 100–1000 个离散噪声级，而讲者课上把可用步数说得更宽——约 30 到 1000 步，取决于你想在去噪过程里走多少步。调度是 application specific 的：训练与采样时 $\sigma$ 的分布、以及逐步加噪的最佳速率都依赖要建模的数据，往往得扫一组参数才找得到最合适的；课件图里并排比较了 Cosine、EDM training、EDM sampling 等曲线，讲师教程也列了 DDPM、LDM、log-linear 等不同 Schedule。

典型做法是对数尺度：令 $\lambda=\log\sigma$，在 log 空间均匀采样再变换回来。好处是低噪声段同样被充分覆盖——$\sigma$ 从 0.01 到 0.1 的间距，和 10 到 100 的间距，在训练里获得差不多的代表性，而低噪声水平恰恰更关键。讲者说实践中这套最有效，但仍依数据而定。这里还有本讲最实用的一句对比：扩散不像 GAN 或 VAE 那样会因架构、调度不当而灾难性失败——「用 100 步加一个合理的噪声调度通常就能 work」，最坏也只是比精调过的人略差一点，不必担心训练整个崩掉。

模型长什么样？以 2D 螺旋（2D spiral，教程里称 Swiss roll）玩具数据集为例：对它加不同 $\sigma$ 的噪声，就得到不同噪声水平下的数据集，这是模型的一路输入。另一路是噪声水平本身——标量 $\sigma$ 得先让模型知道。用 $\sin(\log\sigma/2)$ 与 $\cos(\log\sigma/2)$ 组成一个二维特征向量，和加噪样本拼接后送进网络；教程里给出这段嵌入，并说明许多扩散模型用正弦位置嵌入，但这个二维版本对玩具数据同样够用，配一个多层感知机（Multi-Layer Perceptron, MLP）足矣——「十年前那种简单网络」。

```python
def get_sigma_embeds(sigma):
    sigma = sigma.unsqueeze(1)
    return torch.cat([torch.sin(torch.log(sigma) / 2),
                      torch.cos(torch.log(sigma) / 2)], dim=1)
```

图像上则是两类主流骨干。其一是卷积 U-Net：堆叠卷积把图像压到很低维，再用转置卷积（transpose convolutions）把尺寸升回原样，输入一张加噪图、输出想去掉的噪声向量；课件里 U-Net 侧标着 GroupNorm、SiLU、Conv 3×3、Attention 等模块。其二是 Diffusion Transformer（DiT）：把图像按 patch（讲者举例 5×5 的小块）经简单嵌入变成一串 token，从左上到右下排成序列，再用标准 Transformer 处理；课件里的 DiT Block 是 adaLN-Zero 加多头自注意力。讲者说 patch-wise transformers 是当前 SOTA，原论文用 U-Net 也能出非常好的结果（「对 U-Net 没有不敬」）；但扩散最讨喜的性质是——架构只要合理就都能得到不错结果，不像 GAN／VAE 那样必须反复折腾架构。

![训练噪声调度幻灯片，包含噪声水平范围说明及Cosine/EDM调度曲线对比图](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0014_00-34-13.jpg)

调度页把 0.01–100 的范围、离散噪声级数量与 Cosine／EDM 曲线放在一处，是本章「该用哪些噪声水平」的依据。

![玩具模型示意图，展示2D螺旋数据集加噪过程及噪声水平嵌入（sin/cos）方法](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0015_00-36-51.jpg)

玩具模型页把 2D 螺旋加噪与 sin/cos 噪声嵌入画成两路输入，对应正文里「标量 $\sigma$ 要先变成特征向量、再与数据拼接」的做法。

![常用扩散模型架构对比：卷积U-Net与基于Patch的Transformer (DiT)](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0016_00-39-29.jpg)

架构对比页把 U-Net 的卷积块与 DiT 的 patch／注意力块并排，对应正文「卷积下采样上采样 vs patch 序列」两条主流骨干。

## 十一、训练循环、损失曲线与「去噪器学到了什么」 [40:40 - 44:51]

把上一章的配方写成代码，课件与讲师教程给出的是几乎同一段训练循环（此处保留课件中的写法）：

```python
def training_loop(loader: DataLoader, model: nn.Module,
                  schedule: Schedule, epochs: int = 10000):
    optimizer = torch.optim.Adam(model.parameters())
    for _ in range(epochs):
        for x0 in loader:
            optimizer.zero_grad()
            sigma, eps = generate_train_sample(x0, schedule)
            eps_hat = model(x0 + sigma * eps, sigma)
            loss = nn.MSELoss()(eps_hat, eps)
            optimizer.backward(loss)
            optimizer.step()
```

逐行对得上前面的推导：从 loader 取一批 $x_0$；`generate_train_sample` 按调度采 $\sigma$、用 `torch.randn_like` 采 $\epsilon$；`x0 + sigma * eps` 造出加噪样本；模型预测 $\hat\epsilon$；`nn.MSELoss` 就是 $L(\theta)$；再反向传播、Adam 步进。讲者特别强调它的损失曲线非常干净，能直接看出模型何时收敛、何时欠拟合、何时过拟合——这与 GAN「盯着曲线也不知道有没有在 work」恰成对照，也是「固定去噪映射」在工程上最直接的回报。

接着可以把学到的去噪器画成随 $\sigma$ 参数化的向量场：对每个 $x$ 与不同 $\sigma$，画 $x-\sigma\epsilon_\theta(x,\sigma)$，也就是模型预测的 $\hat x_0$。$\sigma$ 很大时，数据已被彻底噪声化，模型基本返回全体数据的均值；$\sigma$ 很小时，箭头指向离当前点最近的数据点、告诉你该往哪个方向走。

讲者进一步给出「最优去噪器」的直觉：给定一批数据点，使 $L(\theta)$ 最小的 $\epsilon^*$ 是它们的加权平均，权重由 $x_\sigma$ 到各 $x_0$ 的距离决定。课件与讲师教程把它写成有限集合 $\mathcal{K}$ 上的闭式解：

$$\epsilon^*(x_\sigma,\sigma) = \frac{\sum_{x_0\in\mathcal{K}}(x_\sigma-x_0)\exp\!\big(-\|x_\sigma-x_0\|^2/2\sigma^2\big)}{\sigma\sum_{x_0\in\mathcal{K}}\exp\!\big(-\|x_\sigma-x_0\|^2/2\sigma^2\big)}$$

这是个 softmax 型加权：噪声大时权重摊平、指向全体数据的均值；噪声小时权重集中到最近的 $x_0$。于是有了本讲最重要的几何解释——模型其实学到了「到数据流形表面的距离／方向」：若要生成猫，模型给出指向「猫」这个流形表面的方向，而加进去的噪声正是离开表面的方向。

课件把这个解释写得更严整。集合的距离函数 $\mathrm{dist}_{\mathcal{K}}(x)=\inf\{\|x-x_0\|:x_0\in\mathcal{K}\}$ 处处不可导、梯度不连续，因而难学；改用 $\sigma$-平滑距离（softmin）

$$\mathrm{dist}_{\mathcal{K}}(x,\sigma) = -\sigma^2\log\Big(\sum_{x_0\in\mathcal{K}}\exp\big(-\|x_0-x\|^2/2\sigma^2\big)\Big)$$

并给出定理

$$\frac{1}{2}\nabla_x\,\mathrm{dist}_{\mathcal{K}}^2(x,\sigma) = \sigma\,\epsilon^*(x,\sigma)$$

也就是说，去噪器学到的正是「平滑距离函数的梯度」。讲师教程把这个视角推到底：低噪声时大部分噪声与数据流形正交，去噪近似于向流形做投影（projection）；DDIM 采样可看作在平方距离函数上做梯度下降，步长为 $1-\sigma_{t-1}/\sigma_t$，而几何（log-linear）递减的 $\sigma_t$ 序列是能保证相对误差可控、采样收敛的「可采纳调度」。这也回头解释了为什么训练非要在很宽的 $\sigma$ 范围里覆盖：低噪声端与高噪声端对应着两种截然不同、却都必需的行为。

![玩具模型训练循环代码、损失曲线及不同噪声水平下的去噪向量场可视化](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0017_00-42-07.jpg)

这一页把训练循环、随 epoch 下降的损失曲线与不同 $\sigma$ 下的 $\hat x_0$ 向量场叠在一起，正好串起本章「代码—收敛—去噪器在预测什么」三段。

## 十二、采样：DDIM / DDPM 更新式与「训练一次、多种采样」 [44:51 - 52:38]

最后一步是从 $\epsilon_\theta$ 得到样本。给定加噪的 $x_\sigma$ 与 $\sigma$，去噪器给出干净数据的估计

$$x_0 \approx \hat{x}_0(x_\sigma,\sigma) := x_\sigma - \sigma\,\epsilon_\theta(x_\sigma,\sigma)$$

采样从初始噪声 $x_T$ 出发（$t$ 大、$\sigma$ 大时近似已被完全噪声化的纯噪声），沿模型给出的 $\epsilon$ 方向一步步走回数据。讲者说 $t$ 与 $\sigma$ 可视为等价：$x_0$ 对应 $\sigma=0$，$t$ 增大则 $\sigma$ 增大；前向时间是加噪、反向时间是去噪，所有采样算法都是构造一列 $x_t$ 逐时间倒退。每步「把 $\epsilon$ 预测加到当前迭代上」看着像在积分、像黎曼和（Riemann sum），他说这确实就是某个积分的离散化，严格来源留到下一讲。

确定性的是 DDIM（Denoising Diffusion Implicit Models）更新：

$$x_{t-1} = x_t + (\sigma_{t-1}-\sigma_t)\,\epsilon_\theta(x_t,\sigma_t)$$

（讲师教程写作等价的 $x_{t-1}=x_t-(\sigma_t-\sigma_{t-1})\epsilon_\theta(x_t,\sigma_t)$。）给定 $x_T$，它确定性地流回 $x_0$；课件给出 Algorithm 1 与对应的采样器代码：

```python
@torch.no_grad()
def samples_ddim(model : torch.nn.Module,
    sigmas : torch.FloatTensor,
    xt : Optional[torch.FloatTensor] = None,
    batchsize : int = 1):
    model.eval()
    accelerator = Accelerator()
    xt = model.rand_input(batchsize).to(accelerator.device) * sigmas[0]
    for i, (sig, sig_prev) in enumerate(pairwise(sigmas)):
        xt = xt - (sig - sig_prev) * model.predict_eps(xt, sig.to(xt))
    return xt
```

概率性的则是 DDPM（原始论文引入的那一个），在反向过程里额外注入噪声：

$$x_{t-1} = x_t + (\sigma_{t'}-\sigma_t)\,\epsilon_\theta(x_t,\sigma_t) + \eta\, w_t,\qquad w_t\sim\mathcal{N}(0,I)$$

其中 $\sigma_{t-1}=\sigma_t^{\mu}\sigma_{t'}^{1-\mu}$（$0\le\mu<1$），$\eta=\sqrt{\sigma_{t-1}^2-\sigma_{t'}^2}$，且 $\sigma_{t'}<\sigma_{t-1}<\sigma_t$；课件注明若 $\mathbb{E}\|w_t\|^2=\|\epsilon_\theta(x_t,\sigma_t)\|^2$，这个 $\eta$ 使更新范数在期望上保持一致，讲师教程还补了一句 $\mu=1/2$ 时正好还原 DDPM。讲者的直观是：调这个随机性参数，反向过程会越来越随机，却依然忠实地反演加噪过程；DDIM 给定 $x_T$ 是一条确定的流，DDPM 则是一个随机过程。收尾问答里他解释那张图——细线是模型学到的、归一化的 $\epsilon$ 方向，红线是这个过程实际生成的样本 $x_t$ 随时间的值，从大 $t$ 的纯噪声起步、逐步倒退，相当于用模型在积分一条 ODE。

最要紧的工程结论是：所有采样器共用同一个 $\epsilon$ 网络，训练过程完全相同；换采样算法只改推理时的更新式，在速度与复杂度之间做取舍，不必重训模型。这也让「组合两个扩散模型、从两个分布的混合里采样」成为可能，因为大家都依赖同一个 $\epsilon$ 预测；采样器设计本身至今仍是活跃研究领域，后续讲次会展开。讲者最后收束到资源：另一位讲师写的入门博客（Chenyang Yuan 的《Diffusion models from scratch》）、课程 pset 要用的 smalldiffusion 代码库（核心不到 100 行的可读 PyTorch，从本讲的 2D 螺旋到人脸、猫狗图像都有例子）、以及课件末尾推荐的 EDM（《Elucidating the Design Space of Diffusion-Based Generative Models》）和《Analyzing and Improving the Training Dynamics of Diffusion Models》；散场前请填背景调查与出勤表。

![扩散模型采样原理幻灯片，展示去噪器估计公式及从噪声点逐步回归数据分布的几何示意图](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0018_00-45-38.jpg)

这一页给出 $\hat x_0=x_\sigma-\sigma\epsilon_\theta$ 与从噪声点走回数据流形 $\mathcal{K}$ 的几何示意，是本章「先估干净点、再迭代回退」的起点。

![概率采样幻灯片，对比了确定性DDIM与随机性DDPM的更新公式及参数定义](/coursenotes/mit-6s183-diffusion-iap-2026/l01-introduction-to-diffusion/kf_0019_00-48-16.jpg)

这一页把确定性 DDIM 与带 $\eta w_t$ 的 DDPM 更新式并列，正是本章「训练一次、换采样器不必重训」的公式依据。

## 要点回顾

- 本讲是 6.S183 的数学友好型入门：只需概率与期望基础，目标是能训练、能采样，严格推导留到第二讲。
- 经典监督学习只建模条件均值，丢失不确定性；生成式模型学整个可采样分布，能读方差与众数，严格泛化点估计。
- 文本到图像是多对一映射：回归式模型在不同样本间取平均而模糊，潜扩散模型保留锐利细节；还解锁非配对的 sketch-to-image、图像编辑合成与修复。
- 形式化目标是学 $p_\theta(x\mid\ell)$ 并最大化 log 似然；取对数在低概率样本上更数值稳定，这一步直接引出 VAE。
- VAE 用 Jensen 不等式把边缘似然换成 ELBO＝KL 匹配先验项 ＋ 重构项；高斯假设下化简为编码器正则项 ＋ 自编码重构损失。
- VAE 的两大困境：低维 $z$ 迫使解码器平均而模糊；后验坍塌让解码器忽略 $z$，且模型越强越糟。教训是别再优化似然界。
- GAN 改在 TV 距离上做 $\min_\theta\max_\psi$ 博弈，对偶形式使目标可优化、无下界近似，但对抗训练极不稳定；效果仍 SOTA，代价是 NFE 与质量之间的取舍。
- 扩散的核心是固定一个去噪映射并只学它：无近似、无 min-max、无判别器，把生成退化成「从加噪样本预测噪声」的监督回归。
- 训练目标就是 $L(\theta)=\mathbb{E}\|\epsilon_\theta(x_0+\sigma\epsilon,\sigma)-\epsilon\|^2$；$\sigma$ 取 $0.01$ 到 $100$、按 $\lambda=\log\sigma$ 对数均匀采样，100 步加合理调度通常就能 work。
- 2D 螺旋玩具用 $\sin/\cos$ 噪声水平嵌入加 MLP；图像骨干是卷积 U-Net 或 patch 化的 DiT，架构合理即可。
- 去噪器在大 $\sigma$ 指向数据均值、小 $\sigma$ 指向最近数据点；闭式解是 softmax 加权平均，定理 $\tfrac12\nabla\mathrm{dist}^2=\sigma\epsilon^*$ 说明它学到的是平滑距离函数的梯度（近似向流形投影）。
- 采样从 $x_T$ 迭代回退：DDIM 确定性更新、DDPM 注入 $\eta w_t$ 的随机更新；所有采样器共用同一 $\epsilon$ 网络，换采样器不必重训。

## 视频来源

https://www.youtube.com/watch?v=1RbYA_eAt-A
