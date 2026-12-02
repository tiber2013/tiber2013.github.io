---
title: "第 6 讲 · 扩散模型中的泛化：记忆、归纳偏置与全课总结"
description: "MIT 6.S183：扩散模型实践导论（IAP 2026） 中文图文笔记"
---

# 第 6 讲｜扩散模型中的泛化：记忆、归纳偏置与全课总结

> **MIT 6.S183：扩散模型实践导论（IAP 2026） · L06** ｜ 37 分钟 ｜ [原视频](https://www.youtube.com/watch?v=50Ksf6NQE5c)

## 核心结论

扩散模型（Diffusion Models）的「泛化（Generalization）」被拆成两层来问：非正式地，它要生成新颖且真实的样本；形式化地，它在真实分布上的平均对数似然（log-likelihood）要相对训练集上的经验对数似然足够大。实证上它确实大多在泛化——Somepalli 等人（2022）发现 Stable Diffusion 至少 $1.88\%$ 的样本复制了训练内容、足以触发版权诉讼，但反过来约 $98\%$ 的样本仍是新颖的。真正反直觉的是第三问：按训练目标，有限训练集上的理想去噪器（Denoiser）有唯一闭式解，而用这个解做生成只能复述训练数据，因此「能泛化」恰恰意味着我们没能求解训练问题——这既不同于经典过拟合，也无法用双下降（Double Descent）或 grokking 解释。本讲据此把泛化归因于三类因素的交互：神经网络的归纳偏置（Inductive Bias）、以梯度下降与早停为核心的训练过程、以及数据本身的几何结构，并给出面向从业者的预测与「模拟泛化」展望。

## 一、定位：全课脉络与本讲要回答的四个问题 [00:00 - 01:45]

![MIT 6.S183 课程第6讲标题页，主题为扩散模型中的泛化性](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0001_00-00-00.jpg)

图注：标题页给出本讲的坐标系——MIT 6.S183（IAP 2026）第 6 讲、主题 Generalization in diffusion models、讲师 Chris Scarvelis、日期 2026 年 1 月 16 日，对应本章先交代「这是全课最后一讲」的定位。

本讲是《A Practical Introduction to Diffusion Models》的收官一讲，讲师先回扣前五讲的路径：第 1 讲从生成建模简史讲到扩散模型这一当前最先进的生成方法；第 2 讲给出理论视角；第 3 讲讨论用条件化与引导（Conditioning and Guidance）控制输出；第 4 讲进入分数蒸馏（Score Distillation）与高级应用；第 5 讲（本周三、倒数第二讲）转向机器人学中的扩散应用。这条线索也和课程主页 lectures 大纲一致：从 DDPM/DDIM 的推导、SDE 反演与概率流 ODE，到控制、蒸馏与应用，逐层把一个「把噪声逐步细化成结构化数据」的模型讲透。有了这层铺垫，最后一讲转向一个更根本、也更少被实践者追问的问题——模型凭什么能生成它从没见过的东西。

![今日主题页，明确本次讲座聚焦于扩散模型的泛化性](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0002_00-01-15.jpg)

图注：过渡页只写了「Today… Generalization in diffusion models.」，点明本讲不再新增采样技巧，而是集中处理「泛化」这条主线，与下面列出的四个设问相呼应。

讲师把本讲压缩成四个递进的设问：① 扩散模型「泛化」到底是什么意思；② 它们实际上泛化了吗；③ 它们「该」泛化吗（结论是：按训练目标看，泛化本不该发生，因此这一问才是全讲最反直觉的地方）；④ 如果既泛化又不该泛化，那究竟是什么机制带来了泛化。前两问建立定义与事实，第三问制造张力，第四问用近两年的一批文献做「旋风式巡览」。这个「定义—事实—悖论—机制」的结构，正是后面十一章的组织逻辑。

## 二、泛化的两种定义：从「新颖且真实」到对数似然 [01:45 - 04:33]

非正式定义最直白：一个扩散模型泛化，当且仅当它生成「新颖（novel）且真实（realistic）」的样本。「新颖」含义清楚——生成的数据不在训练集里；「真实」则被讲师明确判为本质上主观的判据：领域里虽有 Fréchet Inception 距离（Fréchet Inception Distance, FID；转写里简称 inception distance）这类定量指标，但它们对样本质量只是很不完美的度量，课件也把这一点单独标注出来。

形式化定义要绕一点弯。前几讲已经把扩散模型看成编码了一个概率分布 $p_\theta$；我们通常只关心从它采样，但其实也能查询某一样本 $z$ 的对数似然（log-likelihood）$\log p_\theta(z)$。技术细节讲师一笔带过：对概率流常微分方程（Probability Flow ODE）套用连续变量变换公式（continuous change of variables formula）即可算出精确对数似然——这条路径在课程推荐的 Yang Song 教程里有完整展开，概率流 ODE 与反向 SDE 共享同一族边缘分布 $\{p_t(\mathbf{x})\}_{t\in[0,T]}$，因此具备连续归一化流那样的精确似然计算能力。于是「泛化」被写成两个量的比较：

$$\mathbb{E}_{z\sim\mathcal{K}}\!\left[\log p_\theta(z)\right]$$

是模型在真实（目标）分布 $\mathcal{K}$ 上的平均对数似然，而

$$\frac{1}{n}\sum_{i=1}^{n}\log p_\theta(x_i)$$

是它在 $n$ 个训练样本上的经验对数似然（empirical log-likelihood）。当前者相对后者「足够大」时，称模型泛化：只记忆的模型把概率密度尖峰全堆在训练样本附近，经验似然极高却在样本之间的广大区域似然极低；真正泛化的模型则把似然较均匀地铺到整个目标分布上。

![泛化能力对比图，左侧展示仅拟合训练样本的差泛化，右侧展示覆盖完整圆环的好泛化](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0003_00-03-18.jpg)

图注：圆环示例把定义画成几何图像——左图「Poor generalization」只在红色训练样本附近堆积高似然、样本之间似然极低；右图「Good generalization」把高似然铺满整个圆环（annulus），正是「真实分布平均似然不该被训练样本拉开」的直观对照。

配套示意是单位圆附近的圆环上取均匀分布：左图模型把密度尖峰全放在红色训练点周围，经验似然很高却在整个目标支撑集上塌缩；右图模型沿圆环均匀赋高似然，才是我们想要的。讲师随即给出重要免责声明：这套形式化定义与「生成新颖真实样本」的非正式定义并不一一对应。课件引用 Theis、Bethge 与 van den Oord 的《A Note on the Evaluation of Generative Models》说明，2010 年代就有工作发现：模型可能在测试数据上对数似然很差却生成高质量样本，也可能给测试数据很高似然却生成劣质样本。后面谈「形式化泛化」时，心里要清楚它和「看起来像不像真的」是两件事。

![扩散模型形式化泛化的定义，对比真实分布与经验对数似然公式](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0005_00-06-50.jpg)

图注：该帧把上面两个公式并排写成判据「$\mathbb{E}_{z\sim\mathcal{K}}[\log p_\theta(z)]$ 相对 $\frac1n\sum_i\log p_\theta(x_i)$ 要大」，并用小字提示：真实分布期望原则上可用测试样本平均近似，但实际估计噪声很大。

## 三、扩散模型真的泛化吗：记忆、新颖性与版权 [04:33 - 06:49]

回到非正式定义，逐项验收。新颖性这边，讲师引的是 Somepalli 等人（2022）的著名结果：Stable Diffusion 生成的样本里，至少 $1.88\%$ 复制了训练数据中的内容。

![MIT课程幻灯片，引用Somepalli等人(2022)的研究指出Stable Diffusion至少1.88%的样本复制了训练数据内容](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0004_00-05-00.jpg)

图注：课件页直接给出这一定量结论「at least 1.88% of Stable Diffusion samples replicate content from its training data」，并把它放在「Do they generate novel samples?」的设问下，是本章判断记忆化程度的核心证据。

$1.88\%$ 听起来不大，但绝对量足以触发版权（Copyright）关切。讲师点名正在美国加州北区联邦地区法院审理的 Andersen 诉 Stability AI 案（课件附录里是 Sarah Andersen 等人诉 Stability AI、DeviantArt、Midjourney、Runway 的集体诉讼，案号 3:23-cv-00201-WHO），争议焦点正是：这类模型在训练中摄入受版权保护的图像后，是否事实上「存储了受保护表达的副本」。诉状里「store copies of protected expression」这一措辞，把「模型记忆了多少」从学术问题变成了法律问题。但讲师立刻给出硬币的另一面：换个角度看，约 $98\%$ 的 Stable Diffusion 样本仍是新颖的。因此更稳妥的说法不是「扩散模型不记忆」，而是「它们确实记忆了足以惹上官司的一小部分，但典型情况下确实在生成新内容」。

真实性这边，讲师把判断权交给听众：课件展示的是较新的开源模型 RealVis XL 的样本（来源标注 civitai 的 realvisxl-v50），他认为已接近与真实图像难以分辨。他也点出扩散模型一个常见「毛病」——生成的图有时「完美得过了头」；并提到 Google 近期的 nanobanana 模型在复现真实世界图像的瑕疵上做得很好，说明真实性是一个不断被逼近、却始终主观的移动靶。课件还引 Hunt（2022）据此提出过一个针对 AI 生成图像的非正式图灵测试（Turing Test）。综合两小节：按非正式定义，扩散模型「至少在能够生成新颖且逼近真实内容」这一点上成立。

## 四、形式化判据的测量困境与归一化流的反常 [06:49 - 09:55]

形式化泛化「原则上可测」：把 $\mathbb{E}_{z\sim\mathcal{K}}[\log p_\theta(z)]$ 用一组测试样本上的 $\log p_\theta(z)$ 取平均来近似即可。但讲师马上加了两条现实限制：一是实践中这类似然估计噪声很大；二是近年确有论文（课件点名《Maximum Likelihood Training of Score-Based Diffusion Models》，并附了 CIFAR-10 / ImageNet 32×32 上以 bits/dim 计的负对数似然与 FID 表格）报告扩散模型的测试对数似然，却都没有同时给出训练集上的经验对数似然，因而无法据以判断它是否满足上面的定义。也就是说，扩散模型的「形式化泛化」至今缺少直接证据。

对照之下，另一类生成模型——归一化流（Normalizing Flows，第 1 讲覆盖过）——被证明形式化地泛化得很好。课件用 Nalisnick 等人（2022）基于 Glow（Kingma & Dhariwal, 2018）的表格说明：绿色框里对似然取了符号翻转，因此数值越小越好；Glow 在测试集上的 bits/dim 与训练集非常接近（例如 CIFAR10-Train $3.386$、CIFAR10-Test $3.464$），泛化间隙（generalization gap）很小，故确实泛化。

但紧接着出现一个足以说明「形式化定义有多病态」的反常：这类模型会给完全分布外（Out-of-Distribution, OOD）的数据更高的似然。课件表格里，在 FashionMNIST（低分辨率黑白服饰图）上训练的 Glow，给从未见过的 MNIST 手写数字 $1.833$ bits/dim，反而优于给自家 FashionMNIST-Test 的 $2.958$；在 CIFAR-10 上训练的 Glow 给 SVHN-Test $2.389$，也优于 CIFAR10-Test $3.464$。

![Glow模型在FashionMNIST和CIFAR-10上的平均比特数对比表，以及概率质量与密度体积关系的公式](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0006_00-08-45.jpg)

图注：该帧同时给出两组 Glow 的 bits/dim 表格与公式「Probability mass ≈ Density × Volume」，用分布外数据似然更高这一反例，支撑本章对形式化判据的质疑。

讲师把这归功于同事的一篇近作（课件标注 Kamkari et al., 2024）：概率质量（probability mass）约等于密度（density）乘以该区域的体积（volume），即

$$\text{Probability mass} \approx \text{Density} \times \text{Volume}.$$

一个区域里密度高，并不代表模型把大的概率质量放在那里，因为该区域体积可能极小。高维图像里「似然高」与「质量大」可以脱钩，这正解释了为何 OOD 数据能拿到更好的对数似然。本节落点是双重的：一方面归一化流以小泛化间隙示范了形式化泛化确实可达，另一方面 OOD 悖论提醒我们，别把「对数似然」当成样本质量的等价物——这与第二章的免责声明首尾呼应。

## 五、为何泛化本不该发生：理想去噪器的闭式解只会复述训练数据 [09:55 - 12:16]

前两章确认「扩散模型（非正式地）泛化」，本章（should they）却要论证：按它自己的训练目标，这本不该发生。这是全讲最关键的转折。

扩散模型靠一个从训练数据学出的去噪器（Denoiser）来生成样本。第 1 讲已经给出：对任意有限训练集，使训练损失最小的「理想去噪器」是可以直接写出来的。把它记成一个映射 $\epsilon_\theta: \mathbb{R}^n\times\mathbb{R}_+\to\mathbb{R}^n$，训练损失为

$$L(\theta):=\mathbb{E}_{x_0,\sigma,\epsilon}\big\|\epsilon_\theta(x_0+\sigma\epsilon,\sigma)-\epsilon\big\|^2,$$

理想去噪器即其最小化器

$$\epsilon^*:=\underset{\epsilon_\theta}{\arg\min}\ \mathbb{E}_{x_0,\sigma,\epsilon}\big\|\epsilon_\theta(x_0+\sigma\epsilon,\sigma)-\epsilon\big\|^2.$$

其中 $x_\sigma=x_0+\sigma\epsilon$ 是加了高斯噪声的样本。当训练分布 $\mathcal{K}$ 是有限集合时，这个去噪问题有闭式解（closed-form solution）：

$$\epsilon^*(x_\sigma,\sigma)=\frac{\sum_{x_0\in\mathcal{K}}(x_\sigma-x_0)\exp\!\big(-\|x_\sigma-x_0\|^2/(2\sigma^2)\big)}{\sigma\sum_{x_0\in\mathcal{K}}\exp\!\big(-\|x_\sigma-x_0\|^2/(2\sigma^2)\big)}.$$

![理想去噪器在有限集合下的闭式解公式及其局限性说明](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0007_00-11-15.jpg)

图注：该帧抄出上面这条闭式解，并附带结论「using this denoiser in a diffusion model can only regurgitate training data」——把「最优」与「无用」并置，正是本章悖论的视觉锚点。

从公式可看出，它是以训练样本为中心、按高斯距离加权再做归一化的加权平均：$\sigma$ 越大权重越平，$\sigma$ 趋近于零时权重集中到最近的训练样本。讲师顺带提到，自己近期的一篇工作（课件标注 Scarvelis et al., 2023）发现这些求和有很好的结构、因此容易近似；训练集很大时直接算不现实，但近似并不难。既然它「最优」，为何实践中从没人用？答案很刺耳：把这个理想去噪器装进扩散模型，采样只能输出训练集里的样本——而一个只会打开训练集文件的生成模型毫无用处。课件的 MNIST 例子很能骗人：初看生成的手写数字质量很高，一旦去训练集里找最近邻，就会发现它只是把训练数据背了下来。于是小结一句：从训练目标出发，扩散模型「能泛化」恰恰是件不该发生的事。

## 六、与经典过拟合的分野：唯一解对无穷多解 [12:16 - 15:46]

听众很自然会问：过拟合（overfitting）与泛化是机器学习的老问题，这里有什么不同？讲师用一段对比把两者彻底分开。

经典监督学习的设定是：给定函数图像上的 $n$ 个训练样本（课件里是绿色正弦曲线上的 5 个黑点），要找回生成这些点的真实函数 $f$。做法是最小化经验损失，例如均方误差（Mean Squared Error, MSE）：

$$\min_{\hat f}\frac{1}{n}\sum_{i=1}^{n}L\big(f(x_i),\hat f(x_i)\big).$$

关键观察是：我们要找的真实函数 $f$ 本来就精确穿过训练点，因此它理应把训练损失压到最小；但训练目标本身完全没有告诉我们在训练点之外该怎样取值，问题是严重欠定（underdetermined）的——存在无穷多个都能拟合训练数据的解，而其中只有一条是真正的 $f$。

![关于过拟合的讨论，展示训练样本完美拟合的损失函数公式](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0008_00-13-07.jpg)

图注：该帧给出上面这条经验损失公式，并强调「寻找的函数应完美拟合训练样本、也要在别处与真实 $f$ 一致」，对应本章关于「欠定、解有无穷多」的论证。

虚线红曲线那样同样过拟合训练点、却不是目标函数的解，就是这个欠定性的图像。正因如此，在经典设定里「过拟合训练数据」与「学到真实函数」并不内在矛盾，深度学习里的双下降（Double Descent）与 grokking 等理论，恰恰想说明模型可以一边把训练数据拟合到极致、一边仍然泛化。

扩散模型这边完全相反：有限训练集上去噪问题有唯一闭式解（第五章那条公式），不是欠定问题，而那唯一一个解恰好是记忆训练数据、因而无用的解。于是在训练扩散模型时，你不可能既把训练损失降到最小、又不记忆训练集。课件把这句话写成结论：**Generalization in diffusion models only happens if you fail to solve the training problem**（扩散模型中的泛化，只发生在你没能解出训练问题的时候）。

![有限集合下的闭式解公式及扩散模型训练问题的无解性对比](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0009_00-15-00.jpg)

图注：该帧重列同一条闭式解，并配「训练问题只有一个解、且对我们无用」的断言与 MNIST 生成样本／最近邻逐位相同的对照，把「唯一解即记忆解」坐实。

适用条件也要说清：这个「唯一解」的结论只对有限训练集成立（课件特意标注 "...for finite training sets"）。正是这一点让扩散模型的泛化成为一个与经典设定截然不同的问题——在这里，双下降与 grokking 都不再是充分解释，因为问题不在于「从很多解里挑中对的那个」，而在于「根本不该把训练问题解到底」。

## 七、泛化从何而来：三类成因的总览 [15:46 - 17:14]

既然「能泛化」等于「没把训练问题解到底」，那么泛化必然来自我们实际上是怎么训练的。讲师把它归成一句话：现实中我们并不会对任意训练集去学最优模型。课件用三个红点示意「最优模型的分数函数（Score Function，第 2 讲引入，由去噪器定义）」长什么样：它在训练样本的沃罗诺伊（Voronoi）边界附近方向陡变；而我们实际用神经网络、基于梯度的方法、在高度结构化的数据上训练，并且远未收敛就提前停止（early stopping），得到的分数函数更像右图那样平滑、指向数据所在的整条曲线。

由此，泛化应涌现于三者的交互：① 用来参数化去噪器的神经架构自带的归纳偏置（Inductive Bias）；② 训练过程，尤其是梯度下降（Gradient Descent）与早停；③ 所训练数据的几何（geometry of the data）。课件用一页「Causes of generalization」把近两年文献按两条线索排开：

- 归纳偏置：平滑性（Smoothness，Scarvelis et al., 2025）、等变性＋局部性（Equivariance + Locality，Kamb & Ganguli, 2025）、几何自适应谐波基（Geometry-Adaptive Harmonic Bases，Kadkhodaie et al., 2024）、稳定性（Stability，Farghly et al., 2025a）；
- 数据几何：局部性（Lukoianov et al., 2025）、流形结构（Manifold structure，Farghly et al., 2025b）。

后面四章（八至十一）就是沿着这份清单做的「旋风式巡览」：先讲架构偏置里的谐波表示与平滑性，再讲卷积的局部性／等变性以及「它其实来自数据」的反驳，最后落到训练过程一侧的稳定性与 SGD。讲师反复强调这是「近两年才真正起飞」的方向，结论多为经验与理论并存，而非定论——这也决定了转述时应保留每项结果的适用条件。

## 八、归纳偏置之一：几何自适应谐波表示与稀疏性 [17:14 - 21:33]

第一条线索来自 Kadkhodaie 等人（ICLR 2024，讲师称 Zara 的工作，课程主页也把它列为推荐阅读《Generalization in diffusion models arises from geometry-adaptive harmonic representations》）。分析从一条很干净的结构性观察出发：若去噪器用带 ReLU（Rectified Linear Unit）激活的神经网络参数化——实践中极常见——那么它是分段线性（piecewise-linear）函数；在任意单个输入点，只要看它的雅可比矩阵（Jacobian，即多维导数）就能掌握这个函数的全部局部信息。于是可把去噪器的作用写成雅可比特征分解（eigendecomposition）的形式：

$$f(y)=\nabla f(y)\,y=\sum_k \lambda_k(y)\,\langle y, e_k(y)\rangle\, e_k(y).\tag{6}$$

![ReLU激活下去噪器分段线性特性及Jacobian特征分解公式(6)](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0010_00-18-07.jpg)

图注：该帧即课件公式 (6)，把带噪输入 $y$ 写成特征向量 $e_k(y)$ 的线性组合、系数为 $\lambda_k(y)$，对应本章「去噪器＝少数基向量线性组合」的推导起点。

单看这条并不稀奇——任何向量都是某组基的线性组合。真正有价值的是训练目标对这组系数说了什么。课件把均方误差重写为

$$\mathrm{MSE}(f)=\mathbb{E}_y\Big[\|f(y)-y\|^2+2\sigma^2\sum_{k=1}^{n}\lambda_k(y)\Big],$$

即：既要忠实重建带噪输入（第一项），又要让 $\sum_k\lambda_k(y)$ 尽量小（第二项），因此系数 $\lambda_k$ 大多被压到零——训练目标鼓励稀疏（sparse）的线性组合。这与 1990—2000 年代稀疏字典学习（sparse dictionary learning）的经典文献味道一致：一个好的去噪器应当只用少数几个基向量就能重建带噪图像。

但稀疏本身不足以排除记忆化。因为基向量 $e_k(y)$ 与系数 $\lambda_k(y)$ 都依赖带噪输入 $y$，完全可以构造一个「又稀疏又记忆」的解：令第一个特征向量就是离 $y$ 最近的训练样本，给它任意系数 $\lambda_1$，其余 $\lambda_2=\cdots=\lambda_n=0$，这个模型对任何带噪输入都只会输出最近邻训练样本。

![论证稀疏表示不足以排除记忆化现象，基向量依赖于噪声输入](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0011_00-20-00.jpg)

图注：该帧写出「$e_1(y)$ = Nearest training sample to $y$、$\lambda_2=\cdots=\lambda_n=0$」并标注「Sparse memorizing solutions are possible」，说明稀疏性这一条件单独并不足以保证泛化。

真正有意思的是实验结论：实践中好去噪器学到的特征向量并非最近邻样本，而是会自适应输入图像的几何特征，形状像与数据几何对齐的类拉普拉斯（Laplacian-like）谐波基；课件给出一张人脸图上一长串 $\lambda_{77}=0.896$、$\lambda_5=1.244$ 等系数与对应基向量的可视化。于是完整故事是：神经去噪器把带噪图像重建为少数基向量的线性组合，而这些几何自适应谐波表示（GAHB）捕捉到了数据的相关几何结构，却没有直接背下任何训练样本。这是「架构偏置足以带来泛化」的一个具体机制，其前提（ReLU、分段线性、Jacobian 分解）也限定了它的适用范围。

## 九、归纳偏置之二：平滑性、重心与流形假设 [21:33 - 25:17]

第二条线索换个视角：直接把「最优分数函数」与「神经近似」的向量场并排比较。左边三个红训练样本的最优（记忆型）去噪器，在训练样本的沃罗诺伊边界附近方向急剧翻转；采样时噪声沿着这个向量场流动，末段会直接被吸向最近的训练样本，于是输出记忆点。右边的神经近似（泛化型）则处处平滑（smooth），没有这些陡变，向量场整体指向那条蓝色曲线——也就是我们最终想采样的数据集。

![记忆型去噪器与泛化型神经近似的平滑性对比示意图](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0012_00-22-30.jpg)

图注：该帧把「记忆型去噪器在 Voronoi 边界处方向陡变」与「泛化型神经近似处处平滑」两个向量场并列，是本章平滑性假说的直接图像证据。

由此得到自然假说：神经扩散模型之所以泛化，是因为它们学到的是最优去噪器的平滑近似。这与神经网络的已知性质吻合——课件引 Rahaman 等人（2019）的谱偏置（spectral bias）：网络天生倾向于把目标函数学得「过于平滑」。讲师自己近期的论文（Scarvelis et al., 2025）进一步把结论定量化：可以刻画「被平滑后的最优扩散模型」的样本落在哪里——它们落在邻近训练样本的重心（barycenters）上。在三点 toy 数据集里，这些重心就是连接相邻训练点的线段。

![归纳偏置之平滑性：展示平滑扩散模型样本位于邻近训练样本质心上的示意图](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0013_00-23-45.jpg)

图注：该帧给出「Samples from a smoothed optimal diffusion model lie on barycenters of nearby training samples（Scarvelis et al., 2025）」，把平滑化与「样本落在训练点之间的插值」这一可检验预言对应起来。

这为什么要紧？因为真实世界数据常满足流形假设（Manifold Hypothesis）：高维空间里的数据其实集中在低维「曲面」上，上面的 toy 例子里就是一条一维曲线。直觉上，只要训练数据对流形采样得足够密，在相邻训练样本之间插值得到的点就仍落在流形上，因而属于我们想采样的分布，而不是训练样本本身——「泛化」在这里被还原成「在数据几何允许的地方做插值」。讲师提到牛津的 Farghly 等人（2025）用理论细致刻画了若干因素：平滑核（smoothing kernel）的选择、流形的曲率（曲率越大、所需训练样本越多）、以及数据维度。适用条件也随之清楚：这一机制依赖「训练数据足够密」，密度不够时平滑化并不能保证样本贴近流形。

## 十、归纳偏置之三：卷积的局部性与等变性，以及「局部性来自数据」的反驳 [25:17 - 30:42]

第三条线索针对实践中最常用的卷积架构。Kamb & Ganguli（2025）的《An analytic theory of creativity in convolutional diffusion models》（课程主页推荐阅读）指出，卷积网络（ConvNet）有两个显著归纳偏置：局部性（Locality）——某像素的输出只通过相邻输入像素的一个小感受野（receptive field）依赖输入；等变性（Equivariance）——平移输入图像，输出也随之等量平移。

![卷积网络两大归纳偏置：局部性（Locality）与等变性（Equivariance）的定义及示意图](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0014_00-26-15.jpg)

图注：该帧给出 Locality 与 Equivariance 的定义，并配中心像素的敏感性／注意力图与平移青蛙的等变性示意，对应本章「两条架构偏置」的立论。

课件里那张敏感性图很直观：把中心黑像素的输出对全图各像素的敏感度取范数画出来，会看到响应高度集中在中心附近——这是卷积网确实学到局部滤波器的实证。更有意思的是，在「局部性＋等变性」两条约束下，去噪问题可以被精确求出闭式解，得到一个完全不需训练的解析扩散模型；论文在 MNIST、CIFAR-10、FashionMNIST 上把它与真实卷积扩散模型（U-Net / ResNet）的输出逐例对比，发现即便生成结果很有「创造性」、离训练数据很远，解析理论也能准确预测。课件把这种「把训练集局部图块混合拼贴、放在生成图任意位置」的机制称为 patch mosaic 式的创造力。

转折出现在下半节。由本课程共同讲师主导的一项新工作（课件标注 Lukoianov et al., 2025《Locality in Image Diffusion Models Emerges from Data Statistics》，作者含 Chenyang Yuan、Justin Solomon、Vincent Sitzmann）对上述叙事投了反对票：

![转折页：引用论文指出扩散模型中的局部性源于数据统计而非卷积网络的归纳偏置](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0015_00-28-07.jpg)

图注：转折页引原论文摘要「locality ... emerges as a statistical property of the image dataset and is not due to the inductive bias of convolutional neural networks」，明确把局部性的来源从「架构」改判为「数据统计」。

他们给出两条证据。第一，非卷积架构也表现出同样的局部性：课件图里下排是基于 U-Net 的扩散模型的感受野，上排是完全不同的扩散 Transformer（Diffusion Transformer）的感受野，用同一份数据训练后二者都高度局部、且彼此相似——若局部性纯由卷积架构决定，这不该发生。第二，可以反过来「操纵」数据：在 CIFAR 图像上叠加巨大的白色「W」，再训练去噪器并计算敏感性场，得到的去噪器除对目标像素的局部邻域敏感外，还对构成「W」的远处像素敏感。

![通过操纵训练数据强制卷积网络产生非局部敏感性场的实验示意图](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0016_00-29-32.jpg)

图注：该帧展示叠加「W」后的敏感性热力图与「Denoiser is sensitive to distant pixels that are part of the superimposed W」，说明仅靠改训练数据就能迫使卷积网产生非局部敏感性场。

两个实验合起来指向：神经去噪器的局部性偏置主要来自训练数据的结构，而非（或至少不专属于）架构。这正是第七章「数据几何」一侧的有力一票——泛化未必是网络先验单独赠予的礼物，数据本身长什么样可能同等甚至更重要。

## 十一、训练过程一侧：稳定性、SGD 与记忆阈值 [30:42 - 34:53]

最后一类成因落在训练过程。有一条老文献把稳定性（Stability）与泛化连起来：Bousquet 与 Elisseeff（2002）的《Stability and Generalization》证明，若一个统计模型对训练集的扰动不太敏感，它就必然泛化。直觉很好懂：一个「根本不在乎训练数据」的模型，自然没法去死记训练数据。讲师强调这是对所有机器学习成立、并非扩散模型专属的结论。

扩散模型这边有引人注目的实证。Kadkhodaie 等人（2024）的实验（第七章提到的同一篇）是：取一个 U-Net 去噪架构，把一份人脸数据集切成两个完全不重叠的子集 $S_1$、$S_2$，其余条件全部固定，分别训练两个模型；当子集足够大时，两个「没见过任何共同数据」的模型竟能输出几乎一模一样的样本。

![扩散模型稳定性实验图，展示不同N值下两个不相交数据集训练模型的生成结果对比](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0017_00-32-29.jpg)

图注：该帧按 $N=1,10,100,1000,10000,100000$ 排列 $S_1$／$S_2$ 的最近邻与各自生成样本，并在大 $N$ 处标出二者几乎一致，对应「在不相交数据集上训练的扩散模型可输出近乎相同的样本」。

讲师点明这有多反常：若我们学到的是第五章那个最优去噪器，它只会记忆各自的训练集，两个不相交子集绝不可能生成相同结果。这个实验因此说明扩散模型在实践中「非常稳定」。但稳定性是有条件的：Favero 等人（2025）补上一刀——现象只在训练早期成立，训练足够久、超过某个记忆阈值步数后，两个模型就会分化，各自开始记忆自己的训练数据。

![训练早期阶段对比图，展示超过记忆阈值步数后两个数据集训练的模型输出开始分化](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0018_00-33-07.jpg)

图注：该帧并排给出 $\tau=256<\tau_{\text{mem}}$ 与 $\tau=131{,}072>\tau_{\text{mem}}$ 的对比，超过阈值后由 $D_1$、$D_2$ 训出的样本明显分化并贴近各自训练集，坐实「稳定性随训练时长消失」。

这与随机梯度下降（Stochastic Gradient Descent, SGD）的稳定性结果一致：Hardt、Recht 与 Singer 的《Train faster, generalize better》大致说明，用 SGD 只训练不太多的 epoch 时，所得模型是稳定的、不会过分依赖训练集；再接上「稳定性 ⇒ 泛化」的老结论，就有泛化。于是本章给出一个相当朴素的解释：扩散模型之所以泛化，可能仅仅因为「用梯度下降、而且没训太久」。Farghly 等人（2025，《Implicit Regularisation in Diffusion Models: An Algorithm-Dependent Generalisation Analysis》）则从理论侧分析了去噪目标、SGD 与离散时间采样（discrete-time sampling）对稳定性的影响，把早停、训练时长与隐式正则化（implicit regularisation）纳入同一框架。适用条件于是很明确：早停与「训练步数低于记忆阈值」是这套解释成立的前提，一旦越过阈值，记忆便回归。

## 十二、从业者为何该关心：预测、模拟与全课收束 [34:53 - 37:29]

课程名为「实用导论」，收尾因此回到「这跟做模型的人有什么关系」。讲师说，若真弄懂了扩散模型为何泛化，至少能做两件事。

![从业者关注泛化的原因示意图：从理解到预测再到新模态](/coursenotes/mit-6s183-diffusion-iap-2026/l06-generalization-in-diffusion/kf_0019_00-34-59.jpg)

图注：该帧以「Why should practitioners care? — Understanding / Predicting generalization / New data modalities」三层递进，概括本章从机制理解到工程价值的落点。

第一是「预测泛化」：在投入一次昂贵训练之前，就能预判某个架构在某个数据集上会不会泛化。这对开发新数据模态（new data modalities）的生成模型尤其有用——那里往往要用新架构、训练数据又稀缺，属于「无人区」；若能提前知道泛化何时会发生，既能指导模型开发，也能给出「到底该采多少数据才值得开跑」的依据。第二是「模拟泛化」：第九章讲过，把最优扩散模型的分数函数在事后平滑一下，只要训练数据足够多，就能得到一个会泛化的模型。这提示一条两步配方——先逼近最优分数，再以模仿神经网络的方式对它做「事后破坏／平滑」，可能通向更高效、也更可解释的模型。当然讲师也把条件说在前面：given enough training data，数据不够时平滑并不能凭空造出流形上的样本。

全课到此收束。讲师与全体共同讲师（课件列出 Chenyang Yuan、Cole Becker、Artem Lukoianov、Daniel Pfrommer、Christopher Scarvelis）致谢，并交代最后的行政事项：Problem Set #2 当晚 11:59 PM（美东）截止，Mini-project 于 1 月 23 日（周五）11:59 PM 截止，屏幕留一个第 6 讲考勤问卷（attendance survey）二维码供填写。把这最后一讲放进整门课看，它的角色不是再教一个采样器，而是给前五讲补上一块「为什么这套东西居然管用」的地基：从 DDPM/DDIM、概率流 ODE 到条件引导、蒸馏与机器人应用，工具已经齐备；而泛化这一讲提醒我们，工具之所以有效，靠的恰恰是「没把训练目标解到最优」——架构偏置、早停的梯度下降、以及数据几何三者共同留下的那点「不完美」。

## 要点回顾

- **两层定义**：非正式＝生成新颖且真实的样本（真实性主观，FID 等指标不完美）；形式化＝$\mathbb{E}_{z\sim\mathcal{K}}[\log p_\theta(z)]$ 相对经验对数似然 $\frac1n\sum_i\log p_\theta(x_i)$ 足够大，二者并不一一对应。
- **事实**：Somepalli et al.（2022）测得 Stable Diffusion 至少 $1.88\%$ 样本复制训练内容、触发 Andersen 诉 Stability AI 等版权诉讼；但约 $98\%$ 样本仍新颖，故典型情况下确在生成新内容。
- **形式化判据的困境**：似然估计噪声大、论文缺经验似然对照；归一化流（Glow）泛化间隙小却被曝 OOD 数据似然更高，可用「Probability mass ≈ Density × Volume」解释。
- **核心悖论**：有限训练集上理想去噪器有唯一闭式解，用它生成只能复述训练数据；故「泛化＝没把训练问题解到底」，与经典过拟合的「欠定、无穷多解」本质不同，双下降与 grokking 不足以解释。
- **三类成因**：架构归纳偏置（GAHB 稀疏谐波表示、平滑性、卷积局部性／等变性）、训练过程（SGD 与早停带来的稳定性）、数据几何（局部性其实源于数据统计、流形结构）。
- **关键机制**：ReLU 去噪器分段线性，$f(y)=\nabla f(y)y=\sum_k\lambda_k(y)\langle y,e_k(y)\rangle e_k(y)$；MSE 重写显示训练目标压小 $\sum_k\lambda_k$ 以鼓励稀疏，但稀疏不排除记忆，实践中基向量自适应数据几何。
- **平滑性**：记忆型分数函数在 Voronoi 边界陡变、神经近似处处平滑（谱偏置）；平滑最优模型的样本落在邻近训练样本的重心，密集采样下贴近数据流形。
- **局部性之争**：Kamb & Ganguli（2025）在局部性＋等变性下求闭式解并可预测卷积模型输出；Lukoianov et al.（2025）用扩散 Transformer 与叠加「W」的实验证明局部性来自数据统计而非架构。
- **稳定性**：Bousquet & Elisseeff（2002）「稳定 ⇒ 泛化」；不相交子集训练可输出近乎相同样本（Kadkhodaie et al., 2024），但超过记忆阈值步数后分化并记忆（Favero et al., 2025），与 SGD 少 epoch 稳定的结论一致。
- **实践价值**：预测某架构／数据集能否泛化以省下昂贵训练、指导新模态的数据采集；以及「逼近最优分数＋事后平滑」的两步模拟泛化配方（前提是数据足够多）。

## 视频来源

https://www.youtube.com/watch?v=50Ksf6NQE5c
