---
title: "第 4 章 · 网格光顺与去噪"
chapter: 4
---

# 第 4 章 · 网格光顺与去噪

<div class="src-note">
本页为《Polygon Mesh Processing》<b>4. Smoothing</b>（p.61–74）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

本章在第 3 章离散微分算子（顶点法向、平均曲率向量、余切 Laplace-Beltrami 算子）的基础上，把"网格光顺"提升到一个抽象层次：在三角网格上设计并计算光滑函数 $\mathbf{f}\colon \mathcal{S} \to \mathbb{R}^d$。这个抽象至关重要——$\mathbf{f}$ 既可以是顶点坐标（去噪、光顺），也可以是纹理坐标（参数化）或顶点位移（变形），因此本章的拉普拉斯系统直接支撑第 5 章参数化、第 6 章各向同性重网格化、第 8 章补洞与第 9 章网格变形。章内讨论两类问题：**去噪**（denoising，去掉高频噪声、保留低频形状，对应流形谐波与扩散流）与**光顺**（fairing，最小化公平性能量得到"尽可能光滑"的曲面，对应 Euler-Lagrange 方程与高阶拉普拉斯系统 $\mathbf{L}^k\mathbf{x}=\mathbf{0}$），并在最后揭示两者的等价性：公平曲面正是相应扩散流的稳态。

## 本章要点

- 光顺的对象是网格上的任意函数 $\mathbf{f}\colon\mathcal{S}\to\mathbb{R}^d$，不限于顶点坐标；同一套拉普拉斯框架可复用于参数化、重网格化、补洞与变形。
- 傅里叶分析推广到流形的关键桥梁是一个观察：正弦/余弦（复指数）函数是拉普拉斯算子的特征函数，因此取 Laplace-Beltrami 矩阵 $\mathbf{L}$ 的特征向量作为广义基函数（流形谐波）。
- 流形谐波支持理想低通（精确截止频率）与任意传递函数的卷积滤波，但对大型稀疏矩阵做特征分解代价过高，多数应用不实用。
- 扩散流 $\partial \mathbf{f}/\partial t = \lambda \Delta \mathbf{f}$ 是更实用的低通：显式 Euler 简单但要求小时间步；隐式 Euler 需解稀疏线性系统但无条件稳定。
- 对顶点坐标做拉普拉斯平滑即平均曲率流（$\Delta \mathbf{x} = -2H\mathbf{n}$，仅对余切拉普拉斯成立）；均匀拉普拉斯还会做切向松弛、正则化三角化——在第 6 章重网格化中是优点，在保形状场景中是缺点。
- 光顺把非线性公平性能量（膜、薄板、最小变化）线性化为二次型，经 Euler-Lagrange 方程将极小化问题转化为线性系统 $\mathbf{L}^k\mathbf{x}=\mathbf{0}$；$k$ 阶方程决定边界处最高 $C^{k-1}$ 光滑度。
- 公平曲面是 $k$ 阶拉普拉斯流的稳态：一步显式积分等价于一次阻尼 Jacobi 迭代，一步 $h=\infty$ 的隐式积分直接给出光顺系统——去噪与光顺由此统一。
- 离散化选择影响显著：均匀拉普拉斯在顶点密度不均的区域产生伪影，余切离散给出预期结果。

## 核心内容与图文精讲

### 问题设定：扫描噪声与低通滤波的直觉

去噪的典型场景是物理扫描：激光扫描得到的顶点位置被高频测量噪声污染，而整体形状（低频）是有意义的信号。去噪因此等价于对曲面几何做低通滤波——但这要求把"频率"和"低通滤波器"的概念推广到离散三角网格上的函数。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/89db8144ebe5c5058741849b991d70431048c680ff47c9d050289b843d7ad2d8.jpg" alt="图 4.1 — 左侧为雕像头部的激光扫描，眼周区域被典型测量噪声污染；右上为原始网格特写及其平均曲率彩色图，右下为去噪结果。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.1 — 左侧为雕像头部的激光扫描，眼周区域被典型测量噪声污染；右上为原始网格特写及其平均曲率彩色图，右下为去噪结果。

💡 **图解重点**：原始平均曲率色图（右上）以绿黄色为底、密布红橙色高频噪点，连眼睑轮廓都被噪声斑点覆盖；去噪后的色图（右下）噪点几乎完全消失，只剩平滑的蓝绿色眼睑曲线，几何特写中的高光也从斑驳碎点变成连续光带。这说明噪声在曲率域表现为高频振荡，低通滤波能干净地将其剥离而不抹掉眼睑这样的中低频特征。

</div>


### 一维傅里叶变换：频域是拉普拉斯算子的特征基

经典傅里叶变换把空间域函数 $f(x)$ 映射到频域 $F(\omega)$：

$$
F(\omega) = \int_{-\infty}^{\infty} f(x)\, \mathrm{e}^{-2\pi \mathrm{i}\omega x}\, \mathrm{d}x, \qquad
f(x) = \int_{-\infty}^{\infty} F(\omega)\, \mathrm{e}^{2\pi \mathrm{i}\omega x}\, \mathrm{d}\omega .
$$

其几何直觉是：可积复值函数构成 equipped 内积 $\langle f, g\rangle = \int f(x)\overline{g(x)}\,\mathrm{d}x$ 的向量空间，复指数 $e_\omega(x) := \mathrm{e}^{2\pi\mathrm{i}\omega x}$ 是该空间的一组频率正交基，傅里叶变换不过是把"向量" $f$ 向基向量 $e_\omega$ 做正交投影（换基）：$f(x) = \sum_\omega \langle f, e_\omega\rangle e_\omega$，系数 $\langle f, e_\omega\rangle$ 即 $F(\omega)$。于是理想低通滤波器就是截断阈值以上的频率：

$$
\tilde{f}(x) = \int_{-\omega_{\max}}^{\omega_{\max}} \langle f, e_\omega\rangle\, e_\omega\, \mathrm{d}\omega .
$$

### 流形谐波：把特征基搬到网格上

式 (4.1) 无法直接搬到流形上，缺失的环节由一个观察补上：正弦/余弦函数是拉普拉斯算子的特征函数，

$$
\Delta\big(\mathrm{e}^{2\pi\mathrm{i}\omega x}\big) = -\,(2\pi\omega)^2\, \mathrm{e}^{2\pi\mathrm{i}\omega x}.
$$

既然傅里叶基是拉普拉斯特征函数，自然的推广就是取 2-流形上 Laplace-Beltrami 算子的特征函数作为广义基。这也与已知情形一致：2D 正方形上它对应离散余弦变换（JPEG 所用），球面上对应球谐函数，因此称为**流形谐波**（manifold harmonics）[Vallet and Lévy 08]。

离散化时把 $f$ 替换为 $n$ 个顶点采样值 $(f(v_1),\dots,f(v_n))^T$，$\Delta$ 替换为拉普拉斯矩阵 $\mathbf{L}$，其第 $i$ 行存放离散权重：

$$
\Delta f(v_i) = \sum_{v_j \in \mathcal{N}_1(v_i)} w_{ij}\, \big(f(v_j) - f(v_i)\big),
$$

其中权重不按顶点价数或 Voronoi 面积归一化，而是取成使 $\mathbf{L}$ 对称的形式：均匀拉普拉斯 $w_{ij}=1$，余切离散 $w_{ij} = \cot\alpha_{i,j} + \cot\beta_{i,j}$。$\mathbf{L}$ 对称半正定，特征向量 $\mathbf{e}_1,\dots,\mathbf{e}_n$ 构成 $\mathbb{R}^n$ 的正交基：特征向量是网格的"自然振动"（第 $k$ 个分量为该波在顶点 $v_k$ 的振幅），特征值 $\lambda_i$ 是"自然频率" [Taubin 95, Taubin 00]。任意信号可精确展开 $\mathbf{f} = \sum_{i=1}^n \langle \mathbf{e}_i, \mathbf{f}\rangle \mathbf{e}_i$，低通滤波即只保留前 $m < n$ 个低频基：

$$
\tilde{\mathbf{f}} = \sum_{i=1}^{m} \langle \mathbf{e}_i, \mathbf{f}\rangle\, \mathbf{e}_i .
$$

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/e03fe6c7214608f4dcb0f2b74b5ef4f9c33b2293c680499b95ab27880603a707.jpg" alt="图 4.2 — 五个流形谐波基函数元素，颜色值表示驻波在网格几何上的振幅（色彩条从 -1 蓝到 +1 橙黄）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.2 — 五个流形谐波基函数元素，颜色值表示驻波在网格几何上的振幅（色彩条从 -1 蓝到 +1 橙黄）。

💡 **图解重点**：五个龙模型用同一色彩条（-1 蓝 → 0 浅色 → +1 橙黄）着色不同基函数：最左侧基函数只有大块的蓝/黄平滑区域，对应最低频的"整体振动"；越往右节点图案越细密复杂，对应更高频率。这直观建立了"特征值小 = 低频 = 大尺度形状"的谱直觉。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/4568dbe9778efe0d741ed482253ecdb827716534869ba025f90f3fec53b516d6.jpg" alt="图 4.3 — 使用递增数量的流形谐波基函数得到的重建结果（$m = 40, 200, 500, 1000$）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.3 — 使用递增数量的流形谐波基函数得到的重建结果（$m = 40, 200, 500, 1000$）。

💡 **图解重点**：$m=40$ 时模型只剩大尺度体块（翅膀化成光滑帆面），$m=200$ 浮现头部与翅膀轮廓，$m=500$ 恢复鳞片等中频细节，$m=1000$ 已接近完整几何。该序列说明谱截断 $m$ 就是"形状复杂度旋钮"，去噪本质是选一个只保留低频的 $m$。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/8a08bedf9f9190fcd02e841abdf328b835bbacbfefed88ba886d08d42323f2de.jpg" alt="图 4.4 — 计算流形谐波基与变换后，可用用户定义的传递函数做一般卷积滤波：低通（左）、高通（中）、增强（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.4 — 计算流形谐波基与变换后，可用用户定义的传递函数做一般卷积滤波：低通（左）、高通（中）、增强（右）。

💡 **图解重点**：三个结果模型下方各配一张传递函数曲线 $F(\omega)$：低通曲线从 1 单调降到 0，得到光滑模型；高通曲线从 0 升到 1，得到只含细节、大尺度体块被剥离的模型；增强曲线先升后降（带通式），得到细节被放大的模型。这说明谱方法一旦算好基，滤波设计就退化为对 $F(\omega)$ 的自由 shaping，灵活性远超硬截断。

</div>


流形谐波是傅里叶变换在任意几何/拓扑 2-流形上的自然推广，支持精确截止与灵活卷积，**缺点是对可能极大的稀疏矩阵 $\mathbf{L}$ 做特征分解数值上非常困难**，多数应用负担不起。更便宜的替代是扩散流：用高斯核衰减高频代替硬截断；由于高斯的傅里叶逆变换仍是高斯，无需傅里叶变换即可直接在空间域（网格上）计算 [Taubin 95]。

### 扩散流：显式与隐式时间积分

扩散流是平滑过程的数学模型（热扩散、布朗运动），由扩散方程（热方程）描述：

$$
\frac{\partial f(\mathbf{x}, t)}{\partial t} = \lambda\, \Delta f(\mathbf{x}, t).
$$

把 $\Delta$ 换成流形 Laplace-Beltrami、$f$ 换成顶点采样值，得到逐顶点演化方程 $\frac{\partial}{\partial t} f(v_i, t) = \lambda \Delta f(v_i, t)$，矩阵形式 $\partial \mathbf{f}(t)/\partial t = \lambda \mathbf{L}\mathbf{f}(t)$。时间轴按步长 $h$ 离散后：

- **显式 Euler**：用当前时刻的拉普拉斯，$\mathbf{f}(t+h) = \mathbf{f}(t) + h\lambda \mathbf{L}\mathbf{f}(t)$。只需稀疏矩阵-向量乘，但必须选足够小的 $h$ 才数值稳健。
- **隐式 Euler**：在下一时刻求值拉普拉斯，$(\mathbf{Id} - h\lambda \mathbf{L})\,\mathbf{f}(t+h) = \mathbf{f}(t)$。每步要解一个 $n\times n$ 稀疏线性系统，复杂得多，但保证无条件稳定 [Desbrun et al. 99]。

对顶点坐标 $(\mathbf{x}_1,\dots,\mathbf{x}_n)^T$ 应用更新规则即得**拉普拉斯平滑** $\mathbf{x}_i \gets \mathbf{x}_i + h\lambda \Delta \mathbf{x}_i$。由于 $\Delta \mathbf{x} = -2H\mathbf{n}$（式 3.7），顶点沿法向按平均曲率 $H$ 移动，故又称**平均曲率流** [Desbrun et al. 99]。注意"沿法向移动"只对余切拉普拉斯近似成立；均匀拉普拉斯不考虑网格几何，是对真 Laplace-Beltrami 相当不精确的离散。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/3693b310e40ef4f65945c909af43f9e116da02266f9332f1dc9b5ad70421d1b4.jpg" alt="图 4.5（左子图）— 含噪兔子网格的平均曲率彩色图，作为曲率流平滑的输入。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.5（左子图）— 含噪兔子网格的平均曲率彩色图，作为曲率流平滑的输入。

💡 **图解重点**：输入兔子全身布满蓝绿相间的斑驳噪点，耳朵边缘、脚底等区域呈橙红色高曲率条带——噪声在曲率域表现为大量高频正负交替的斑点，这正是扩散流要衰减的成分。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/87b4baa54b0b975533350d359ce7033e0ab15376962c53b8e596cffdc2d569a1.jpg" alt="图 4.5（中子图）— 均匀/平均曲率流平滑十次迭代后的结果。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.5（中子图）— 均匀/平均曲率流平滑十次迭代后的结果。

💡 **图解重点**：十次迭代后斑驳噪点明显减弱、整体趋于蓝色（低曲率），但身体上仍残留斑块状起伏，说明少量迭代只去除了最高频成分，中频噪声尚存——迭代次数（或等效时间步总量）是去噪强度的旋钮。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/2becfadb2d2ba4a714d8f2db90d1ef4216804ae48a20ec2b88035a3fa9ed6e73.jpg" alt="图 4.5 — 兔子网格的曲率流平滑：左为输入，中为十次迭代，右为一百次迭代；颜色编码为平均曲率。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.5 — 兔子网格的曲率流平滑：左为输入，中为十次迭代，右为一百次迭代；颜色编码为平均曲率。

💡 **图解重点**：一百次迭代后曲面几乎完全光滑，色图呈均匀深蓝，仅耳尖、脚底等几何特征处保留绿黄色曲率带。对比三张子图可见扩散流"先杀高频、后磨中频"的谱衰减次序，同时大尺度形状（耳、腿、身体）始终保留。

</div>


高阶拉普拉斯流 $\partial \mathbf{f}/\partial t = \lambda \Delta^k \mathbf{f}$ 可递归计算 $\Delta^k f = \Delta(\Delta^{k-1} f)$：模板（stencil）更大、计算更贵，但低通特性更好 [Desbrun et al. 99]。实践中**双拉普拉斯（$k=2$）是效率与质量的折中**：局部平滑时双拉普拉斯在平滑区与固定区之间给出 $C^1$ 光滑过渡，而普通拉普拉斯平滑只有 $C^0$ 边界光滑。

### 均匀拉普拉斯 vs 余切拉普拉斯：几何感知的代价与收益

均匀拉普拉斯把每个顶点移向其一环邻居的重心，因此同时平滑几何并做**切向松弛**，使三角化趋于规则；余切拉普拉斯考虑网格几何，在平滑的同时保持三角形形状。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/692346c996d99c13577670998a3e8a2ab2029430e37ca924813fd6181440d046.jpg" alt="图 4.6 — 对左侧物体做十次迭代平滑：均匀拉普拉斯（中）同时正则化了三角化，余切拉普拉斯（右）保持三角形形状。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.6 — 对左侧物体做十次迭代平滑：均匀拉普拉斯（中）同时正则化了三角化，余切拉普拉斯（右）保持三角形形状。

💡 **图解重点**：三个头部模型叠加黑色线框。左侧原始网格三角化疏密不均、形状各异；中间均匀拉普拉斯结果线框明显变得均匀规则（切向松弛的体现）；右侧余切结果线框仍保持原始的疏密与三角形形状。结论：若下游需要规则网格（如第 6 章各向同性重网格化），均匀拉普拉斯的"副作用"正是所需；若需保形状，则必须用余切离散。

</div>


### 曲面光顺：公平性泛函与 Euler-Lagrange 方程

扩散流的目标是"去噪"，而光顺（fairing）的目标是计算**尽可能光滑**的形状——遵循"最简形状"原则：曲面无任何不必要的细节或振荡 [Moreton and Séquin 92, Welch and Witkin 92]。典型应用是光滑混合面与补洞。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/0492a618bdcbd853288a81c938ffa9988c551a29b2afb909f05414a98d433c17.jpg" alt="图 4.7 — 曲面光顺的应用：在给定曲面部件之间构造光滑混合面（左），以及用光滑面片填洞（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.7 — 曲面光顺的应用：在给定曲面部件之间构造光滑混合面（左），以及用光滑面片填洞（右）。

💡 **图解重点**：左侧 Y 形三通管中，灰色圆柱端部是固定约束，红色区域是由公平性能量自动生成的混合面，与两端圆柱相切衔接；右侧兔子背部的洞（绿色边界）被灰色光滑面片补齐，与周围曲面自然过渡。两例的共同结构是：边界固定、内部由能量极小化决定。

</div>


**膜能量与线性化。** 最常用的公平性泛函是膜能量

$$
E_{\mathrm{M}}(\mathbf{x}) = \iint_\Omega \sqrt{\det(\mathbf{I})}\; \mathrm{d}u\,\mathrm{d}v,
$$

即曲面面积（式 3.3），在固定边界约束下极小化得到"夹持的肥皂泡"——膜曲面/极小曲面。但该能量高度非线性（第一基本形式行列式的平方根），数值极小化困难。于是把第一基本形式替换为一阶偏导数，线性化为 **Dirichlet 能量**

$$
\tilde{E}_{\mathrm{M}}(\mathbf{x}) = \iint_\Omega \|\mathbf{x}_u\|^2 + \|\mathbf{x}_v\|^2\; \mathrm{d}u\,\mathrm{d}v,
$$

它对 $\mathbf{x}$ 是二次的。

**变分推导（1D 版本）。** 考虑 $E(f) = \int_a^b (f_x)^2 \mathrm{d}x$，边界固定 $f(a), f(b)$。设 $f$ 是极小化元，任取满足 $u(a)=u(b)=0$ 的扰动 $u$，则 $E(f+\lambda u)$ 作为 $\lambda$ 的函数在 $\lambda=0$ 取极小，导数为零：

$$
\left.\frac{\partial E(f+\lambda u)}{\partial \lambda}\right|_{\lambda=0} = \int_a^b 2 f_x u_x\, \mathrm{d}x = 0.
$$

分部积分并利用 $u(a)=u(b)=0$ 得 $-\int_a^b f_{xx} u\, \mathrm{d}x = 0$；由于对任意 $u$ 都须成立，只能 $f_{xx} = \Delta f = 0$。这就是该极小化问题的 **Euler-Lagrange 方程**——它把"极小化泛函"转化为"求解 PDE"。

**回到 2D 与离散。** 对 $\tilde{E}_{\mathrm{M}}$ 做同样推导（用散度定理代替分部积分、更复杂的边界约束），得 $\Delta \mathbf{x}(u,v) = 0$。移植到三角网格：把 $\mathbf{x}(u,v)$ 换成顶点坐标向量 $\mathbf{x}$、$\Delta$ 换成离散 Laplace-Beltrami，得到线性系统

$$
\mathbf{L}\mathbf{x} = \mathbf{0},
$$

直接解出最优顶点位置（膜曲面）。

**薄板与最小变化。** 若目标是最小化曲率而非面积，从非线性薄板能量 $E_{\mathrm{TP}}(\mathbf{x}) = \iint_\Omega \kappa_1^2 + \kappa_2^2\, \mathrm{d}u\,\mathrm{d}v$ 出发，用二阶导数线性化得 $\tilde{E}_{\mathrm{TP}} = \iint_\Omega \|\mathbf{x}_{uu}\|^2 + 2\|\mathbf{x}_{uv}\|^2 + \|\mathbf{x}_{vv}\|^2\, \mathrm{d}u\,\mathrm{d}v$，其 Euler-Lagrange 方程为 $\Delta^2 \mathbf{x} = 0$，配 $C^1$ 边界约束（在 $\partial\Omega$ 上同时规定位置与法向）；离散时通常改为固定两环边界顶点 [Kobbelt et al. 98b]，同样达到近似 $C^1$ 边界光滑，系统为 $\mathbf{L}^2 \mathbf{x} = \mathbf{0}$。更高阶可最小化曲率的变化率 $\iint_\Omega (\partial \kappa_1/\partial \mathbf{t}_1)^2 + (\partial \kappa_2/\partial \mathbf{t}_2)^2\, \mathrm{d}u\,\mathrm{d}v$（式 4.9），即**最小变化曲面** [Moreton and Séquin 92]，离散为六阶 PDE $\Delta^3 \mathbf{x} = 0$。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/c9b39cb6c56c2b23f9cc524fc0db3f4bf75ba6c61c0570d269a7464300b5f638.jpg" alt="图 4.8 — 蓝色区域由最小化不同公平性泛函确定：膜曲面（$\Delta \mathbf{x}=0$，左）、薄板曲面（$\Delta^2 \mathbf{x}=0$，中）、最小变化曲面（$\Delta^3 \mathbf{x}=0$，右）" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.8 — 蓝色区域由最小化不同公平性泛函确定：膜曲面（$\Delta \mathbf{x}=0$，左）、薄板曲面（$\Delta^2 \mathbf{x}=0$，中）、最小变化曲面（$\Delta^3 \mathbf{x}=0$，右）；Euler-Lagrange 方程阶数 $k$ 决定边界处最高 $C^{k-1}$ 光滑度。

💡 **图解重点**：三个 90° 弯管中，银灰圆柱为固定端、蓝色为光顺区域。左图膜曲面的蓝色区域窄、与圆柱交界处出现尖锐的"鞍状"折角（仅 $C^0$ 边界）；中图薄板曲面过渡明显更圆润（$C^1$）；右图最小变化曲面衔接最平滑。该序列把"阶数 $k$ → 边界光滑度 $C^{k-1}$"的抽象结论变成了肉眼可见的曲率连续性差异。

</div>


### 光顺与扩散流的统一：稳态、Jacobi 迭代与离散化影响

光顺与去噪并非两套理论：对上述公平曲面，$k$ 阶拉普拉斯 $\Delta^k \mathbf{x}$ 在整个曲面上恒为零（构造使然），而它正是 $k$ 阶拉普拉斯流 $\partial \mathbf{x}/\partial t = \Delta^k \mathbf{x}$ 的更新向量——**公平曲面是该流的稳态**。更进一步：$k$ 阶流的一步显式积分等价于解线性系统 $\Delta^k \mathbf{x} = \mathbf{0}$ 的一次（阻尼）Jacobi 迭代；而一步 $h=\infty$ 的隐式积分直接给出 $\Delta^k \mathbf{x} = \mathbf{0}$。因此拉普拉斯流收敛到公平曲面，去噪迭代做到极限就是光顺。

同一框架把 $\mathbf{x}$ 换成任意 $\mathbf{f}\colon \mathcal{S} \to \mathbb{R}^d$ 即可服务全书：最小畸变参数化 $\Delta \mathbf{u} = \mathbf{0}$（第 5 章）、最小化拉伸与弯曲的变形 $k_s \Delta \mathbf{d} + k_b \Delta^2 \mathbf{d} = \mathbf{0}$（第 9 章）、补洞光滑面片 $\Delta^2 \mathbf{x} = \mathbf{0}$（第 8 章）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch04-smoothing/ebe74b815870f191b814b49426230ed1d86e8fa142ffc345c41fc5aae2e493d9.jpg" alt="图 4.9 — 求解 $\Delta^2 \mathbf{x} = \mathbf{0}$ 时不同 Laplace-Beltrami 离散的对比：不规则输入网格（左）、均匀拉普拉斯（中）、余切拉普拉斯（右）；小图为各自的平均曲率。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 4.9 — 求解 $\Delta^2 \mathbf{x} = \mathbf{0}$ 时不同 Laplace-Beltrami 离散的对比：不规则输入网格（左）、均匀拉普拉斯（中）、余切拉普拉斯（右）；小图为各自的平均曲率。

💡 **图解重点**：左侧头部线框三角化极不规则、密度起伏大；中间均匀拉普拉斯解出的蓝色面片出现鼓包与起伏伪影，旁边曲率小图布满绿色噪声斑点；右侧余切解出的面片光滑贴合，曲率小图干净均匀。结论：在顶点密度不均的网格上，均匀拉普拉斯会把"密度差异"误读为"几何形状"，光顺必须用几何感知的余切离散。

</div>


### 延伸方向：各向异性、双边与非线性光顺

本章只讨论各向同性、线性光顺。三条进阶路线值得记住：**各向异性扩散流**把 $\Delta f = \operatorname{div} \nabla f$ 扩展为 $\partial f/\partial t = \operatorname{div} \mathbf{D} \nabla f$，用数据依赖的扩散张量 $\mathbf{D}(\mathbf{x})$ 让平滑沿特征方向进行、不跨越锐边 [Perona and Malik 90]；**双边滤波**同时考虑空间域与值域（此处为法向变化），使每个顶点成为相似法向邻域的加权平均 [Fleishman et al. 03, Jones et al. 03]；**非线性光顺**直接求解真正的非线性极小化问题（如 $\Delta H = 0$ [Schneider and Kobbelt 01]、离散 Willmore 流 [Bobenko and Schröder 05]），数值更难但结果对初始三角化/参数化的依赖更小、质量更高。

## 本章小结

**核心公式链**：

- 流形谐波低通：$\tilde{\mathbf{f}} = \sum_{i=1}^{m} \langle \mathbf{e}_i, \mathbf{f}\rangle \mathbf{e}_i$，$\mathbf{L}\mathbf{e}_i = \lambda_i \mathbf{e}_i$；
- 扩散流：$\partial \mathbf{f}/\partial t = \lambda \mathbf{L}\mathbf{f}$；显式 $\mathbf{f}(t+h) = (\mathbf{Id} + h\lambda \mathbf{L})\mathbf{f}(t)$，隐式 $(\mathbf{Id} - h\lambda \mathbf{L})\mathbf{f}(t+h) = \mathbf{f}(t)$；
- 光顺系统：$\mathbf{L}^k \mathbf{x} = \mathbf{0}$（$k=1$ 膜、$k=2$ 薄板、$k=3$ 最小变化），边界光滑度 $C^{k-1}$。

**方法选型对比**：

| 方法 | 核心方程 | 计算代价 | 关键特性 / 适用场景 |
|---|---|---|---|
| 流形谐波 | 谱截断 / 传递函数卷积 | 特征分解，昂贵 | 理想低通、滤波最灵活；离线分析 |
| 显式扩散流 | $\mathbf{x}_i \gets \mathbf{x}_i + h\lambda \Delta \mathbf{x}_i$ | 稀疏矩阵-向量乘，低 | 需小步长；快速去噪 |
| 隐式扩散流 | $(\mathbf{Id} - h\lambda \mathbf{L})\mathbf{f}(t+h) = \mathbf{f}(t)$ | 稀疏求解，中 | 无条件稳定，大步长 |
| 光顺（fairing） | $\mathbf{L}^k \mathbf{x} = \mathbf{0}$ | 稀疏求解，中 | 最光滑形状；混合面、补洞、$C^{k-1}$ 边界 |

**关键工程判断**：余切拉普拉斯几何感知、保三角形形状，是默认选择；均匀拉普拉斯附带切向松弛，仅在需要正则化三角化时（重网格化）使用。双拉普拉斯（$k=2$）是去噪与光顺之间效率/质量的折中点。

## 复习自检清单

- ☐ 能解释为什么复指数函数是拉普拉斯算子的特征函数，以及这一观察如何把傅里叶变换推广为流形谐波。
- ☐ 能写出离散流形谐波低通滤波公式，并说明截断数 $m$ 与传递函数 $F(\omega)$ 各自控制什么。
- ☐ 能从扩散方程分别推导出显式与隐式 Euler 积分格式，并说明二者在稳定性与每步代价上的差异。
- ☐ 能说明拉普拉斯平滑为何等价于平均曲率流（$\Delta \mathbf{x} = -2H\mathbf{n}$），以及为何该性质只对余切拉普拉斯成立。
- ☐ 能对比均匀与余切拉普拉斯在三角化正则化与形状保持上的行为差异，并给出各自的适用场景。
- ☐ 能复现从 1D 膜能量 $E(f)=\int (f_x)^2 \mathrm{d}x$ 经变分扰动、分部积分得到 Euler-Lagrange 方程 $\Delta f = 0$ 的完整推导。
- ☐ 能说出膜/薄板/最小变化三种公平性能量分别对应 $\mathbf{L}^k\mathbf{x}=\mathbf{0}$ 的阶数 $k$ 与边界光滑度 $C^{k-1}$，以及离散中"固定两环顶点"约束的作用。
- ☐ 能解释公平曲面与扩散流的三重等价关系：流的稳态、一步显式积分 = 一次阻尼 Jacobi 迭代、$h=\infty$ 隐式积分 = 光顺系统。

---

原书章节：*Polygon Mesh Processing* — **4. Smoothing**（p.61–74）
