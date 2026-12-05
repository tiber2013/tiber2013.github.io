---
title: "第 3 章 · 微分几何与离散算子"
chapter: 3
---

# 第 3 章 · 微分几何与离散算子

<div class="src-note">
本页为《Polygon Mesh Processing》<b>3. Differential Geometry</b>（p.41–60）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

本章是全书的数学地基：它回答一个核心问题——**当曲面只是一堆三角面片、处处不可导时，如何定义并计算曲线曲面微分几何中的那些量（长度、角度、法向、梯度、Laplace 算子、平均/高斯曲率）？** 全章沿「平面曲线 → 光滑参数曲面 → 三角网格离散算子」三级台阶展开：先用曲线建立弧长与曲率的直觉，再借世界地图展开的例子引入参数化曲面、第一/第二基本形式、主曲率与 Laplace-Beltrami 算子，最后落地为工程中最常用的三件套——面积/角度加权法向、余切权 Laplace-Beltrami 算子（cotangent formula）与 Gauss-Bonnet 离散高斯曲率。它依赖第 1 章的曲面表示与第 2 章的半边/有向边数据结构（邻域遍历、半边方向都直接用到），同时是后续几乎所有算法的算子来源：第 4 章平滑靠 Laplacian，第 5 章参数化靠梯度与余切权，第 7 章简化用到曲率，第 9 章微分坐标编辑同样建立在本章公式之上。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/66cc5d49d582b41d14ea893aaaf156636abc29b87ad074512f437f0ba42ae30c.jpg" alt="图 3.0 — 第 3 章「Differential Geometry（微分几何）」的章头题图：一个带红、绿、黄多层描边的立体蓝色数字「3」。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.0 — 第 3 章「Differential Geometry（微分几何）」的章头题图：一个带红、绿、黄多层描边的立体蓝色数字「3」。

💡 **图解重点**：多层彩色描边本身就是「离散逼近光滑」的视觉隐喻——一层层叠加的轮廓暗示用分段线性的离散结构去逼近连续的光滑对象，正是本章从光滑微分几何走向离散微分几何的主题。

</div>


## 本章要点

- **一切几何量都是逐点定义的**：切向量、法向、基本形式、曲率都随曲面位置变化，公式中的 $(u,v)$ 只是省略书写，不可忘记其局部性。
- **第一基本形式 $\mathbf{I} = \mathbf{J}^T\mathbf{J}$ 编码曲面的度量**（长度、角度、面积），只依赖一阶导数，是「内蕴（intrinsic）」信息的来源；**第二基本形式 $\mathbf{II}$ 编码弯曲**，依赖二阶导数与法向。
- **高斯曲率 $K=\kappa_1\kappa_2$ 是内蕴量**（Gauss 卓越定理：局部等距不变），而平均曲率 $H=(\kappa_1+\kappa_2)/2$ 依赖嵌入方式；但 **Laplace-Beltrami 算子本身是内蕴的**，即使它作用在坐标函数上给出非内蕴的 $-2H\mathbf{n}$。
- **顶点法向的三种加权**：常数权最快但不看几何；面积权 = 未归一化叉积、极高效；角度权最贵但综合效果最好——多数应用推荐角度权。
- **余切公式** $\Delta f(v_i)=\frac{1}{2A_i}\sum_j(\cot\alpha_{ij}+\cot\beta_{ij})(f_j-f_i)$ 是图形学事实标准，由「混合有限元/有限体积 + 散度定理」导出；缺点是对角和 $>\pi$ 时权重为负（参数化中可能翻转三角形），且不是纯内蕴的。
- **均匀图 Laplacian**（Taubin）只看连通性、对嵌入完全不变：平面点集上也可能非零，不适合一般网格；但这一「嵌入不变性」可反向利用于各向同性重网格化（第 4、6 章）。
- **离散高斯曲率直接来自 Gauss-Bonnet 定理**：$K(v_i)=\frac{1}{A_i}(2\pi-\sum_j\theta_j)$，即角度亏损除以面积；配合 $H=\frac12\|\Delta\mathbf{x}_i\|$ 可反解主曲率 $\kappa_{1,2}=H\pm\sqrt{H^2-K}$。
- **离散化没有免费午餐**：Wardetzky 等人证明对称性、局部性、线性精确性、正性四个理想性质不可兼得——余切公式满足前三条、牺牲正性；选型必须按应用权衡。

## 核心内容与图文精讲

### 3.1 平面曲线：弧长参数化与曲率

考虑嵌入 $\mathbb{R}^2$ 的光滑平面曲线 $\mathbf{x}:[a,b]\to\mathbb{R}^2$，切向量 $\mathbf{x}'(u)$ 是坐标函数的一阶导（点力学中即速度向量），法向由旋转 $90°$ 得到：$\mathbf{n}(u)=\mathbf{x}'(u)^\perp/\|\mathbf{x}'(u)^\perp\|$。要求参数化正则：$\mathbf{x}'(u)\neq\mathbf{0}$。

**参数化是任意的，形状才是本质**。书中例子：$\mathbf{x}_1(u)=(u,u)^T$ 与 $\mathbf{x}_2(u)=(u^2,u^2)^T$ 描述同一条线段，通过重参数化 $v(u)=u^2$ 相互转化。因此微分几何关心的是**与参数化无关的量**——长度与曲率。

**弧长**：曲线段长度为 $l(c,d)=\int_c^d\|\mathbf{x}'(u)\|\,\mathrm{d}u$，切向量编码了曲线的度量。由此可定义保长的弧长参数化

$$
s(u)=\int_a^u\|\mathbf{x}'(t)\|\,\mathrm{d}t,
$$

它把参数区间映到 $[0,L]$，且从 $\mathbf{x}(0)$ 到 $\mathbf{x}(s)$ 的弧长恰为 $s$。**工程注记**：任何正则曲线都能做弧长参数化，但第 5 章会看到曲面上一般不存在这样的典范参数化——这是曲线与曲面世界的第一个重要不对称。

**曲率**：在弧长参数化下 $\kappa(s):=\|\mathbf{x}''(s)\|$，等价关系 $\mathbf{x}''(s)=\kappa(s)\mathbf{n}(s)$ 表明曲率是带符号的（翻转法向则变号）。曲率衡量曲线偏离直线的程度：直线曲率恒为零；常曲率曲线是圆弧；曲率也可定义为**密切圆（osculating circle）半径的倒数**——过三点 $\mathbf{x}(u_-),\mathbf{x}(u),\mathbf{x}(u_+)$ 的圆在 $u_-,u_+\to u$ 时的极限，其半径为 $1/\kappa(u)$ 且与曲线在 $\mathbf{x}(u)$ 处相切。这个「三点定圆」的构造在离散化时会反复出现（例如外接圆心的 Voronoi 单元）。

### 3.2 参数化曲面：从展开世界地图说起

曲面情形最自然的入口是画地图：世界表面是闭合的，必须**剪开**才能摊平。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/26675c930bd8ec69ee13cf7a55f2421770a8f47c3b2ed72dda3fcda991513cb4.jpg" alt="图 3.1 — 「沿一条子午线剪开，我就能展开世界！」四联图：地球 → 沿经线（黄色剪刀路径）剪开 → 展开时两个极点被拉伸成线段、剪开的子午线变成两条边界 → 最终得到矩形世界地图，角上标注 A、B、C、D。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.1 — 「沿一条子午线剪开，我就能展开世界！」四联图：地球 → 沿经线（黄色剪刀路径）剪开 → 展开时两个极点被拉伸成线段、剪开的子午线变成两条边界 → 最终得到矩形世界地图，角上标注 A、B、C、D。

💡 **图解重点**：注意展开后**北极变成线段 AC、南极变成线段 BD**（点被拉伸成线），而**剪开的子午线在地图上出现两次**（边界 AB 与 CD 是同一条经线）——一座恰好坐在子午线上的城市会在地图上出现两次。这正是参数化的两大痼疾的具象化：**边界处的度量畸变**与**闭合曲面上无法避免的割缝/重叠**，为第 5 章平面参数化必须引入割边埋下伏笔。

</div>


地图上每个点由两个坐标 $(\theta,\phi)$ 定位，球面的参数方程为

$$
\mathbf{x}(\theta,\phi)=\begin{pmatrix} R\cos\theta\cos\phi \\ R\sin\theta\cos\phi \\ R\sin\phi \end{pmatrix},\qquad \theta\in[0,2\pi],\ \phi\in[-\pi/2,\pi/2].
$$

它与隐式方程 $x^2+y^2+z^2=R^2$ 的分工不同：隐式方程用于**测试点是否在曲面上**，参数方程描述**如何把矩形参数域变换成球面**（呼应第 1 章的表示分类）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/eedfebe5fa2c6bb68b14a2ff29178bf33e5032d329fe0af4532b9925a2cd2ddb.jpg" alt="图 3.1b — 参数域矩形 $[0,2\pi]\times[-\pi,\pi]$ 上布满细密网格，其中一个黑点标记参数对 $(\theta,\phi)$ 对应的位置。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.1b — 参数域矩形 $[0,2\pi]\times[-\pi,\pi]$ 上布满细密网格，其中一个黑点标记参数对 $(\theta,\phi)$ 对应的位置。

💡 **图解重点**：这张「纯参数域」小图强调微分几何的视角转换——**先在平坦的参数空间里做微积分，再通过映射 $\mathbf{x}(u,v)$ 搬运到曲面上**。参数域上的规则网格是后续所有「畸变度量」的参照系。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/56376a486f43ee41896824f1ccec58ff7f48b662b82f62bd2f84d4f902fd9e77.jpg" alt="图 3.2 — 球面坐标三联图：左为参数矩形与点；中为球面上绘出的等 $\theta$ 线（红色，经线）与等 $\phi$ 线（蓝色，纬线），可见两极附近网格被严重拉伸；右为 $\theta$、$\phi$ 两个夹角的几何定义示意。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.2 — 球面坐标三联图：左为参数矩形与点；中为球面上绘出的等 $\theta$ 线（红色，经线）与等 $\phi$ 线（蓝色，纬线），可见两极附近网格被严重拉伸；右为 $\theta$、$\phi$ 两个夹角的几何定义示意。

💡 **图解重点**：等 $\theta$ 线（iso-$\theta$）是过两极的经线大圆，等 $\phi$ 线（iso-$\phi$）是纬线圈（$\phi=0$ 为赤道）。参数域里正交的**规则方格**贴到球面上后，**在两极附近方格被高度扭曲**——这一视觉对比就是「参数化畸变」的直观定义，下一小节的各向异性椭圆将把它定量化。

</div>


一般曲面记作 $\mathbf{x}(u,v)=(x(u,v),y(u,v),z(u,v))^T$，$(u,v)\in\Omega\subset\mathbb{R}^2$。

### 3.3 度量性质：雅可比矩阵与第一基本形式

曲面的度量同样由一阶导数决定。两个偏导数 $\mathbf{x}_u,\mathbf{x}_v$ 分别是两条等参数曲线 $\mathbf{C}_u(t)=\mathbf{x}(u_0+t,v_0)$、$\mathbf{C}_v(t)=\mathbf{x}(u_0,v_0+t)$ 在 $\mathbf{x}(u_0,v_0)$ 处的切向量；正则参数化要求 $\mathbf{x}_u\times\mathbf{x}_v\neq\mathbf{0}$，法向为 $\mathbf{n}=\dfrac{\mathbf{x}_u\times\mathbf{x}_v}{\|\mathbf{x}_u\times\mathbf{x}_v\|}$。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/6894b96a6a06474a23a68ce6f0400be2ee18b156c0dabb62d7302561a85f265c.jpg" alt="图 3.3 — 参数域 $\Omega$（画着人脸草图）中的向量 $\bar{\mathbf{w}}$ 经映射 $\mathbf{x}(u,v)$ 变换为曲面 $S$ 上的切向量 $\mathbf{w}$；右侧人脸曲面上标出切向量 $\ma" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.3 — 参数域 $\Omega$（画着人脸草图）中的向量 $\bar{\mathbf{w}}$ 经映射 $\mathbf{x}(u,v)$ 变换为曲面 $S$ 上的切向量 $\mathbf{w}$；右侧人脸曲面上标出切向量 $\mathbf{x}_u$、$\mathbf{x}_v$、$\mathbf{w}$ 以及三条等参数/像曲线 $C_u$、$C_v$、$C_w$。

💡 **图解重点**：核心是**线性映射 $\mathbf{w}=\mathbf{J}\bar{\mathbf{w}}$**，其中雅可比矩阵 $\mathbf{J}=[\mathbf{x}_u,\mathbf{x}_v]$ 是 $3\times 2$ 矩阵。参数空间里的一条直线 $(u,v)=(u_0,v_0)+t\bar{\mathbf{w}}$ 经 $\mathbf{x}$ 的像是一条曲线 $C_w$，其切向量就是 $\mathbf{J}\bar{\mathbf{w}}$。$\mathbf{J}$ 就是「参数域 → 曲面」这台机器在每一点的局部线性模型，**它编码了映射如何扭曲角度、距离与面积**。

</div>


**第一基本形式**：设 $\bar{\mathbf{w}}_1,\bar{\mathbf{w}}_2$ 是参数域中的单位方向，则它们在曲面上的像的内积为

$$
\mathbf{w}_1^T\mathbf{w}_2=(\mathbf{J}\bar{\mathbf{w}}_1)^T(\mathbf{J}\bar{\mathbf{w}}_2)=\bar{\mathbf{w}}_1^T(\mathbf{J}^T\mathbf{J})\bar{\mathbf{w}}_2,
$$

于是定义

$$
\mathbf{I}=\mathbf{J}^T\mathbf{J}=\begin{bmatrix} E & F \\ F & G \end{bmatrix}:=\begin{bmatrix} \mathbf{x}_u^T\mathbf{x}_u & \mathbf{x}_u^T\mathbf{x}_v \\ \mathbf{x}_u^T\mathbf{x}_v & \mathbf{x}_v^T\mathbf{x}_v \end{bmatrix}.
$$

$\mathbf{I}$（又称度量张量）在切空间上定义内积：切向量长度 $\|\mathbf{w}\|^2=\bar{\mathbf{w}}^T\mathbf{I}\bar{\mathbf{w}}$；参数域曲线 $\mathbf{u}(t)$ 的像的弧长为

$$
l(a,b)=\int_a^b\sqrt{E\,u_t^2+2F\,u_t v_t+G\,v_t^2}\,\mathrm{d}t;
$$

参数区域 $U$ 对应的曲面面积为

$$
A=\iint_U\sqrt{\det(\mathbf{I})}\,\mathrm{d}u\,\mathrm{d}v=\iint_U\sqrt{EG-F^2}\,\mathrm{d}u\,\mathrm{d}v.
$$

**各向异性椭圆**：把参数域中的小圆经 $\mathbf{x}$ 变换，一般变成小椭圆。设 $\mathbf{I}$ 的特征向量为 $\bar{\mathbf{e}}_1,\bar{\mathbf{e}}_2$、特征值为 $\lambda_1,\lambda_2$，则椭圆轴为 $\mathbf{e}_i=\mathbf{J}\bar{\mathbf{e}}_i$，轴长为 $\sigma_i=\sqrt{\lambda_i}$——它们恰是 $\mathbf{J}$ 的奇异值，可由特征多项式零点显式求出：

$$
\sigma_{1,2}=\sqrt{\tfrac12(E+G)\pm\sqrt{(E-G)^2+4F^2}}.
$$

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/6bbde14ea2c2d5cbeb24d47f472d575637fd98cd74cc46ab54ac2e755c929201.jpg" alt="图 3.4 — 各向异性：参数域中人脸眼睛附近的一个小圆（带特征向量 $\bar{\mathbf{e}}_1,\bar{\mathbf{e}}_2$）经映射变成曲面上切平面内的椭圆，轴为 $\mathbf{e}_1,\mathbf{e}_2" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.4 — 各向异性：参数域中人脸眼睛附近的一个小圆（带特征向量 $\bar{\mathbf{e}}_1,\bar{\mathbf{e}}_2$）经映射变成曲面上切平面内的椭圆，轴为 $\mathbf{e}_1,\mathbf{e}_2$，并标出局部坐标轴 $x^u,x^v$。

💡 **图解重点**：圆变椭圆 = **映射在各方向上的伸缩率不同**。$\sigma_1/\sigma_2$ 直接量化了图 3.2 中球面两极方格被拉扁的程度；这个「奇异值比」思想在第 5 章会升级为共形/拉伸畸变度量的核心工具。

</div>


### 3.4 曲面曲率：法曲率、主曲率与两个标量

把曲率概念从曲线推广到曲面，办法是**研究曲面内嵌曲线的曲率**。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/87864ee35761c76bc3f53de2a7d8a7aca042fc50fb064607885d9291fb515725.jpg" alt="图 3.5 — 一个鞍形曲面片，标出法向量（竖直箭头）、切向量与法截面（normal section）：由切向量与法向量张成的平面与曲面相交，得到一条嵌入曲面的平面曲线。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.5 — 一个鞍形曲面片，标出法向量（竖直箭头）、切向量与法截面（normal section）：由切向量与法向量张成的平面与曲面相交，得到一条嵌入曲面的平面曲线。

💡 **图解重点**：法截面是「用平面曲线给曲面曲面把脉」的切片工具——**切向量方向转一圈，法截面曲线的曲率 $\kappa_n$ 随之变化**，其极值即主曲率。图中曲面呈马鞍形，暗示该处法曲率有正有负，对应双曲点（$K<0$）。

</div>


设切向量 $\mathbf{t}=u_t\mathbf{x}_u+v_t\mathbf{x}_v$（参数域表示 $\bar{\mathbf{t}}=(u_t,v_t)^T$），**法曲率**为

$$
\kappa_n(\bar{\mathbf{t}})=\frac{\bar{\mathbf{t}}^T\mathbf{II}\,\bar{\mathbf{t}}}{\bar{\mathbf{t}}^T\mathbf{I}\,\bar{\mathbf{t}}}=\frac{e\,u_t^2+2f\,u_t v_t+g\,v_t^2}{E\,u_t^2+2F\,u_t v_t+G\,v_t^2},
$$

其中**第二基本形式**由二阶偏导与法向的点积构成：

$$
\mathbf{II}=\begin{bmatrix} e & f \\ f & g \end{bmatrix}:=\begin{bmatrix} \mathbf{x}_{uu}^T\mathbf{n} & \mathbf{x}_{uv}^T\mathbf{n} \\ \mathbf{x}_{uv}^T\mathbf{n} & \mathbf{x}_{vv}^T\mathbf{n} \end{bmatrix}.
$$

让 $\bar{\mathbf{t}}$ 绕法向旋转，这个有理二次型取到两个极值：**主曲率** $\kappa_1\ge\kappa_2$，对应唯一（当 $\kappa_1\neq\kappa_2$ 时）的**主方向** $\mathbf{t}_1,\mathbf{t}_2$。若 $\kappa_1=\kappa_2$ 则该点为**脐点（umbilical）**，曲率剖面各向同性——球面与平面全是脐点，且只由脐点构成的连通曲面必为球面片或平面片。

**Euler 定理**把任意方向的法曲率归约为两个主曲率的凸组合：

$$
\kappa_n(\bar{\mathbf{t}})=\kappa_1\cos^2\psi+\kappa_2\sin^2\psi,
$$

$\psi$ 为 $\mathbf{t}$ 与 $\mathbf{t}_1$ 的夹角；且主方向恒正交。这个正交性在第 6 章四边形主导重网格化中被直接利用——曲率线网天然构成正交四边形场。

**曲率张量**把局部弯曲打包成一个对称 $3\times3$ 矩阵：$\mathbf{C}=\mathbf{P}\mathbf{D}\mathbf{P}^{-1}$，其中 $\mathbf{P}=[\mathbf{t}_1,\mathbf{t}_2,\mathbf{n}]$，$\mathbf{D}=\mathrm{diag}(\kappa_1,\kappa_2,0)$。

两个最常用的标量：

$$
H=\frac{\kappa_1+\kappa_2}{2}\quad(\text{平均曲率}),\qquad K=\kappa_1\kappa_2\quad(\text{高斯曲率}).
$$

$K$ 的符号对曲面点分类：椭圆点（$K>0$，局部凸）、双曲点（$K<0$，局部鞍形）、抛物点（$K=0$，通常位于椭圆/双曲区的分界曲线上）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/dab8ccfbedfe5aadee235913f6645a220e7db6973582fc6ceee11fae04a0385d.jpg" alt="图 3.6 — 汽车模型的曲率可视化：左为平均曲率（色标从低蓝到高红），右为高斯曲率（色标 $&gt;0$ 蓝、$0$ 绿、$&lt;0$ 红）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.6 — 汽车模型的曲率可视化：左为平均曲率（色标从低蓝到高红），右为高斯曲率（色标 $>0$ 蓝、$0$ 绿、$<0$ 红）。

💡 **图解重点**：左图中车身棱线、引擎盖折痕呈红黄色（平均曲率大），平坦面板呈蓝色——$H$ 突出**一切弯曲**，不辨凹凸。右图大面积绿色（$K\approx0$，柱状/可展表面），而轮拱、灯孔边缘出现红蓝交替的细带——$K$ 的符号切换标记**凸（蓝，$>0$）与鞍（红，$<0$）区域的边界**。两图对比说明：$H$ 适合看「哪里弯得厉害」，$K$ 适合看「哪里是凸包、哪里是鞍部」，二者常配合用于曲面质检。

</div>


**内蕴几何**：只依赖第一基本形式的性质称为内蕴的——住在曲面上的二维生物无需第三维即可感知（曲线长度、角度）。**Gauss 卓越定理**：高斯曲率在局部等距变换下不变，故 $K$ 内蕴、可直接由 $\mathbf{I}$ 决定；而平均曲率依赖嵌入、非内蕴。（注意：intrinsic 一词也常指「与具体参数化无关」。）

**Laplace 与 Laplace-Beltrami 算子**：$\Delta=\nabla\cdot\nabla$，对欧氏平面上的 $f(u,v)$ 即 $\Delta f=f_{uu}+f_{vv}$。定义在流形上的推广为 $\Delta_{\mathcal{S}}f=\mathrm{div}_{\mathcal{S}}\nabla_{\mathcal{S}}f$。把它作用在曲面坐标函数上，得到**平均曲率向量**：

$$
\Delta_{\mathcal{S}}\mathbf{x}=-2H\mathbf{n}.
$$

**关键辨析**：等式右边含非内蕴的 $H$，但**算子本身只依赖度量（第一基本形式），是内蕴的**。这条性质是第 4 章谱平滑、第 5 章共形参数化的理论支点。后文语境清楚时一律简写 $\Delta$。

### 3.5 离散化的总策略：局部平均区域

多边形网格是分片线性的，二阶导数不存在，上述定义不能直接套用。离散化的统一思路是：**把微分量解释为某个局部邻域 $\mathcal{N}(\mathbf{x})$ 上的空间平均**。邻域通常取 $n$-环 $\mathcal{N}_n(v_i)$ 或局部测地圆盘。**邻域尺寸是精度与稳定性的旋钮**：邻域越大，平均带来的平滑越强、抗噪越好；数据干净时小邻域更能捕捉细节。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/62622f8b272481e2d59b88ef6d01f6a4927c402acbc132a9bfe37187f0e418a5.jpg" alt="图 3.7 — 三种局部平均区域（蓝色多边形），均定义在中心顶点的一环邻域上：左为重心单元（Barycentric cell，连接三角形重心与边中点）；中为 Voronoi 单元（重心换成外心）；右为混合 Voronoi 单元（Mixed " loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.7 — 三种局部平均区域（蓝色多边形），均定义在中心顶点的一环邻域上：左为重心单元（Barycentric cell，连接三角形重心与边中点）；中为 Voronoi 单元（重心换成外心）；右为混合 Voronoi 单元（Mixed Voronoi）。

💡 **图解重点**：注意中间图中**钝角三角形的外心跑到了三角形外面**，导致蓝色 Voronoi 区域「溢出」甚至与邻域交叠；右图对钝角三角形改用「对边中点」替代外心，蓝色区域重新变成本环内的凸多边形，**所有单元恰好铺满曲面（完美 tiling）**。工程结论：Voronoi 单元能给出紧的误差界（Meyer et al. 03），但混合 Voronoi 的近似性质略优——实现时应处理钝角退化情形。

</div>


### 3.6 离散法向：三种顶点法向加权

面法向就是两条边叉积的归一化：$\mathbf{n}(T)=\dfrac{(\mathbf{x}_j-\mathbf{x}_i)\times(\mathbf{x}_k-\mathbf{x}_i)}{\|(\mathbf{x}_j-\mathbf{x}_i)\times(\mathbf{x}_k-\mathbf{x}_i)\|}$。顶点法向取一环邻域内面法向的归一化加权和：

$$
\mathbf{n}(v)=\frac{\sum_{T\in\mathcal{N}_1(v)}\alpha_T\,\mathbf{n}(T)}{\left\|\sum_{T\in\mathcal{N}_1(v)}\alpha_T\,\mathbf{n}(T)\right\|}.
$$

三种权重方案：

| 权重 $\alpha_T$ | 计算成本 | 特点 |
|---|---|---|
| 常数 $\alpha_T=1$ | 最低 | 无视边长/面积/角度，不规则网格上结果反直觉 |
| 面积 $\alpha_T=\lvert T\rvert$ | 很低（面积加权法向即未归一化叉积） | 与平均区域思想一致，但仍可能反直觉 |
| 角度 $\alpha_T=\theta_T$ | 较高（需三角函数） | 相当于在小测地圆盘上平均，总体效果最好 |

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/774a472ebd82971be6f47b2a21b683d287127a5270c2b57dcb3c229e9751c882.jpg" alt="图 3.8 — 规则细分圆柱上三种顶点法向的对比：左为线框网格；中为常数权与面积权的结果（高光线呈波浪状扭曲）；右为角度权的结果（高光线平直光滑）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.8 — 规则细分圆柱上三种顶点法向的对比：左为线框网格；中为常数权与面积权的结果（高光线呈波浪状扭曲）；右为角度权的结果（高光线平直光滑）。

💡 **图解重点**：判据是**Phong 高光的走向**。中间图中白色高光带沿圆柱轴线呈**锯齿/波浪状起伏**——常数权与面积权在三角化的规则网格上仍产生系统性法向偏差；右图高光是一条**笔直、均匀的光带**，说明角度权恢复了圆柱的旋转对称性。结论：对渲染与曲率估计，角度加权法向是效率与精度的最佳折中（更多对比见 Max 99、Jin et al. 05）。

</div>


### 3.7 离散梯度：重心基函数与常数梯度

设分片线性函数 $f$ 在顶点取值 $f_i$，三角形内线性插值 $f(\mathbf{u})=f_iB_i(\mathbf{u})+f_jB_j(\mathbf{u})+f_kB_k(\mathbf{u})$，其中 $\mathbf{u}$ 是三角形诱导的 2D 共形参数化下的参数对。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/2a45585ba319e38c314fad1a25fb2a75b049024803a859bba17e1eff438deb2d.jpg" alt="图 3.9 — 三角形上重心插值的三个线性基函数 $B_i(\mathbf{x})$、$B_j(\mathbf{x})$、$B_k(\mathbf{x})$：每个基函数在自己的顶点处取值为 1、在对边上为 0，橙色区域即其「支撑锥」。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.9 — 三角形上重心插值的三个线性基函数 $B_i(\mathbf{x})$、$B_j(\mathbf{x})$、$B_k(\mathbf{x})$：每个基函数在自己的顶点处取值为 1、在对边上为 0，橙色区域即其「支撑锥」。

💡 **图解重点**：每个 $B_i$ 是**以顶点 $v_i$ 为尖、以对面边为底的「帐篷面」**。因为 $B_i$ 沿对边方向不变，其最陡上升方向必**垂直于对边**——这正是梯度公式 $\nabla B_i=(\mathbf{x}_k-\mathbf{x}_j)^\perp/(2A_T)$ 的几何来源（$(\cdot)^\perp$ 为三角形平面内逆时针旋转 $90°$，$A_T$ 为三角形面积）。又因单位分解 $B_i+B_j+B_k=1$，基函数梯度之和为零，梯度可写成只含函数值差的形式。

</div>


于是三角形内梯度为常数：

$$
\nabla f(\mathbf{u})=(f_j-f_i)\frac{(\mathbf{x}_i-\mathbf{x}_k)^\perp}{2A_T}+(f_k-f_i)\frac{(\mathbf{x}_j-\mathbf{x}_i)^\perp}{2A_T}.
$$

这个「每三角形一个常向量」的梯度场是第 5 章参数化与第 9 章变形算法的基本构件。

### 3.8 离散 Laplace-Beltrami 算子：均匀 Laplacian 与余切公式

**均匀图 Laplacian**（Taubin 95）：

$$
\Delta f(v_i)=\frac{1}{|\mathcal{N}_1(v_i)|}\sum_{v_j\in\mathcal{N}_1(v_i)}(f_j-f_i).
$$

作用在坐标函数上，$\Delta\mathbf{x}_i$ 指向一环顶点的均值。它**只依赖连通性、对嵌入完全不敏感**：即使所有顶点共面（期望 $H=0$、Laplacian 应为零），结果也可能非零——因此不适合非均匀网格。但「嵌入不变性」并非一无是处：第 4、6 章会用它做各向同性重网格化的顶点分布优化。

**余切公式**（Meyer et al. 03，混合有限元/有限体积推导）：目标是把 $\Delta f$ 在平均区域 $A_i$ 上积分，用散度定理把面积分化为边界积分：

$$
\int_{A_i}\Delta f\,\mathrm{d}A=\int_{\partial A_i}\nabla f\cdot\mathbf{n}\,\mathrm{d}s.
$$

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch03-differential-geometry/e2068181c17dfd8e1417a4b781049d70e6f3aaffdfc8303640f2d332868052cc.jpg" alt="图 3.10 — 推导离散 Laplace-Beltrami 与高斯曲率算子所用各量的示意图：左图为顶点 $\mathbf{x}_i$ 的蓝色平均区域 $A_i$、边界 $\partial A_i$、外法向 $\mathbf{n}$、邻域内" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 3.10 — 推导离散 Laplace-Beltrami 与高斯曲率算子所用各量的示意图：左图为顶点 $\mathbf{x}_i$ 的蓝色平均区域 $A_i$、边界 $\partial A_i$、外法向 $\mathbf{n}$、邻域内角 $\theta_j$ 及边 $v_iv_j$ 两侧的对角 $\alpha_{ij}$、$\beta_{ij}$；右图为单个三角形，标出平均区域边界与两条边的交点 a、b（边中点）及虚线弦。

💡 **图解重点**：左图是「全局账本」——每条邻边贡献两个对角 $\alpha_{ij},\beta_{ij}$（分别位于邻边两侧的两个三角形中），$\theta_j$ 则用于右下方的 Gauss-Bonnet 高斯曲率公式。右图是「局部计算」——$\partial A_i$ 穿过三角形两边中点 a、b，弦 $(\mathbf{a}-\mathbf{b})$ 与边 $(\mathbf{x}_j-\mathbf{x}_k)$ 平行且为其一半，于是边界积分化为 $\frac12\nabla f\cdot(\mathbf{x}_j-\mathbf{x}_k)^\perp$。由于 $\nabla f$ 在三角形内是常数，积分极其廉价——这是整个推导「混合有限元（三角形内线性插值）+ 有限体积（对偶单元上积分）」结构的精髓。

</div>


逐三角形代入梯度公式，利用面积与余弦的恒等式化简后，每个三角形贡献

$$
\int_{\partial A_i\cap T}\nabla f\cdot\mathbf{n}\,\mathrm{d}s=\frac12\big(\cot\gamma_k\,(f_j-f_i)+\cot\gamma_j\,(f_k-f_i)\big),
$$

$\gamma_j,\gamma_k$ 为三角形在 $v_j,v_k$ 处的内角。对整个平均区域求和并按图 3.10 重标对角，得到**离散平均 Laplace-Beltrami**：

$$
\Delta f(v_i):=\frac{1}{2A_i}\sum_{v_j\in\mathcal{N}_1(v_i)}(\cot\alpha_{ij}+\cot\beta_{ij})(f_j-f_i).
$$

这就是图形学中最广泛使用的余切公式，支撑着第 4 章平滑、第 5 章参数化、第 9 章形状建模。**两个已知缺陷**：

1. 当 $\alpha_{ij}+\beta_{ij}>\pi$（钝角配置）时权重为负，参数化等应用中可能导致三角形翻转；
2. 结果**不是纯内蕴的**——两个等距但三角化不同的曲面会得到不同结果。

**离散散度**（Tong et al. 03）补全算子链条：对每三角形常向量场 $\mathbf{w}_T$，

$$
\operatorname{div}\mathbf{w}(v_i)=\frac{1}{A_i}\sum_{T\in\mathcal{N}_1(v_i)}\nabla B_i|_T\cdot\mathbf{w}_T\,A_T.
$$

三个离散算子彼此**一致**：离散意义下仍有 $\Delta f=\operatorname{div}\nabla f$。

### 3.9 离散曲率与离散曲率张量

把 Laplacian 作用在坐标函数上即得离散平均曲率向量，绝对平均曲率为

$$
H(v_i)=\frac12\|\Delta\mathbf{x}_i\|.
$$

离散高斯曲率是 **Gauss-Bonnet 定理**的直接翻译——角度亏损除以面积：

$$
K(v_i)=\frac{1}{A_i}\Big(2\pi-\sum_{v_j\in\mathcal{N}_1(v_i)}\theta_j\Big),
$$

$\theta_j$ 为各入射三角形在 $v_i$ 处的角（图 3.10 左）。由 $H$、$K$ 可反解主曲率：

$$
\kappa_{1,2}(v_i)=H(v_i)\pm\sqrt{H(v_i)^2-K(v_i)}.
$$

**离散曲率张量**（Cohen-Steiner & Morvan 03）：对每条边赋一个「沿边方向曲率为零、跨边方向曲率由二面角决定」的张量，再在邻域上平均，得到简洁的求和公式：

$$
\mathbf{C}(v)=\frac{1}{A(v)}\sum_{\mathbf{e}\in A(v)}\beta(\mathbf{e})\,\|\mathbf{e}\cap A(v)\|\,\bar{\mathbf{e}}\,\bar{\mathbf{e}}^T,
$$

其中 $\beta(\mathbf{e})$ 是边 $\mathbf{e}$ 两侧面法向的带符号二面角，$\bar{\mathbf{e}}$ 为单位方向。邻域 $A(v)$ 取一环/二环或测地圆盘（网格疏密不均时测地盘更合理）。注意 Rusinkiewicz 04 的警告：**低价数顶点与小邻域下张量平均会失真**。该方法已成功用于各向同性重网格化（Alliez et al. 03a）与曲率域形状处理（Eigensatz et al. 08）。

### 3.10 方法谱系与选型判断

原书 3.4 节勾勒了离散微分几何的方法版图，可按思路归为三类：

| 路线 | 代表工作 | 核心思想 | 权衡 |
|---|---|---|---|
| 变分/能量最小化 | Pinkall & Polthier 93 | 最小化网格上 Dirichlet 能量导出余切公式 | 与余切公式等价，视角不同 |
| 内蕴修复 | Bobenko & Springborn 07 | 在**内蕴 Delaunay 三角化**上求值 | 消除对具体三角化的依赖（纯内蕴化） |
| 正权替代 | Zayer et al. 05b | 均值坐标（正权）+ 圆面积积分 | 避免负权，但精度下降 |
| 局部曲面重建 | Cazals & Pouget 03; Welch & Witkin 94; Goldfeather & Interrante 04 | 拟合低次多项式曲面片（可带法向）后解析求值 | 能处理噪声，代价是拟合与参数选择 |
| 法向差分 | Rusinkiewicz 04; Theisel et al. 04 | 顶点法向场的有限差分 | 简单，但低几何精度 |
| 离散外微积分 | Grinspun et al. 08 | DEC 框架统一定义算子 | 理论优雅，生态较新 |

收尾的理论结论值得记住：**Wardetzky et al. 07 证明对称性、局部性、线性精确性、正性四性质不可兼得**——余切公式满足前三者而负权破坏正性。离散化选型没有「最好」，只有「对本应用最合适」。

## 本章小结

**核心公式速查**：

- 弧长与曲率：$s(u)=\int_a^u\|\mathbf{x}'\|\mathrm{d}t$；$\kappa=\|\mathbf{x}''(s)\|$，$\mathbf{x}''=\kappa\mathbf{n}$，密切圆半径 $1/\kappa$。
- 度量：$\mathbf{J}=[\mathbf{x}_u,\mathbf{x}_v]$，$\mathbf{I}=\mathbf{J}^T\mathbf{J}=\begin{bmatrix}E&F\\F&G\end{bmatrix}$；面积元 $\sqrt{EG-F^2}$；各向异性轴长 $\sigma_{1,2}=\sqrt{\frac{E+G}{2}\pm\sqrt{(\frac{E-G}{2})^2+F^2}}$（即 $\mathbf{J}$ 的奇异值）。
- 弯曲：$\kappa_n(\bar{\mathbf{t}})=\frac{\bar{\mathbf{t}}^T\mathbf{II}\bar{\mathbf{t}}}{\bar{\mathbf{t}}^T\mathbf{I}\bar{\mathbf{t}}}$；Euler：$\kappa_n=\kappa_1\cos^2\psi+\kappa_2\sin^2\psi$；$H=\frac{\kappa_1+\kappa_2}{2}$，$K=\kappa_1\kappa_2$；$\Delta_{\mathcal{S}}\mathbf{x}=-2H\mathbf{n}$。
- 离散三件套：法向 $\mathbf{n}(v)\propto\sum_T\alpha_T\mathbf{n}(T)$（推荐 $\alpha_T=\theta_T$）；梯度 $\nabla B_i=(\mathbf{x}_k-\mathbf{x}_j)^\perp/2A_T$；余切 Laplacian $\Delta f(v_i)=\frac{1}{2A_i}\sum_j(\cot\alpha_{ij}+\cot\beta_{ij})(f_j-f_i)$。
- 离散曲率：$H(v_i)=\frac12\|\Delta\mathbf{x}_i\|$；$K(v_i)=\frac{1}{A_i}(2\pi-\sum_j\theta_j)$；$\kappa_{1,2}=H\pm\sqrt{H^2-K}$；边张量平均 $\mathbf{C}(v)=\frac{1}{A(v)}\sum_{\mathbf{e}}\beta(\mathbf{e})\|\mathbf{e}\cap A(v)\|\bar{\mathbf{e}}\bar{\mathbf{e}}^T$。

**关键判断**：

1. 内蕴（只依赖 $\mathbf{I}$）：长度、角度、面积、高斯曲率、Laplace-Beltrami 算子；非内蕴：平均曲率、余切 Laplacian 的逐点取值（依赖三角化）。
2. 平均区域三选一：重心单元（简单）、Voronoi 单元（误差界紧）、混合 Voronoi（钝角修正、完美铺满、近似略优）。
3. 余切公式的负权与三角化依赖是已知缺陷；需要正权用均值坐标，需要纯内蕴用内蕴 Delaunay。
4. 均匀 Laplacian 的「嵌入不变」在平滑/曲率场景是缺陷，在重网格化场景是特性。

## 复习自检清单

- ☐ 能解释为什么曲率必须用弧长参数化（或等价地用重参数化）来定义，并写出 $\kappa$ 与 $\mathbf{x}''$、$\mathbf{n}$ 的关系及密切圆构造。
- ☐ 能从世界地图展开的例子说出参数化的两类畸变（极点拉伸、子午线重复），并写出球面参数方程与等 $\theta$/等 $\phi$ 曲线的几何含义。
- ☐ 能推导 $\mathbf{w}=\mathbf{J}\bar{\mathbf{w}}$、第一基本形式 $\mathbf{I}=\mathbf{J}^T\mathbf{J}$，并用 $\mathbf{I}$ 写出弧长与面积积分；能说明 $\sigma_{1,2}$ 为何是 $\mathbf{J}$ 的奇异值。
- ☐ 能陈述法曲率公式、Euler 定理与主曲率/主方向/脐点的定义，并解释 $K$ 的三种符号分类各自对应的局部形状。
- ☐ 能辨析「高斯曲率内蕴、平均曲率非内蕴、但 Laplace-Beltrami 算子内蕴」这三句话的含义，并解释 $\Delta_{\mathcal{S}}\mathbf{x}=-2H\mathbf{n}$ 为何不矛盾。
- ☐ 能画出重心/Voronoi/混合 Voronoi 三种平均区域，说明钝角三角形外心越界问题及混合单元的修补方式。
- ☐ 能比较常数/面积/角度三种顶点法向权重的计算成本与效果，并用圆柱高光图解释角度权为何更优。
- ☐ 能沿「散度定理 → 边中点弦 → 逐三角形积分 → 对角化简」复述余切公式的推导，并说出它的两个缺陷（负权、非纯内蕴）及 Wardetzky 四性质中它满足哪三条。

---

原书章节：*Polygon Mesh Processing* — **3. Differential Geometry**（p.41–60）
