---
title: "第 6 章 · 重网格化"
chapter: 6
---

# 第 6 章 · 重网格化

<div class="src-note">
本页为《Polygon Mesh Processing》<b>6. Remeshing</b>（p.97–122）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

本章解决的核心问题是：**给定一个（近似流形的）三角网格，如何重新生成一个单元形状、密度、对齐方式都满足质量要求的新网格**。在《Polygon Mesh Processing》的几何处理管线中，重网格化处于承上启下的位置：它依赖第 2 章的网格数据结构（半边/翼边结构支撑局部拓扑操作）、第 3 章的离散微分几何（法向、主曲率方向场）、第 4 章的光顺滤波（切向松弛）以及第 5 章的参数化（全局/局部映射用于采样与对应维护）；其输出则直接服务于数值仿真（FEM 需要高质量单元）、几何建模与编辑（四边形网格便于 B 样条拟合与对称建模），并与第 7 章的简化（增量式重网格化本质上是分裂与折叠的交替）、第 8 章的模型修复（重网格化假设输入已是流形，而修复处理拓扑缺陷）互为补充。本章从各向同性/各向异性、局部/全局结构等概念入手，以 Voronoi 图与 Delaunay 三角化为几何基础，系统讲解三角形重网格化的三大范式（贪心式、变分式、增量式）与四边形主导重网格化的曲线采样方法。

## 本章要点

- **重网格化的定义**（引自 Alliez et al. 07 综述）：给定一个 3D 网格，计算另一个网格，使其单元满足某些质量要求，同时可接受地逼近输入——"逼近"既可以是位置上的，也可以是法向或更高阶微分性质上的。
- **网格质量的非拓扑维度**包括：采样密度、规则性、单元尺寸、朝向、对齐与形状；元素可分为各向同性（理想为等边三角形/正方形）与各向异性（沿主曲率方向拉伸，逼近效率高）。
- **全局结构分级**：不规则 → 半规则（细分产生，奇异点少而恒定）→ 高度规则（多数顶点正则）→ 完全规则（可存为 2D 数组，即 geometry image）；完全规则网格只对拓扑上（部分）环面的模型可行，其余需切割成拓扑圆盘。
- **对应关系维护**是所有重网格化算法的关键：全局参数化、局部参数化、直接投影三种策略各有代价——参数化昂贵且有畸变，直接投影需切向约束来稳定，局部参数化稳定但簿记开销大。
- **Delaunay 三角化的空球性质与最大化最小角性质**是网格生成的理论基石；**受限 Delaunay 三角化**（对偶 Voronoi 面与曲面相交的单纯复形子集）在采样足够稠密时对曲面有拓扑与几何逼近保证。
- **三角形各向同性重网格化三大范式**：贪心式（Delaunay 细化+过滤，有终止性与质量/无自交保证）、变分式（CVT + Lloyd 松弛，质量最好但依赖参数化）、增量式（分裂/折叠/翻转/松弛交替，简单鲁棒、无需参数化）。
- **增量式算法的阈值 $\frac{4}{5}$ 与 $\frac{4}{3}$ 是收敛到均匀边长的关键**，配合切向松弛产生滞回行为。
- **四边形主导重网格化**的核心是曲线采样：沿主曲率方向追踪曲率线，交点定顶点、直线段定边；Alliez et al. 依赖全局参数化（限 genus-0），Marinov & Kobbelt 直接在 3D 追踪并引入置信度外推，无拓扑限制。

## 核心内容与图文精讲

### 章节导览与重网格化的定义

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/036252419e570d5b862fb8ff9d6cf6d62e18f404f4a40b61f2169b91df5eef50.jpg" alt="图 6.0 — 第 6 章题图：数字&quot;6&quot;由绿色三角网格铺满构成，直观暗示本章主题——用三角单元重新离散曲面。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.0 — 第 6 章题图：数字"6"由绿色三角网格铺满构成，直观暗示本章主题——用三角单元重新离散曲面。

💡 **图解重点**：题图本身就是一个"重网格化"的隐喻：任意几何形状最终都要落到满足一定质量要求的三角剖分上，这正是本章反复讨论的对象。

</div>


本章开宗明义：重网格化是数值仿真与几何建模（形状编辑、动画、morphing）中提升网格质量的关键技术。它有两个目标——降低复杂度（即第 7 章的简化）与提升质量以支撑下游应用。与第 8 章的通用网格修复不同，重网格化算法通常**假设输入已经是流形三角网格（或其一部分）**，因此"质量"专指非拓扑属性：采样密度、规则性、尺寸、朝向、对齐与单元形状。

### 局部结构：元素类型、形状、密度与对齐

**元素类型**上，三角形网格更易生成，四边形网格往往只能得到"四边形主导"（quad-dominant）结果。任意四边形网格可通过插入对角线平凡地转为三角网格；反向转换则可用重心细分（每个三角形分成三个四边形）或"一到三"分裂（每个三角形在重心处分成三个新三角形并丢弃原边）。

**元素形状**分为各向同性与各向异性两类：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/acb809e55bf2bc24257f9517bf44337e2342c75a532ffaa555bf323748a29ff2.jpg" alt="图 6.1 — 各向同性：低（左）与高（右）的对比。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.1 — 各向同性：低（左）与高（右）的对比。

💡 **图解重点**：左图中细长的黄色三角形与四边形在方向上杂乱无章，长宽比极端；右图经过"各向同性化"后变成接近等边三角形与正方形。三角形的"圆度"可用外接圆半径与最短边长之比度量（Shewchuk 97）。各向同性单元使 FEM/几何处理系统条件数更好；各向异性单元若沿主曲率方向对齐，则达到相同逼近质量所需单元数更少，且天然表达圆柱、圆锥等几何基元的结构。

</div>


**元素密度**分均匀与非均匀（自适应）两种：自适应网格把小单元分配到高曲率区域，设计得当时可用显著更少的单元达到与均匀网格可比的逼近质量。

**元素对齐与朝向**：重网格化本质是对分段光滑曲面的重采样，锐利特征可能产生混叠伪影，因此单元必须对齐锐边以正确表达切向不连续；各向异性单元的朝向对忠实逼近形状至关重要（Nadler 86）。

### 全局结构：从不规则到完全规则

三角网格中，内部顶点价数为 6、边界顶点价数为 4 时称为**正则顶点**，否则为不规则（奇异）顶点；四边形网格的正则价数分别为 4 与 3。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/c0a0465b0d35c1599c5639b0b2df656fb5c4c7acc4386ec488b5c01fce25e6e9.jpg" alt="图 6.2 — 网格的全局结构：不规则（左）、半规则（中）、规则（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.2 — 网格的全局结构：不规则（左）、半规则（中）、规则（右）。

💡 **图解重点**：左图（扫描人头）连接完全杂乱，三角形大小与走向毫无规律；中图（细分产生）几乎处处是六价顶点，仅少数奇异点；右图网格的价数分布高度一致，几乎全部为规则六边形排布。三张图直观展示了"规则性"这一连续谱。

</div>


据此网格全局结构分为四级：

- **不规则网格**：连接性无任何规律。
- **半规则网格**：由粗网格正则细分产生，均匀细化下奇异顶点数少且恒定，适合多分辨率分析与建模（在粗基网格上定义模型的自然参数化）。
- **高度规则网格**：多数顶点正则，但不必来自细分过程；适合数值仿真，且压缩算法可利用近乎均匀的价数分布做高效连接性编码。
- **完全规则网格**：所有顶点正则，可紧凑表示为 2D 数组（geometry image），利于高效渲染。

工程判断：完全规则网格只对拓扑上（部分）为**环面**的模型可行，其余模型必须切成一个或多个拓扑圆盘（接缝处规则性被破坏，且需正确处理接缝）；重网格化算法捕捉全局结构的能力（把整组单元对齐到主导几何特征，如几何基元的全局曲率线）与网格分割技术强相关。

### 对应关系（Correspondences）

所有重网格化算法都要计算生成网格上的点 $p$ 与输入网格上对应点 $\varphi(p)$ 之间的映射，并在迭代移动顶点时维护它。三种策略：

- **全局参数化**：把模型整体参数化到 2D 域，在 2D 中分布/移动采样点后再提升回 3D。代价高，切割成拓扑圆盘时可能有参数畸变或不连续。
- **局部参数化**：为每个 $\varphi(p)$ 维护测地邻域的局部参数化，采样点离开邻域时重新计算。稳定、质量高，但跟踪、缓存与重参数化的簿记开销昂贵。
- **直接投影**：把采样点投影到输入模型最近的元素（点/边/三角形）上。朴素投影在点离表面太远时会产生局部与全局折叠；实践中把点的移动约束在切平面内可稳定投影算子——虽无理论保证，但确保采样点不会离表面太远。

### Voronoi 图与 Delaunay 三角化

设 $\mathcal{P} = \{\mathbf{p}_1, \ldots, \mathbf{p}_n\}$ 为 $\mathbb{R}^d$ 中的站点集，每个站点的 Voronoi 区域为

$$
V(\mathbf{p}_i) = \{\mathbf{x} \in \mathbb{R}^d \colon \|\mathbf{x} - \mathbf{p}_i\| \leq \|\mathbf{x} - \mathbf{p}_j\|, \forall j \neq i\}.
$$

非空 Voronoi 区域及其面与关联关系构成 Voronoi 图。它是 $\mathbb{R}^d$ 的划分；等距轨迹（bisector，二维为直线、三维为平面）是仿射子空间，Voronoi 胞腔是半空间的交，因此**必为凸集**；位于凸包边界上的站点对应无界胞腔。二维中 $k$ 维面是 $3-k$ 个 Voronoi 胞腔的交：Voronoi 顶点一般等距于三个站点，Voronoi 边等距于两个站点。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/f7064650de1d83a757effc10038c1df0facafa89f9cffbf91787a1cbc9b272f0.jpg" alt="图 6.3 — 点集的 2D Voronoi 图（左）、同一集合的 2D Delaunay 三角化（中）及两者叠加（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.3 — 点集的 2D Voronoi 图（左）、同一集合的 2D Delaunay 三角化（中）及两者叠加（右）。

💡 **图解重点**：叠加图中可以清楚看到对偶关系——每条蓝色 Delaunay 边穿过一条黑色 Voronoi 边，每个 Delaunay 三角形对应一个 Voronoi 顶点；左上角密集点簇处出现大量小三角形与小胞腔，说明单元尺寸由局部点密度决定。

</div>


**对偶结构**：若 $k+1$ 个点的 Voronoi 胞腔有非空交，则它们构成一个 Delaunay 单纯形。二维中 Delaunay 三角形对偶于三胞腔相会的 Voronoi 顶点，Delaunay 边对偶于双胞腔相会的 Voronoi 边，Delaunay 顶点对偶于其 Voronoi 胞腔；Delaunay 三角化覆盖点集的凸包。

Delaunay 三角化的关键性质：

- **空球性质（局部）**：若三角化的每个 $d$-单纯形的外接球不包含 $\mathcal{P}$ 中任何点，则它是 Delaunay 三角化；反之，任何能被不含 $\mathcal{P}$ 点的外接超球包围的 $k$-单纯形都是其面。
- **最大化最小角（全局，二维）**：Delaunay 三角化使最小三角形角最大。
- **字典序角度向量最大（更强的全局性质）**：按字典序使角度向量最大的三角化即 Delaunay 三角化。

小角度在有限元中引起数值问题，这两条全局性质正是 Delaunay 方法成功的根源。

**受限 Delaunay 三角化**：记 $\mathrm{Del}_X(\mathcal{P})$ 为 Del($\mathcal{P}$) 中对偶 Voronoi 面与 $X$ 相交的子复形。三维中受限到曲面 $\mathcal{S}$ 的三角化由对偶 Voronoi 边与曲面相交的 Delaunay 面（三角形）组成。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/dd08b6142c8a7b460a664daacc221b8a43eefa6c644a5783da67eb2b7fa94b67.jpg" alt="图 6.4 — 限制在平面闭合曲线上的 Delaunay 三角化：受限三角化的边用蓝色实线表示，与曲线相交的 Voronoi 边用红色实线表示。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.4 — 限制在平面闭合曲线上的 Delaunay 三角化：受限三角化的边用蓝色实线表示，与曲线相交的 Voronoi 边用红色实线表示。

💡 **图解重点**：红色 Voronoi 边像"探针"一样穿过黑色闭合曲线，每条被穿过的 Voronoi 边对应的蓝色 Delaunay 边就落在曲线上——这正是"对偶 Voronoi 边与曲面相交"这一定义的可视化，也是 6.5.1 节贪心算法用 Voronoi 边探测曲面的几何依据。当采样足够稠密时，$\mathrm{Del}_{\mathcal{S}}(\mathcal{P})$ 对光滑闭曲面有拓扑与几何（Hausdorff 距离、法向、曲率、面积）逼近保证。

</div>


### 三角形各向同性重网格化：三大范式

现有算法可粗略分为三类：

- **贪心式（greedy）**：每次执行一个局部修改（如插入顶点），直到满足初始目标。
- **变分式（variational）**：把问题转化为最小化能量泛函，低能量对应好解（全局最优一般难以达到）；求解器通常做全局松弛（顶点重定位与重三角化）直到收敛。
- **增量式（incremental）**：交替进行细化与简化，中间穿插松弛过程。

一个关键观察：**二维各向同性点采样能产生形状良好的三角形**（三维中不成立，会出现 sliver——四个顶点近似均匀分布在 circumsphere 赤道上的扁平四面体）。因此各向同性重网格化可归结为**尽量均匀地分布点集**的问题。

#### 贪心式：Delaunay 细化与过滤

核心原理是细化并过滤 3D Delaunay 三角化：每步在输入曲面上取一点插入三角化，取点位置选在**曲面与 Voronoi 边的交点**——即用 Voronoi 边探测曲面。过滤即更新受限 Delaunay 三角化 $\mathrm{Del}_{\mathcal{S}}(\mathcal{P})$。

两个预备概念：

- **曲面 Delaunay 球**：以曲面 $\mathcal{S}$ 上的点为球心、外接 $\mathrm{Del}_{\mathcal{S}}(\mathcal{P})$ 某面 $f$ 的球，记为 $B_f = B(\mathbf{c}_f, r_f)$。
- **中轴（medial axis）**：开集 $\mathcal{O}$ 的中轴 $M(\mathcal{O})$ 是"在 $\partial\mathcal{O}$ 上至少有两个最近点"的点集的闭包；以中轴上点为心、内部含于 $\mathcal{O}$ 且球面与 $\partial\mathcal{O}$ 相交的球为中点球。**reach（局部特征尺寸）** $\rho(\mathbf{x})$ 是 $\mathbf{x}$ 到中轴的距离。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/e1475a9a79bef85e90357e2fd73b1dc74cbb388f96534525a73e0596c681da82.jpg" alt="图 6.5 — 平面曲线补集的中轴：细线为曲线的平行线，圆界定一个中点球。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.5 — 平面曲线补集的中轴：细线为曲线的平行线，圆界定一个中点球。

💡 **图解重点**：粗黑线即中轴——它是平行线族的自相交/退化轨迹；图中大圆是内切于曲线凹处的中点球，其圆心在中轴上、半径等于该处 reach。这张图解释了为什么"细化到所有曲面 Delaunay 球半径小于 reach 的某个比例"能控制单元质量：球半径过大意味着采样太稀，无法分辨局部特征。

</div>


算法维护点集 $\mathcal{P}$、$\mathrm{Del}(\mathcal{P})$、$\mathrm{Del}_{\mathcal{S}}(\mathcal{P})$ 与"坏面"列表 $L$（坏面指其曲面 Delaunay 球半径 $r_f > \psi(\mathbf{c}_f)$，其中 $\psi$ 是定义在 $\mathcal{S}$ 上、有正下界的函数）。伪代码：

```
refine()
    while L 非空
        从 L 弹出一个坏面 f
        c_f = dual(f) ∩ S
        将 c_f 插入 P
        更新 Del(P)
        更新 Del_S(P)
        更新 L：移除不再是 Del_S(P) 面的旧坏面，加入新坏面
```

在 $\psi \leq \epsilon \cdot \rho$（$\epsilon = 0.2$，$\rho$ 为 reach）的假设下，算法保证有限步终止（需把 reach 与零隔开，即限制在 $C^{1,1}$ 曲面类——法向存在且 Lipschitz；输入网格只是 $C^{1,1}$ 曲面的近似）。终止后输出（受限 Delaunay 的分片线性插值）具有**拓扑保证**（与输入曲面同胚）、**几何逼近保证**（Hausdorff 距离、法向、曲率、面积）与**质量保证**（三角形所有角有下界）。基本操作只需"直线-曲面求交"这一 oracle，实现中常用八叉树加速。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/1e3200fc9fabb9b82a49cfcc5a12204b94d894b8f3ddf051596bd48f18ae7ac0.jpg" alt="图 6.6 — 用 Delaunay 细化与过滤做各向同性重网格化：输入（左）是插值型曲面重建算法的输出。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.6 — 用 Delaunay 细化与过滤做各向同性重网格化：输入（左）是插值型曲面重建算法的输出。

💡 **图解重点**：左图重建结果布满细长、重叠的坏三角形（尤其在鸭身曲面处），右图输出则是尺寸渐变平滑、形状接近等边的各向同性网格——鸭颈细处单元自然变小，体现算法对局部特征的自适应。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/d28e16000bef2ecf58e73aa2e3970972f2f64c563a52bd9fdfa2db853ec06aed.jpg" alt="图 6.7 — Delaunay 细化与过滤重网格化：输入（左）是曲面重建后简化的不规则网格；输出（右）是所有三角形角均大于 25 度的各向同性网格。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.7 — Delaunay 细化与过滤重网格化：输入（左）是曲面重建后简化的不规则网格；输出（右）是所有三角形角均大于 25 度的各向同性网格。

💡 **图解重点**：这是一个 200 万三角形规模的实例（以输入网格顶点中随机 20 个点作种子）。左右对比说明贪心算法能在大规模不规则输入上稳定产出满足角度下界的网格。

</div>


该方法的独特优势：**构造上保证输出不自交**（从 3D Delaunay 三角化中提取）、不依赖任何参数化、鲁棒性好——这些性质常被其他重网格化技术忽视，但对生成仿真用体网格至关重要。

#### 变分式：CVT 与 Lloyd 松弛

变分方法要回答两个问题：优化什么准则？利用哪些自由度（顶点位置连续 + 连接性离散）？准则的"动物园"（角度、边长、紧致度……）反映了"最佳网格"本身难以定义。实践中常用间接准则：**各向同性点采样 ⇒ 良好三角形**。

二维均匀布点的经典工具是**质心 Voronoi 剖分（CVT）**：给定有界域 $\Omega$ 上的密度函数，若每个站点与其 Voronoi 区域的质心重合，则称该 Voronoi 剖分为 CVT。质心为

$$
\mathbf{c}_i = \frac{\int_{V_i} \mathbf{x} \cdot \rho(\mathbf{x})\,\mathrm{d}\mathbf{x}}{\int_{V_i} \rho(\mathbf{x})\,\mathrm{d}\mathbf{x}},\tag{6.1}
$$

其中 $\rho(\mathbf{x})$ 控制 Voronoi 胞腔大小。CVT 与能量函数

$$
E(\mathbf{p}_1, \dots, \mathbf{p}_n, V_1, \dots, V_n) = \sum_{i=1}^{n} \int_{V_i} \rho(\mathbf{x}) \|\mathbf{x} - \mathbf{p}_i\|^2\, d\mathbf{x}
$$

紧密相关：当 $\mathbf{p}_i$ 是其区域质心 $\mathbf{c}_i$ 时能量最小；且固定站点集时，Voronoi 剖分使能量最小。这解释了 CVT 在数值分析、选址优化、资源分配、向量量化等领域的广泛应用。

构造 CVT 的 **Lloyd 松弛**是确定性不动点迭代：(1) 构造当前站点的 Voronoi 剖分；(2) 按式 (6.1) 计算质心并把站点移到质心；(3) 重复直到收敛。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/a98b0b4cc6721abba1264fe7acf99057ef809b4709fd8a33a7858d1b797934d2.jpg" alt="图 6.8 — 从左到右：普通 Voronoi 剖分（站点为黑点、胞腔质心为红点）；1 次 Lloyd 迭代后；3 次迭代后；收敛后的 CVT，每个站点与其胞腔质心重合。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.8 — 从左到右：普通 Voronoi 剖分（站点为黑点、胞腔质心为红点）；1 次 Lloyd 迭代后；3 次迭代后；收敛后的 CVT，每个站点与其胞腔质心重合。

💡 **图解重点**：第一幅图中黑点与红点明显分离且胞腔大小悬殊；随迭代进行，胞腔逐渐"均一化"，最终形成近似正六边形的规则剖分——这是"点均匀分布 ⇒ 三角形形状良好"直觉的二维演示。

</div>


Alliez et al. [Alliez et al. 03b] 将其用于曲面重网格化：先做全局**共形平面参数化**，在参数空间用密度函数补偿展平造成的面积畸变后做 Lloyd 松弛，再提升回 3D。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/90358d6e4a91e612e3a7c3cdcede0cb6fe4d2999bf31c7b910cbe5f6d32302e0.jpg" alt="图 6.9 — David 头像的各向同性重网格化：先计算平面共形参数化（上排），在参数空间做各向同性采样与 Lloyd 松弛得到非均匀 CVT，据此均匀重网格化（下排）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.9 — David 头像的各向同性重网格化：先计算平面共形参数化（上排），在参数空间做各向同性采样与 Lloyd 松弛得到非均匀 CVT，据此均匀重网格化（下排）。

💡 **图解重点**：上排中间的棋盘格贴图直观暴露了共形参数化在头发等细节处的剧烈面积畸变（棋盘格被拉得极小）；下排的密度图（灰度）正是为补偿这种畸变设计的——中心暗区对应参数空间中被压缩的区域，需要更密的采样。

</div>


算法伪代码：

```
isotropic_remeshing(输入三角网格 M)
    对 M 做共形参数化
    计算密度函数
    在参数空间中：
        按密度函数随机采样
        repeat 直到收敛：
            Voronoi 剖分
            站点移动到 Voronoi 胞腔质心
    将 2D Delaunay 三角化提升回 3D
```

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/58ce574ad30a4917d6599a208884e21856aa2eb22e90df3310f9b00a223074fb.jpg" alt="图 6.10 — fandisk 模型 1 万顶点的均匀重网格化（去掉底面以获得拓扑圆盘）：初始采样（左上）；20 次 Lloyd 迭代后（右上）；Lloyd 收敛后 CVT 特写（左下）；重网格化结果全局视图（中下）；锐利特征处特写（右下" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.10 — fandisk 模型 1 万顶点的均匀重网格化（去掉底面以获得拓扑圆盘）：初始采样（左上）；20 次 Lloyd 迭代后（右上）；Lloyd 收敛后 CVT 特写（左下）；重网格化结果全局视图（中下）；锐利特征处特写（右下）。

💡 **图解重点**：左上初始采样杂乱，右上经 20 次迭代后点分布明显均匀；左下 CVT 特写中蓝色曲线是**约束边**（特征线），Lloyd 迭代在**有界 Voronoi 图**（约束 Delaunay 三角化的伪对偶）上进行，因此折痕与角点等锐利特征被完整保留——这是"变分式 + 约束"保特征的关键技巧。

</div>


为缓解高畸变与闭合/高亏格模型的人工切割问题，Surazhsky et al. 把 Lloyd 松弛应用到一组**局部重叠参数化**上：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/39e1fa29bf53460fe258711a7775b5dfd6b6396b05826dcffb5566413da76228.jpg" alt="图 6.11 — 使用重叠参数化的各向同性重网格化。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.11 — 使用重叠参数化的各向同性重网格化。

💡 **图解重点**：红框标出头部区域——算法在每个局部测地邻域内独立做参数化与松弛，避免了全局参数化对高亏格模型（如 David 的卷发、颈肩结构）的切割与畸变问题，代价是需要维护大量局部参数化的簿记。

</div>


#### 增量式：分裂-折叠-松弛交替

Botsch & Kobbelt [04b] 的算法（Vorsatz et al. 03 的简化版）以目标边长为输入，反复执行：分裂长边、折叠短边、均衡价数、切向松弛、投影回曲面，直到所有边长接近目标值。它**不需要参数化，也不需要（测地）Voronoi 胞腔计算**，实现简单且鲁棒。

```
remesh(目标边长)
    low = 4/5 * 目标边长
    high = 4/3 * 目标边长
    for i = 0 to 10 do
        split_long_edges(high)
        collapse_short_edges(low, high)
        equalize_valences()
        tangential_relaxation()
        project_to_surface()
```

阈值 $\frac{4}{5}$ 与 $\frac{4}{3}$ 是**收敛到均匀边长的关键**：它们保证每次分裂/折叠后边长比之前更接近目标；与交错的切向平滑共同产生滞回（hysteresis）行为。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/16608a249110ae830e0bd382daf5aac7444731a4d4ee5563fa88bb7cf7cefc7f.jpg" alt="图 6.12 — 局部重网格化算子。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.12 — 局部重网格化算子。

💡 **图解重点**：四组算子自上而下分别是：边折叠（两个六价顶点合并为一个八价局部结构）、边分裂（2-4 分裂，四边形一分为二并插入中点）、边翻转（四边形换对角线，改变局部连接性）、顶点重定位（顶点移动改变三角形形状但不改连接）。这四个算子构成增量式重网格化的全部"词汇表"。

</div>


各算子细节：

- **split_long_edges(high)**：遍历所有边，长于 high 的边在中点分裂，两个相邻三角形被平分（2-4 分裂）。
- **collapse_short_edges(low, high)**：折叠所有短于 low 的边，但必须防止沿短边链折叠产生任意长的新边、抵消分裂的工作——每次折叠前检查是否会产生长于 high 的边，若是则跳过：

```
collapse_short_edges(low, high)
while 存在长度 < low 的边 e 时
    设 e = (a,b)，a 的一环邻域为 a[1],...,a[n]
    collapse_ok = true
    for i = 1 to n do
        if length(b, a[i]) > high then
            collapse_ok = false
    if collapse_ok then
        沿 e 把 a 折叠进 b
```

- **equalize_valences()**：目标价数为内部 6、边界 4；试探性翻转每条边，若四顶点价数对目标价数的偏差之和减小则保留翻转，否则翻回：

```
equalize_valences()
for 每条边 e do
    设 a,b,c,d 为 e 两侧两三角形的顶点
    deviation_pre = Σ |valence(v) - target_val(v)|  (v ∈ {a,b,c,d})
    flip(e)
    deviation_post = Σ |valence(v) - target_val(v)|
    if deviation_pre ≤ deviation_post then
        flip(e)   // 翻回
```

- **tangential_relaxation()**：先用均匀 Laplacian 权重计算平滑位置

$$
\mathbf{q} = \frac{1}{|\mathcal{N}_1(\mathbf{p})|} \sum_{\mathbf{p}_j \in \mathcal{N}_1(\mathbf{p})} \mathbf{p}_j,
$$

再把移动约束到顶点切平面以稳定后续投影：

$$
\mathbf{p}' = \mathbf{q} + \mathbf{n}\mathbf{n}^T(\mathbf{p} - \mathbf{q}).
$$

- **project_to_surface()**：把顶点映射回曲面。

**特征保持**（假设特征边/点已标记）：角点（关联多于两条或恰好一条特征边的顶点）必须保留，排除于一切拓扑与几何操作之外；特征顶点只能沿其特征边折叠；分裂特征边会生成两条新特征边与一个特征顶点；特征边永不翻转；特征顶点的切向平滑限制为沿特征线的单变量平滑。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/cc3095ff650b315145888d1741823e62259751993ed71b0f9e7418db3f6cec0b.jpg" alt="图 6.13 — CAD 模型的各向同性、特征敏感重网格化（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.13 — CAD 模型的各向同性、特征敏感重网格化（右）。

💡 **图解重点**：左图输入是典型 CAD 扫描网格，孔洞边缘与折痕处布满细长三角形；右图输出在保持圆孔、直边等特征轮廓完好的同时，全部替换为尺寸均匀的等边三角形——特征敏感规则确保锐边不被松弛"磨圆"。

</div>


通过调整平滑阶段使用的权重，还可加入额外正则项：实现均匀三角形面积分布，或高曲率区域生成更细单元的自适应重网格化。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/a72ea52de139febc6f4da92ded9f3df521ff6d827ccecb3e8f73e9faa97c662e.jpg" alt="图 6.14 — 各向同性重网格化：Max Planck 模型全分辨率（最左两幅）、均匀网格（中）、自适应网格（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.14 — 各向同性重网格化：Max Planck 模型全分辨率（最左两幅）、均匀网格（中）、自适应网格（右）。

💡 **图解重点**：红框特写对比了同一眼部区域——左图原始网格三角形大小悬殊且细长；中图均匀网格处处等大；右图自适应网格在眼睑、皱纹等高曲率处明显更密。均匀与自适应网格的总顶点数可以相近，但自适应把预算花在了刀刃上。

</div>


### 四边形主导重网格化

四边形铺砌因张量积结构而适合 B 样条拟合、仿真、纹理图集与细节调制贴图渲染，且能捕捉自然/人造几何的对称性。把三角网格自动转成四边形网格是出了名的难题：严格的拓扑条件使四边形化成为比三角化更受限、更全局的问题，还要满足边正交性、尺寸、规则性、朝向与对齐等应用相关需求。

一个有趣的"免费"各向异性来源：**增量简化**（第 7 章）——无论用二次误差度量、单边 Hausdorff 距离还是法向偏差排优先级，简化结果天然是沿主曲率方向拉伸的各向异性三角网格；但它不表达曲率线的正交结构，故通常先生成四边形网格。

四种范式：

- **Quadrangulation（点集四边形化）**：加 Steiner 点生成全凸四边形，或用圆填充生成形状良好的四边形；但对边朝向/对齐与规则性缺乏控制。
- **Conversion（转换）**：先生成三角/多边形网格再转换（成对合并三角形 + 4-8 细分，或对六边形主导网格二分后重心细分）；同样缺乏朝向控制。
- **Curve-based sampling（曲线采样）**：放置处处与方向场相切的曲线网络，最终网格顶点取曲线交点；用曲率线时输出为四边形主导（贪心追踪会产生 T 接点），也可放置最小弯曲曲线（Marinov & Kobbelt 06）。
- **Contouring（等值线提取）**：计算两个标量函数并沿合适等值线提取四边形铺砌，可得纯四边形网格（无 T 接点），与参数化技术非常接近（见第 5 章）。

本章聚焦曲线采样。

#### Alliez et al.：参数空间中的曲率线采样

算法分三阶段（流程总览见图 6.15）：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/0137921342da111c713e1b1ff02e08276b7cbc6e463c0c469b48facbc2628c74.jpg" alt="图 6.15 — 各向异性重网格化全流程：从输入三角化几何估计曲率张量场，平滑后推导脐点（彩色点）；在各向异性区域沿主方向追踪曲率线（局部密度由主曲率引导），在脐点附近（球状区域）用普通点采样；最终通过子采样与协调边插入提取网格，得到沿主曲" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.15 — 各向异性重网格化全流程：从输入三角化几何估计曲率张量场，平滑后推导脐点（彩色点）；在各向异性区域沿主方向追踪曲率线（局部密度由主曲率引导），在脐点附近（球状区域）用普通点采样；最终通过子采样与协调边插入提取网格，得到沿主曲率方向拉伸的四边形与各向同性区域的三角形。

💡 **图解重点**：上排从左到右：输入网格 → 蓝色主方向场（掌心凹陷处方向场呈涡旋状）→ 平滑后的方向场 → 红色曲率线（手指、拇指处密集，因为曲率大）→ 曲线网络。下排展示网格提取：曲线交点定顶点、直线段连边，最终得到贴合手部对称结构的四边形主导网格。

</div>


**阶段一（连续模型恢复）**：为每个顶点估计 3D 曲率张量（第 3 章），丢弃法向分量，在离散共形参数化后构建 2D 分段线性曲率张量场；用高斯核线性卷积平滑主曲率方向；同时提取张量场奇点（脐点）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/c78136c7e30e577564fc8e0e41e86b306e273cdf9ca10c83d4369f27fd30adb0.jpg" alt="图 6.16 — 主方向场的估计与平滑：初始最小曲率方向场（左，彩色点为脐点）；平滑后的最小曲率方向（中）；平滑方向场的另一视角（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.16 — 主方向场的估计与平滑：初始最小曲率方向场（左，彩色点为脐点）；平滑后的最小曲率方向（中）；平滑方向场的另一视角（右）。

💡 **图解重点**：左图掌心区域的方向场因噪声而破碎混乱；中图经高斯卷积后方向场变得光滑连贯，便于曲率线积分；粉色/绿色点标记脐点（主曲率相等的点，方向无定义），右图显示方向场在指关节等球状区域自然汇聚。

</div>


**阶段二（重采样）**：在参数空间构建曲率线网络（用折线逼近的"流线"），沿各向异性区域的主曲率方向积分；各向同性区域退回普通点采样。用户指定的逼近精度结合估计曲率决定参数空间中曲率线的局部密度。

**阶段三（网格提取）**：各向异性区域取曲率线交点为顶点，各向同性区域选取脐点子集（估计为球状）；边由各向异性区域中曲率线的直线化、各向同性区域的 Delaunay 三角化给出。输出以拉伸四边形为主，各向同性区域用三角形铺砌或生成协调凸多边形；平坦区域流线间距无穷大，除凸分解需要外不产生多边形。

图 6.17 用两组小图对比了点采样与曲线采样两种模式，图 6.18 展示了穹顶实例的完整提取过程：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/64cdc46b728cfad6d5ce3020277da2e47506fbc2fad57aa2ad5461852d755232.jpg" alt="图 6.17（上）— 点采样：各向同性点集（绿色高亮一个采样点）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（上）— 点采样：各向同性点集（绿色高亮一个采样点）。

💡 **图解重点**：主方向无意义的近各向同性区域采用普通点采样；右侧密集点簇对应曲率较大的区域，体现密度由曲率驱动。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/325f816ccd49ebce033b4d1c022160cc45c000adcbf6ae53dea3e58d4157775a.jpg" alt="图 6.17（上）— 对点集做 Delaunay 三角化得到边（绿色高亮一条边）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（上）— 对点集做 Delaunay 三角化得到边（绿色高亮一条边）。

💡 **图解重点**：各向同性区域的边直接由 Delaunay 三角化给出，保证形状良好。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/9f53012fe5f716174388a942dcfb3bc3dca283413d1ed068d2421ee0ce587fdb.jpg" alt="图 6.17（上）— 由边围成的三角面（绿色高亮一个面）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（上）— 由边围成的三角面（绿色高亮一个面）。

💡 **图解重点**：点采样路径的终点是三角形面——这解释了为什么最终输出是"四边形主导"而非纯四边形：各向同性区域必然以三角形收尾。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/70194f7fb85bca8d714868922782ef9ce76c892dbe6a6b1717726ef1c24459f0.jpg" alt="图 6.17（下）— 曲率线采样：各向异性区域上追踪的红蓝两族曲率线。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（下）— 曲率线采样：各向异性区域上追踪的红蓝两族曲率线。

💡 **图解重点**：红蓝两族线分别沿两个主方向，近似正交地交织；线的间距由局部曲率与用户精度控制——曲率大处线密。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/da3a18b46f5af20c1c190c6848ea9b52524d6b672233be5d272658e08d35d25b.jpg" alt="图 6.17（下）— 曲率线交点即新网格顶点（绿色高亮一个交点）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（下）— 曲率线交点即新网格顶点（绿色高亮一个交点）。

💡 **图解重点**：顶点位置完全由曲线网络拓扑决定，因此四边形单元的走向天然对齐主曲率方向。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/073e3f4d3997a4b25b90ef6232d9b4f3cf5446ee8b36844e6d2847403a20d9cb.jpg" alt="图 6.17（下）— 相邻交点间用直线段近似曲线（绿色高亮一条边）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（下）— 相邻交点间用直线段近似曲线（绿色高亮一条边）。

💡 **图解重点**："直线化"步骤把折线曲线链简化为直边，同时修剪悬挂的约束边，得到干净的网格边。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/f8fd0155fc0a3482a2127bafa8a8ddaeaff8d7a0e39954074c17b86dd3d09365.jpg" alt="图 6.17（下）— 由交点与边围成的四边形面（绿色高亮一个四边形）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.17（下）— 由交点与边围成的四边形面（绿色高亮一个四边形）。

💡 **图解重点**：曲线采样路径的终点是四边形面，且其两条主轴方向与曲率线一致——这是"用曲线代替点采样"获得结构对齐四边形网格的核心直觉。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/e8f97b4b5d79a4c3805f9ff40661e9a6e6d3bfb96401184b8864b5c69e336093.jpg" alt="图 6.18 — 穹顶状模型的重网格化：所有曲率线段（红/蓝）与边界边（绿）作为约束加入参数空间中稠密的 2D 约束 Delaunay 三角化（上）；简化过程修剪悬挂约束边、简化交点间的约束边链、并把脐点插入约束 Delaunay 三角化，" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.18 — 穹顶状模型的重网格化：所有曲率线段（红/蓝）与边界边（绿）作为约束加入参数空间中稠密的 2D 约束 Delaunay 三角化（上）；简化过程修剪悬挂约束边、简化交点间的约束边链、并把脐点插入约束 Delaunay 三角化，最终得到较粗的四边形主导网格（下）。

💡 **图解重点**：上排右图的参数空间特写显示约束线在脐点（粉色点）处呈放射状汇聚——脐点是方向场的奇点，必须显式插入才能正确闭合网格；下排从左到右展示了从稠密约束三角化到粗四边形主导网格的逐步简化。

</div>


**工程权衡**：Alliez et al. 把最难的计算外包给约束 Delaunay 三角化，但需全局参数化——对大模型计算昂贵，且限制输入为带单一边界环的 genus-0 流形，高亏格物体必须沿每个把手剪开。

#### Marinov & Kobbelt：3D 直接追踪与置信度外推

该变体有两点关键差异：

- **曲率线追踪与网格化全部在 3D 空间进行**，无需全局参数化，可处理任意亏格物体。
- 借助**置信度外推**，即使在缺乏可靠曲率估计的平坦区域也能生成四边形主导的各向异性网格。

具体机制：为每个面与顶点估计**置信度**（基于面各顶点主方向的一致性），用置信度把高置信区域（高曲率区）的曲率张量传播到低置信区域（平坦与噪声区域）。曲率线直接在 3D 网格上追踪：采样点位置用元组 $(f, (u,v,w))$ 标识（$f$ 为三角形索引，$u,v,w$ 为重心坐标）。推进采样点时，把当前面及其邻域**局部展平**——曲率线穿过边时用 hinge map，穿过顶点时用 polar map：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/4a66217af15feb74ba0b196c4eb4409959a0730a63dd4d9d9d8cd25933b11269.jpg" alt="图 6.20 — hinge map（左）与 polar map（右）示例。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.20 — hinge map（左）与 polar map（右）示例。

💡 **图解重点**：左图 hinge map 把跨边相邻的两个三角形像合页一样绕公共边旋转到同一平面（绿色点为边端点）；右图 polar map 把顶点的一环邻域像扇形一样展开成平面扇面（绿色点为扇心）。这两种局部展平映射使曲率线积分可以逐三角形推进而无需全局参数化。

</div>


当流线进入低置信区域时切换追踪模式：不再沿主曲率积分，而是从最后采样点沿**测地线外推**，直到重新进入高置信区域，再把线"吸附"到最相似的主曲率方向上。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch06-remeshing/7bd1b0a03b67867ddd61696bfc27c2f163826c15493f9ba38310479247c29f1a.jpg" alt="图 6.19 — 四边形主导重网格化：输入流形三角网格（左）；低置信区域中曲率线定义不良（中）；算法通过外推桥接这些区域得到结果（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 6.19 — 四边形主导重网格化：输入流形三角网格（左）；低置信区域中曲率线定义不良（中）；算法通过外推桥接这些区域得到结果（右）。

💡 **图解重点**：中图彩色斑块（红/黄低置信 vs 绿/蓝高置信）标记了曲率估计不可靠的平坦过渡区；右图显示这些区域被外推的流线"桥接"，四边形网格连续地穿过原本方向场破碎的地带——这是该方法能处理扫描模型噪声区域的关键。

</div>


**权衡对比**：Alliez et al. 依赖全局参数化 + 约束 Delaunay（限 genus-0、大模型昂贵）；Marinov et al. 无参数化、拓扑无限制，但最终网格提取可能产生非流形配置，需要后处理修复。

## 本章小结

**核心公式与判据**：

- Voronoi 区域：$V(\mathbf{p}_i) = \{\mathbf{x} : \|\mathbf{x}-\mathbf{p}_i\| \leq \|\mathbf{x}-\mathbf{p}_j\|, \forall j \neq i\}$；胞腔必为凸集。
- Delaunay 性质：空球性质（局部）、最大化最小角（全局）、字典序角度向量最大（更强全局性质）。
- CVT 质心：$\mathbf{c}_i = \frac{\int_{V_i} \mathbf{x}\rho(\mathbf{x})\mathrm{d}\mathbf{x}}{\int_{V_i} \rho(\mathbf{x})\mathrm{d}\mathbf{x}}$；能量 $E = \sum_i \int_{V_i} \rho(\mathbf{x})\|\mathbf{x}-\mathbf{p}_i\|^2 d\mathbf{x}$ 在"站点=质心且区域为 Voronoi 剖分"时最小。
- 切向松弛：$\mathbf{p}' = \mathbf{q} + \mathbf{n}\mathbf{n}^T(\mathbf{p}-\mathbf{q})$，其中 $\mathbf{q}$ 为均匀 Laplacian 平滑位置。
- 增量式阈值：$low = \frac{4}{5}\ell_{target}$，$high = \frac{4}{3}\ell_{target}$（收敛性关键）。

**三角形各向同性重网格化选型**：

| 范式 | 代表 | 优点 | 缺点 |
|---|---|---|---|
| 贪心式 | Delaunay 细化+过滤 | 终止性、角度下界、拓扑/几何保证、构造上无自交、无需参数化 | 顶点数不一定最少 |
| 变分式 | CVT + Lloyd 松弛 | 质量最好、密度可控、约束 Voronoi 保特征 | 依赖（全局/局部）参数化，畸变与切割问题 |
| 增量式 | 分裂/折叠/翻转/松弛 | 简单鲁棒、无需参数化、易加特征规则与自适应权重 | 无理论保证 |

**四边形主导重网格化选型**：

| 方法 | 参数化 | 拓扑限制 | 平坦区域 | 后处理 |
|---|---|---|---|---|
| Alliez et al. 03a | 全局共形参数化 + 约束 Delaunay | genus-0 单边界环 | 流线间距无穷大，不产生多边形 | 少 |
| Marinov & Kobbelt 04 | 无（3D 直接追踪，hinge/polar map） | 无 | 置信度外推桥接 | 可能需修非流形 |

**关键结论**：各向同性重网格化已是成熟问题，有面向大网格的鲁棒软件组件；变分/增量式质量最佳，贪心式提供形状与无自交保证（对仿真体网格生成至关重要）。后续方向包括测地 CVT（Peyré & Cohen 04）、网格上的离散 Lloyd（Valette & Chassery 04）、限制于输入曲面的拟牛顿 Lloyd（Yan et al. 09），以及用混合整数求解器计算无 T 接点参数化的四边形化（Bommes et al. 09）。

## 复习自检清单

- ☐ 能说出重网格化的形式化定义，并解释它与第 7 章简化、第 8 章修复在输入假设与目标上的区别。
- ☐ 能列举网格质量的非拓扑维度（密度、规则性、尺寸、朝向、对齐、形状），并说明各向同性与各向异性单元各自的适用场景与逼近效率差异。
- ☐ 能给出正则顶点价数的定义（三角网格内部 6/边界 4），并区分不规则、半规则、高度规则、完全规则网格及其对多分辨率分析与压缩的意义。
- ☐ 能陈述 Delaunay 三角化的空球性质与最大化最小角性质，并解释受限 Delaunay 三角化的定义及其逼近保证成立的条件。
- ☐ 能默写贪心 Delaunay 细化算法的伪代码，说明"坏面"判据 $r_f > \psi(\mathbf{c}_f)$、reach/中轴的作用，以及 $\psi \leq 0.2\rho$ 与 $C^{1,1}$ 假设对终止性的意义。
- ☐ 能推导/复述 CVT 能量函数为何在"站点=质心 + Voronoi 剖分"时最小，并描述 Lloyd 迭代的三个步骤与密度函数在参数化重网格化中的作用。
- ☐ 能解释增量式算法中 $\frac{4}{5}$/$\frac{4}{3}$ 阈值、折叠前长度检查、切向松弛滞回各自解决什么问题，以及五条特征保持规则。
- ☐ 能对比 Alliez et al. 与 Marinov & Kobbelt 两种曲率线重网格化方法在参数化依赖、拓扑限制、平坦区域处理与后处理需求上的差异，并说明 hinge map 与 polar map 的适用情形。

---

原书章节：*Polygon Mesh Processing* — **6. Remeshing**（p.97–122）
