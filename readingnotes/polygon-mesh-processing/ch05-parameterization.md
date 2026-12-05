---
title: "第 5 章 · 网格参数化"
chapter: 5
---

# 第 5 章 · 网格参数化

<div class="src-note">
本页为《Polygon Mesh Processing》<b>5. Parameterization</b>（p.75–96）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

本章解决的核心问题是：**如何为给定的三角网格曲面构造一个到二维参数域的低畸变、无自交的双射映射**——即为三维物体"贴上一套几何坐标系"。它在全书管线中处于承上启下的枢纽位置：前置依赖第 2 章的网格数据结构与第 3 章的微分几何工具（第一基本形式、各向异性椭圆、离散 Laplace-Beltrami 算子）；下游则直接支撑纹理映射、法线贴图（第 7 章保外观简化）、重网格化（第 6 章）、CAD/有限元仿真所需的参数曲面转换等大量应用。本章只讨论**圆盘拓扑（disk topology）**物体的参数化，更一般的整体参数化（global parameterization）不在范围内。

## 本章要点

- **参数化的离散本质**：对分段线性三角网格，参数化完全由每个顶点的 $(u_i, v_i)$ 坐标决定；有效性要求参数空间中任意两个三角形的交只能是公共边、公共顶点或空集（无自交、无翻转）。
- **Tutte 定理给出可证明有效的构造**：边界固定在凸多边形上 + 内部顶点坐标是其邻居的凸组合 ⟹ 映射必然无自交；由此把参数化变成一个线性方程组求解问题（Floater 方法），且矩阵为 M-矩阵，Gauss-Seidel 迭代保证收敛。
- **权重选择决定几何质量与可靠性**：均匀权重忽略几何信息、畸变大；余切权重（离散 Laplace-Beltrami）几何性好但在钝角三角形上可能出现负系数、破坏有效性保证；均值坐标权重（mean value weights）恒正，可证明生成一一映射。
- **固定边界是 Tutte 类方法的根本局限**：很难"自然地"把边界摆到凸多边形上，且非凸边界会导致高畸变；共形映射（conformal mapping）通过局部相似变换条件让边界自由演化，得到更自然的结果。
- **共形映射的代数核心**：$\mathbf{x}_v = \mathbf{n} \times \mathbf{x}_u$（两个梯度正交且等长），离散化为 LSCM 的二次能量最小化；LSCM 与 Desbrun 等人的谐波方法通过恒等式「面积 = Dirichlet 能量 − 共形能量」被证明等价。
- **ABF（基于角度的展平）以角度为未知量**，通过约束（三角形内角和 $\pi$、内顶点角和 $2\pi$、边长一致性）+ 非线性优化，在高斯曲率大的表面上比共形方法畸变分布更均衡。
- **畸变度量的三分法**：保角 $\Leftrightarrow \sigma_1 = \sigma_2$；保面积 $\Leftrightarrow \sigma_1\sigma_2 = 1$；保长（等距）$\Leftrightarrow \sigma_1 = \sigma_2 = 1$——但只有零高斯曲率的可展曲面才存在等距参数化（Gauss 绝妙定理）。
- **工程实现要点**：用顶点核（kernel）约束避免三角形翻转；用 Hoppe 渐进网格做多分辨率加速非线性优化；纹理映射场景优先选 stretch 类能量（可进一步做信号自适应）。

## 核心内容与图文精讲

### 从"表示"到"坐标系"：参数化的动机与应用

第 1 章已经指出，不同表示各有优劣：扫描得到的稠密三角网格便于采集但不便于 CAD 与仿真。参数化的意义在于给物体附加一套"几何坐标系"，从而在不同表示之间架起桥梁——例如把网格转换成分片双三次样条曲面（CAD 软件的标准表示），相当于"找回几何的方程"，一旦几何被抽象出来，再实例化到其他表示就容易了。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/bab51063ba0616759e81bec0144df9e9e17fe5ed769be4588989309f06c10da3.jpg" alt="章节题图 — 由绿色参数化四边形/三角形网格拼成的巨大数字&quot;5&quot;，直观展示&quot;网格 + 参数网格&quot;的对应关系。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：章节题图 — 由绿色参数化四边形/三角形网格拼成的巨大数字"5"，直观展示"网格 + 参数网格"的对应关系。

💡 **图解重点**：题图本身就是一个参数化的视觉隐喻：三维物体（数字 5 的曲面）与二维参数域（平面网格）之间通过一张连通的、无翻转的网格一一对应，暗示本章主题——建立 3D 到 2D 的双射。

</div>


**应用一：纹理映射。** 参数化把曲面与存储在 2D 域中的图像建立一一对应，既可以把已有图像贴到 3D 模型上，也可以直接在模型上"画"出参数空间的图像。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/711d5e6a169a3cd2c3fd6e53a8a65dc61d29934aa0a650f5f16924979425b8fc.jpg" alt="图 5.1 — 纹理映射作为参数化的典型应用（开源建模软件 Blender 中实现的 LSCM 方法）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.1 — 纹理映射作为参数化的典型应用（开源建模软件 Blender 中实现的 LSCM 方法）。

💡 **图解重点**：三联图从左到右构成完整闭环：左图是贴满彩色棋盘格的人头模型，棋盘格在额头、鼻梁等处被拉伸变形，直观暴露畸变的存在；中间是展开后的 2D 参数域（UV 布局），可以看到网格被"剥皮"成一张带孔洞的平面网，眼鼻区域网格明显被压缩聚集（粉紫色高亮区），这正是 LSCM 为保角而牺牲面积的体现；右图是最终贴回皮肤纹理的光滑人头。三图对照说明：参数化质量直接决定纹理在曲面上的视觉保真度。

</div>


**应用二：保外观简化（法线贴图）。** 把高分辨率模型的细节"烘焙"进法线贴图，再贴到大幅简化的模型上，实现实时渲染。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/28ff60b4fd47681daf3a2aca9e3156115e16503ce9d47ed2fb31eef1f4e378e6.jpg" alt="图 5.2 — 保外观简化：原始模型（左，290000 面片）被简化到 1.5%（中，3500 面片），高分辨率几何细节编码为法线贴图（右）并映射到简化模型上，从而保留原始外观。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.2 — 保外观简化：原始模型（左，290000 面片）被简化到 1.5%（中，3500 面片），高分辨率几何细节编码为法线贴图（右）并映射到简化模型上，从而保留原始外观。

💡 **图解重点**：左列人体模型标注"290000 facets"，头部特写可见清晰的皱纹与五官细节；中列标注"3500 facets"，头部特写明显"变平"、五官轮廓几乎消失——但右列那张彩虹色的法线贴图（normal map）完整保留了全部高频细节。对比说明：细节存进纹理比存进三角形紧凑得多，而纹理与简化模型之间的对应关系正是靠参数化建立的。

</div>


**应用三：表示转换（逆向工程 / 仿真）。** 参数化填补了"采集"与"CAD/有限元"之间的鸿沟。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/5a2c689898d59c85848133407528efab14302b145b04977e30103300a382ee0f.jpg" alt="图 5.3 — 在网格（左）上，参数化定义一套坐标系（中），据此把输入网格转换为参数曲面（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.3 — 在网格（左）上，参数化定义一套坐标系（中），据此把输入网格转换为参数曲面（右）。

💡 **图解重点**：图中是一个轴承支架类机械零件的三种形态：左侧是扫描得到的密集三角网格；中间是覆盖其上的粗四边形参数网格（等参线）；右侧是带红色等参曲线的参数曲面表示。两个内嵌小图展示了 2D 参数域的形状——近似六边形轮廓中带一个圆孔（对应零件上的通孔），说明参数化天然处理带边界、带孔的圆盘拓扑区域，这正是 CAD/FEA 软件所需的输入形式。

</div>


**小结**：形式上，3D 曲面的参数化就是一个把曲面与 2D 域建立一一对应的函数。它的价值在于把复杂的 3D 建模问题搬到更简单的 2D 空间中求解。

### 三角曲面的参数化：分段线性离散

对三角网格（顶点 $\mathbf{p}_1,\dots,\mathbf{p}_n$ + 三角面集 $\mathcal{F}$），自然的参数化方式是**分段线性函数**：每个三角形一片，整张参数化由每个顶点 $(x_i,y_i,z_i)$ 对应的 $(u_i,v_i)$ 完全确定。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/6d1668385c92003a5604bb180e4ef6c6a8c827259d8496c0954d7af0980960d1.jpg" alt="图 5.4 — 3D 空间中的参数化三角曲面（左）与 $(u,v)$ 参数空间中的对应（右）。参数化作为分段线性函数，由每个顶点 $(x_i,y_i,z_i)$ 处的坐标 $(u_i,v_i)$ 决定。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.4 — 3D 空间中的参数化三角曲面（左）与 $(u,v)$ 参数空间中的对应（右）。参数化作为分段线性函数，由每个顶点 $(x_i,y_i,z_i)$ 处的坐标 $(u_i,v_i)$ 决定。

💡 **图解重点**：左图是 $\mathbb{R}^3$ 中的人头网格，其中一个三角形标注了三个顶点 $(x_i,y_i,z_i)$、$(x_j,y_j,z_j)$、$(x_k,y_k,z_k)$；右图是 $\mathbb{R}^2$ 参数域 $\Omega$ 中同一张网格的展开，对应三角形标注 $(u_i,v_i)$、$(u_j,v_j)$、$(u_k,v_k)$。注意右图眼鼻处网格被极度压缩、轮廓处被拉开——同一组三角形在两个空间中的形状差异就是"畸变"的直观来源。

</div>


给定参数域中的点 $(u,v)$，若它落在参数三角形 $[(u_i,v_i),(u_j,v_j),(u_k,v_k)]$ 内，则映射为

$$
\mathbf{x}(u, v) = \alpha \mathbf{p}_i + \beta \mathbf{p}_j + \gamma \mathbf{p}_k,
$$

其中 $(\alpha,\beta,\gamma)$ 是 $(u,v)$ 在该参数三角形中的重心坐标。

**一个关键的约定问题**：微分几何（第 3 章）中通常研究"已知的参数化" $\Omega \to \mathcal{S}$；而本章中 3D 曲面是已知的、参数化是待求的，因此更自然的视角是研究其逆函数 $\mathcal{S} \to \Omega$（从已知到未知）。这个"方向互换"在第 5.5 节的畸变分析中会产生实质影响（$\sigma$ 取倒数），是阅读文献时最常见的混淆源之一。

**有效性的判据**：求出的 $(u_i,v_i)$ 必须使参数空间中的像不自交——任意两个三角形的交只能是公共边、公共顶点或空集。以下各节讨论的就是如何分配这些 $(u,v)$。

### 重心坐标映射：Tutte 定理与 Floater 方法

Tutte 的重心坐标映射定理 [Tutte 60]（源自图论）：

> 给定一个同胚于圆盘的三角化曲面，若边界顶点的 $(u,v)$ 坐标落在一个**凸多边形**上，且**内部**顶点的坐标是其邻居的**凸组合**，则这些坐标构成一个有效参数化（无自交）。

把顶点编号使得 $\{1,\dots,n_{\text{int}}\}$ 为内部顶点、其余为边界顶点，凸组合条件写成

$$
\forall i \in \{1, \ldots, n_{\text{int}}\}: \quad -a_{i, i} \binom{u_i}{v_i} = \sum_{j \neq i} a_{i, j} \binom{u_j}{v_j},
$$

其中系数满足 Tutte 条件（式 5.1）：

$$
\left\{ \begin{array}{l} a_{i, j} > 0 \quad \text{若 } v_i \text{ 与 } v_j \text{ 由一条边相连}, \\ a_{i, i} = -\sum_{j \neq i} a_{i, j}, \\ a_{i, j} = 0 \quad \text{其他情况}. \end{array} \right.
$$

**算法流程（Floater [Floater 97]）**：① 把边界顶点固定在一个凸多边形上；② 对内部顶点解线性系统 $\mathbf{A}\mathbf{u} = \bar{\mathbf{u}}$ 与 $\mathbf{A}\mathbf{v} = \bar{\mathbf{v}}$（各 $n_{\text{int}}$ 维），右端项由边界上的已知坐标加权求和得到：

$$
\forall i \in \{1, \ldots, n_{\text{int}}\}: \quad \left\{ \begin{array}{l} \sum_{j=1}^{n_{\text{int}}} a_{i, j} u_j = \bar{u}_i = -\sum_{j=n_{\text{int}}+1}^{n} a_{i, j} u_j, \\ \sum_{j=1}^{n_{\text{int}}} a_{i, j} v_j = \bar{v}_i = -\sum_{j=n_{\text{int}}+1}^{n} a_{i, j} v_j. \end{array} \right.
$$

求解器选型：大网格用附录中的稀疏迭代法或稀疏直接法；5K 顶点以下可直接用 Gauss-Seidel——即不断把每个内部顶点移到邻居的（加权）重心：

```
parameterize_Tutte_Floater()
while 仍需迭代
    for i = 1 to n_int
        (u_i, v_i) ← (1/a_{i,i}) · Σ_{j≠i} a_{i,j} (u_j, v_j)
```

迭代在更新量小于阈值或达到最大次数后停止。由于矩阵 $\mathbf{A}$ 是 **M-矩阵**，Gauss-Seidel 迭代保证收敛到解。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/20370660b8ded7915736a0be641a1365cc0539d918adb40cca00467ea6bfe9c8.jpg" alt="图 5.5 — Floater 方法的参数化：曲面边界的参数坐标被固定在凸多边形上，内部坐标通过求解线性系统得到。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.5 — Floater 方法的参数化：曲面边界的参数坐标被固定在凸多边形上，内部坐标通过求解线性系统得到。

💡 **图解重点**：左图是人头网格上的四边形参数网格；右图显示整个网格被"压"进一个正方形内——边界顶点被钉在正方形的边框上（四角与边上均有黑点标记），内部网格线随之光滑地变形，在眼、鼻、嘴周围形成密集的网格聚集。可以看到：无论曲面形状多复杂，输出边界永远是那个凸正方形，这正是该方法"边界受约束"的直观体现。

</div>


**最朴素的权重选择**是 $a_{i,j} = 1$（相邻）、$a_{i,i} = -|\mathcal{N}_i|$（负一度数），即简单重心平均。它完全忽略边长、角度等几何信息，会引入必须避免的畸变——这引出了下一节的加权方案。

### 权重设计 I：离散 Laplacian 与余切权重

Laplace 算子度量函数的不规则性（线性函数的 Laplacian 为零），因此**最小化 $u$、$v$ 的 Laplacian 等价于得到光滑的参数坐标、即低畸变的参数化**。曲面上的推广即 Laplace-Beltrami 算子；第 3 章式 (3.11) 给出的离散余切形式为

$$
a_{i, j} = \frac{1}{2 A_i}\left(\cot \alpha_{i, j} + \cot \beta_{i, j}\right), \qquad a_{i, i} = -\sum_{j \neq i} a_{i, j},
$$

其中 $\alpha_{i,j}, \beta_{i,j}$ 是顶点 $v_i$ 的邻居 $v_j$ 在共享两个三角形中的对角，$A_i$ 是 $v_i$ 的 Voronoi 面积。该矩阵的非零模式与网格连通性一致且满足行和为零，可直接用作 Floater 权重 [Eck et al. 95]。

**陷阱**：网格含钝角时余切权重可能变负，违反 Tutte 定理前提，有效性不再保证。补救办法：细分消除钝角 [Rivara 84]，或改用均值坐标权重。

### 权重设计 II：均值坐标权重（恒正保证）

[Floater 03] 基于均值定理（而非余切权重所基于的 Stokes 定理）定义：

$$
a_{i, j} = \frac{1}{\|\mathbf{x}_i - \mathbf{x}_j\|}\left(\tan\left(\frac{\delta_{i,j}}{2}\right) + \tan\left(\frac{\gamma_{i,j}}{2}\right)\right), \qquad a_{i,i} = -\sum_{j \neq i} a_{i,j},
$$

其中 $\delta_{i,j}, \gamma_{i,j}$ 是边 $x_i x_j$ 两侧相邻边与 $x_i x_j$ 的夹角。**均值权重恒为正**，因此可证明生成一一映射——Tutte 定理 + 均值权重给出了圆盘拓扑曲面上"可证明正确"的参数化构造。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/beded2f95f18d8a8082d865e2815528530721d40e0af4c7ff4378b58108d4965.jpg" alt="图 5.6 — 离散余切 Laplacian（左）与均值坐标（右）所使用的角度与面积。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.6 — 离散余切 Laplacian（左）与均值坐标（右）所使用的角度与面积。

💡 **图解重点**：左图中心顶点 $\mathbf{x}_i$ 的 one-ring 内，蓝色多边形是其 Voronoi 面积 $A_i$；对角 $\alpha_{i,j}$ 与 $\beta_{i,j}$ 分别标在邻居 $\mathbf{x}_j$ 处共享三角形的两端——余切权重就是这两个角的余切之和除以 $2A_i$。右图没有 Voronoi 区域，取而代之的是以 $\mathbf{x}_i$ 为顶点、边 $x_i x_j$ 为中心线的两个夹角 $\gamma_{i,j}$ 与 $\delta_{i,j}$（分布在边的两侧），均值权重取这两个半角正切之和再除以边长。两图对照揭示了两种权重的几何来源差异：一个基于对角与面积（曲率离散化），一个基于局部边方向（纯局部量，故恒正）。

</div>


### 固定边界的困境与自由边界

Tutte + 均值权重虽然"可证明正确"，但**必须把边界钉在凸多边形上**，这带来两个问题：(1) 很难找到"自然的"边界固定方式；(2) 对边界形状远非凸的曲面，强行拉直边界会产生高畸变。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/825f0c5443b5a53162052d691b9479de11c14bcd5cf7ece35672c05309843053.jpg" alt="图 5.7 — 用 Seamster 算法 [Shefer and Hart 02] 切割使网格同胚于圆盘（左下）；把边界固定到正方形上的 Tutte-Floater 参数化（中）；自由边界参数化 [Shefer and de Sturle" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.7 — 用 Seamster 算法 [Shefer and Hart 02] 切割使网格同胚于圆盘（左下）；把边界固定到正方形上的 Tutte-Floater 参数化（中）；自由边界参数化 [Shefer and de Sturler 01]（右）。

💡 **图解重点**：上排是给奶牛模型贴棋盘格：中图（Tutte-Floater，边界钉在正方形上）的棋盘格在腿部、乳房等凸起处被严重挤压变形；右图（自由边界）的棋盘格明显更均匀。下排左图是切割后的奶牛网格（Seamster 自动切出缝合线使其成为圆盘）；中图是压进正方形内的参数化，网格在方形四角大量堆积；右图的参数域轮廓**保持了奶牛的整体形状**（腿、头、尾自然伸展）——这正是"自由边界"方法更符合使用者直觉的证据：参数域的形状由曲面几何自己决定，而不是被人为的凸多边形绑架。

</div>


### 共形映射：局部相似变换

共形映射与复分析形式体系相关，其"共形性条件"具有足够的刚性，能给出良好的外推能力并自动计算自然边界。用第 3.2.2 节的语言：**共形参数化的各向异性椭圆处处退化为圆**。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/3daf914b7d74bef7064fd43df5412eb66de68053040ccecba895b4c3a0728ba5.jpg" alt="图 5.8 — 共形参数化把小圆映射为小圆，即局部上是相似变换。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.8 — 共形参数化把小圆映射为小圆，即局部上是相似变换。

💡 **图解重点**：左图是 2D 参数域 $\Omega$ 中人脸轮廓上的一个小圆，圆内画出两个正交向量；右图是 3D 人脸曲面 $\mathcal{S}$，对应位置的小圆被映射到切平面上，张成向量 $\mathbf{x}_u$ 与 $\mathbf{x}_v$——两者依然**正交且等长**（只是整体缩放/旋转）。这就是共形性的画面本质：无穷小邻域内只发生旋转 + 缩放（相似变换），角度完全保留。

</div>


共形条件的等价写法：$\mathbf{x}_u \perp \mathbf{x}_v$ 且 $\|\mathbf{x}_u\| = \|\mathbf{x}_v\|$，即

$$
\mathbf{x}_v = \mathbf{n} \times \mathbf{x}_u,
$$

其中 $\mathbf{n}$ 是法向。一个优美的性质：**共形映射的逆函数也是共形的**（逆的 Jacobian 矩阵是原 Jacobian 的逆，而相似变换的逆仍是相似变换）。

### 三角形内的梯度：局部 (X, Y) 基

要把共形性移植到分段线性网格上，需要三角形内的梯度表达。这里再次强调本章的视角：3D 曲面已知、参数化待求，因此研究的是逆函数——把三角形上的点 $(X,Y)$ 映到参数点 $(u,v)$。给每个三角形配一个正交基 $(\mathbf{X}, \mathbf{Y})$（可取顶点 $\mathbf{x}_i$ 为原点）：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/977fcc21630fef3f8abca64056f8978ba914e3b0d1e9ecce5ee75fa33fe44db5.jpg" alt="图 5.9 — 三角形内的局部 X、Y 基。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.9 — 三角形内的局部 X、Y 基。

💡 **图解重点**：图中三角形顶点为 $\mathbf{x}_i, \mathbf{x}_j, \mathbf{x}_k$，法向 $\mathbf{n}$ 垂直于三角形平面；右侧公式给出构造：$\mathbf{X} = (\mathbf{x}_j - \mathbf{x}_i)/\|\mathbf{x}_j - \mathbf{x}_i\|$（沿边 $\mathbf{x}_i\mathbf{x}_j$ 方向），$\mathbf{n} = \mathbf{X} \times (\mathbf{x}_k - \mathbf{x}_i)$ 归一化，$\mathbf{Y} = \mathbf{n} \times \mathbf{X}$。这套局部坐标系把"曲面内的微分运算"化归为平面内的标准运算，是 LSCM 推导的起点。

</div>


在此基下，梯度为

$$
\nabla u = \left[ \begin{array}{c} \partial u/\partial X \\ \partial u/\partial Y \end{array} \right] = \underbrace{\frac{1}{2 A_T} \left[ \begin{array}{ccc} Y_j - Y_k & Y_k - Y_i & Y_i - Y_j \\ X_k - X_j & X_i - X_k & X_j - X_i \end{array} \right]}_{= \mathbf{M}_T} \left( \begin{array}{c} u_i \\ u_j \\ u_k \end{array} \right),
$$

其中 $\mathbf{M}_T$ 在三角形内为常数，$A_T$ 为三角形面积。注意这些梯度与第 3.3 节的梯度**不同但强相关**：$\nabla u$ 与 iso-$u$ 线**正交**（而非相切），模长是第 3.3 节结果的倒数。由于共形映射的逆仍共形，共形条件可写为

$$
\nabla v = \mathbf{n} \times \nabla u.
$$

### LSCM：最小二乘共形映射

[Lévy et al. 02] 的 LSCM 直接从梯度的几何关系出发。在局部基 $(X,Y)$ 下，共形性写成

$$
\nabla v = (\nabla u)^{\perp} = \left[ \begin{array}{cc} 0 & -1 \\ 1 & 0 \end{array} \right] \nabla u,
$$

其中 $(\cdot)^\perp$ 表示绕 $\mathbf{n}$ 逆时针旋转 90°。代入式 (5.3)，每个三角形给出方程

$$
\mathbf{M}_T \left( \begin{array}{c} v_i \\ v_j \\ v_k \end{array} \right) - \left[ \begin{array}{cc} 0 & -1 \\ 1 & 0 \end{array} \right] \mathbf{M}_T \left( \begin{array}{c} u_i \\ u_j \\ u_k \end{array} \right) = \binom{0}{0}.
$$

连续情形下 Riemann 定理保证任意曲面存在共形参数化；但**分段线性函数只能对可展曲面精确共形**。对一般曲面，LSCM 最小化"非共形性"的**共形能量**：

$$
E_{\text{LSCM}} = \sum_{T=(i,j,k)} A_T \left\| \mathbf{M}_T \left( \begin{array}{c} v_i \\ v_j \\ v_k \end{array} \right) - \left[ \begin{array}{cc} 0 & -1 \\ 1 & 0 \end{array} \right] \mathbf{M}_T \left( \begin{array}{c} u_i \\ u_j \\ u_k \end{array} \right) \right\|^2.
$$

这是一个二次能量，最小化即解线性最小二乘系统。注意 $E_{\text{LSCM}}$ 对参数空间的任意平移和旋转不变，因此**极小元不唯一**——必须至少固定两个顶点的 $(u,v)$ 坐标才能得到良定义的优化问题。

### 共形映射与谐波映射：LSCM 与 Desbrun 方法的等价性

（本节初读可跳过，但它是理解文献谱系的关键。）刻画共形映射的 **Cauchy-Riemann 方程**：

$$
\frac{\partial v}{\partial x} = -\frac{\partial u}{\partial y}, \qquad \frac{\partial v}{\partial y} = \frac{\partial u}{\partial x}.
$$

它们刻画了可微复函数（解析函数），而解析函数任意阶可微——再对 Cauchy-Riemann 方程求一次导即得 $\Delta u = 0$、$\Delta v = 0$：**共形映射的实部与虚部是两个调和函数**。这从理论上解释了为什么可以用离散 Laplacian 来构造 Floater 权重，也是 Desbrun 等人 [Desbrun et al. 02] 与 LSCM 等价的方法论基础：他们计算两个调和函数（Dirichlet 能量最小化）同时让边界自由演化，在边界上施加保证共形性的约束，引入 $u$、$v$ 坐标的耦合项。

更深层的联系来自 **Plateau 问题**（给定闭曲线，求面积最小的张成曲面）：Douglas、Rado、Courant 用 Dirichlet 能量（梯度范数平方的积分）替代面积以方便处理；Pinkall 和 Polthier 给出了离散化方案。面积、Dirichlet 能量与共形能量之间满足恒等式：

$$
\underbrace{\int_{\Omega} \sqrt{\det(\mathbf{I})}\, \mathrm{d}A}_{\text{曲面面积}} = \underbrace{\frac{1}{2} \int_{\Omega} \|\mathbf{x}_u\|^2 + \|\mathbf{x}_v\|^2\, \mathrm{d}A}_{\text{Dirichlet 能量}} - \underbrace{\frac{1}{2} \int_{\Omega} \left\| \mathbf{x}_v - (\mathbf{x}_u)^{\perp} \right\|^2 \mathrm{d}A}_{\text{共形能量}},
$$

其中 $\mathbf{I}$ 是第一基本形式（展开被积项即可证明）。由于两能量之差是（常数）曲面面积：**LSCM 最小化共形能量，Desbrun 方法最小化 Dirichlet 能量，二者等价**。此外 [Zayer et al. 05c] 提供了另一种"释放边界"的分步线性方案。这些基于导数与几何关系的方法统称**解析方法**——实现简单（二次型最小化），因此在学术界与工业界被广泛采用。

### 几何方法：ABF（基于角度的展平）

解析方法有个隐患：只需钉住两个顶点，当输入曲面**高斯曲率较大**时，畸变分布可能严重失衡、与用户预期相悖。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/7ead8e9672c606054cf5d0182b664e8aee8a592d52195aefd652945beefb539e.jpg" alt="图 5.10 — 对高斯曲率大的曲面，共形方法可能产生与用户预期大相径庭的高畸变结果（左）；ABF 方法及其变体更好地平衡畸变、给出更好的结果（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.10 — 对高斯曲率大的曲面，共形方法可能产生与用户预期大相径庭的高畸变结果（左）；ABF 方法及其变体更好地平衡畸变、给出更好的结果（右）。

💡 **图解重点**：左图的参数化中，网格几乎全部坍缩堆积在奶牛颈部一小块区域，身体其余部分被拉伸成稀疏长条——这是"钉两个顶点 + 保角"在高曲率区域（脖颈）过度集中畸变的典型失败案例。右图（ABF）的参数域轮廓自然展开成奶牛形状，四条腿、头、尾各得其所，红蓝等参曲线在身体上分布均匀——说明以角度为变量的方法能把畸变"摊平"到整个曲面而非局部爆发。

</div>


**ABF 的核心观察**：2D 参数空间是一张三角剖分，由所有三角形的内角唯一确定（模参数空间中的相似变换）。于是把未知量从 $(u_i, v_i)$ 换成角度 $\alpha_k^T$（三角形 $T$ 在顶点 $i$ 处的角），能量定义为相对角度偏差：

$$
E_{\mathrm{ABF}}(\pmb{\alpha}) = \sum_{T \in \mathcal{F}} \sum_{k=1}^{3} \left(\frac{\alpha_k^T - \beta_k^T}{\beta_k^T}\right)^2,
$$

其中 $\beta_k^T$ 是 3D 网格上测得的"最优"角度。为保证 2D 角度构成合法三角剖分，需施加三组约束（用 Lagrange 乘子并入优化）：

- **三角形内角和**：$\forall T \in \mathcal{F}: \alpha_1^T + \alpha_2^T + \alpha_3^T = \pi$；
- **内顶点角和**（平面配置）：$\forall v \in \mathcal{V}_{\text{int}}: \sum_{(T,k) \in v^*} \alpha_k^T = 2\pi$；
- **重构约束**（保证边长与绕顶点角度自洽）：$\forall v \in \mathcal{V}_{\text{int}}: \prod_{(T,k) \in v^*} \sin \alpha_{k \oplus 1}^T = \prod_{(T,k) \in v^*} \sin \alpha_{k \ominus 1}^T$，其中 $k \oplus 1$、$k \ominus 1$ 是三角形中下一个/上一个角。直观理解：$\sin\alpha_{k\oplus1}^T \cdot \sin\alpha_{k\ominus1}^T$ 对应绕顶点 $k$ 的相邻两边长度比之积；若两侧不匹配，"绕顶点走一圈"就回不到起点。

求解：Shefer 与 de Sturler 用 Newton 法求约束二次问题的 Lagrange 稳定点；[Shefer et al. 05] 改进了数值求解；Zayer 等人 [Zayer et al. 07] 提出线性化近似，对偶形式化为最小范数问题——只需解**一个线性系统**即可加速。

### 基于畸变分析的方法：度量性质

纹理映射应用要求显式地最小化畸变。第 3.2.2 与 5.4.1 节的畸变分析形式体系正好刻画"存储在纹理中的信号被贴到曲面上时会如何变形"。再次提醒文献中的**方向约定陷阱**：一半方法研究 $\mathcal{S} \to \Omega$（因为 $(u,v)$ 未知，从已知到未知更自然）；另一半沿用经典微分几何教材 [do Carmo 76] 的约定，研究 $\Omega \to \mathcal{S}$。

对 $\Omega \to \mathcal{S}$ 映射，三类基本畸变用第一基本形式 $\mathbf{I}(\mathbf{u})$ 的奇异值刻画：

- **保角（conformal）**：切向量夹角保留 $\Leftrightarrow \mathbf{I}(\mathbf{u}) = \eta(\mathbf{u})\,\mathrm{Id} \Leftrightarrow \sigma_1 = \sigma_2$。小圆映射为小圆（半径可变）。
- **保面积（equiareal）**：映射块面积 $\int_U \sqrt{\det(\mathbf{I})}\,\mathrm{d}A$ 不变 $\Leftrightarrow \det\mathbf{I} = 1 \Leftrightarrow \sigma_1 \sigma_2 = 1$。小圆映射为等面积的椭圆。
- **保长（isometric）**：既保角又保面积 $\Leftrightarrow \mathbf{I} = \mathrm{Id} \Leftrightarrow \sigma_1 = \sigma_2 = 1$。小圆映射为等半径小圆。

**关键限制**：只有**可展曲面**（处处零高斯曲率，由 Gauss 绝妙定理——高斯曲率只依赖第一基本形式——推出）才存在等距参数化。因此实际方法都在"保角"与"保面积"之间做权衡。

本节余下部分统一采用 $\mathcal{S} \to \Omega$ 约定，$\mathbf{J}_T, \mathbf{I}_T, \sigma_1, \sigma_2$ 均相对该方向定义（与第 3 章方向相反），且度量性质在每个三角形内为常数。

### 分段线性曲面的度量性质

由式 (5.3) 的梯度可得 Jacobian（在每个三角形内为常数）：

$$
\mathbf{J}_T = \left[ \begin{array}{cc} \partial u/\partial X & \partial v/\partial X \\ \partial u/\partial Y & \partial v/\partial Y \end{array} \right] = \left[ \begin{array}{c} \mathbf{u}_X, \mathbf{u}_Y \end{array} \right],
$$

进而第一基本形式

$$
\mathbf{I}_T = \mathbf{J}_T^T \mathbf{J}_T = \left[ \begin{array}{cc} E & F \\ F & G \end{array} \right] = \left[ \begin{array}{cc} \mathbf{u}_X^T \mathbf{u}_X & \mathbf{u}_X^T \mathbf{u}_Y \\ \mathbf{u}_X^T \mathbf{u}_Y & \mathbf{u}_Y^T \mathbf{u}_Y \end{array} \right],
$$

各向异性椭圆两轴长：

$$
\sigma_1 = \sqrt{1/2(E+G) + \sqrt{(E-G)^2 + 4F^2}}, \qquad \sigma_2 = \sqrt{1/2(E+G) - \sqrt{(E-G)^2 + 4F^2}}.
$$

两个工程要点：

- **防翻转的核约束**：一些方法把每个顶点 $\mathbf{p}$ 约束在由其邻居 $\mathbf{q}_i$ 构成的多边形的**核（kernel）**内，以避免三角形翻转。
- **多分辨率加速**：畸变分析的目标函数基于 $\mathbf{I}$ 的特征值，高度非线性、难以高效最小化。常用技巧是基于 Hoppe 渐进网格 [Hoppe 96] 的多分辨率表示：先优化简化版本，再逐步引入新顶点并迭代精化。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/a0ee82e8c5605130f633689580f335fd12eb50ce3a83a0cb63a37526fb881452.jpg" alt="图 5.11 — 为避免三角形翻转，每个顶点 p 被约束在由邻居 $\mathbf{q}_i$ 定义的多边形的核内（左）；多边形的核（橙色）由其各边支撑线（虚线）所定义半平面的交集构成（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.11 — 为避免三角形翻转，每个顶点 p 被约束在由邻居 $\mathbf{q}_i$ 定义的多边形的核内（左）；多边形的核（橙色）由其各边支撑线（虚线）所定义半平面的交集构成（右）。

💡 **图解重点**：左图中心顶点 $\mathbf{p}$ 被八个邻居 $\mathbf{q}_1 \dots \mathbf{q}_8$ 包围；右图把这八个邻居连成星形多边形，橙色区域即"核"——从核内任何一点看多边形的所有边都在同一侧（半平面交）。把 $\mathbf{p}$ 限制在核内移动，就保证它不会越过任何一条邻居边，从而参数三角形不会翻转。这是非线性优化中保证映射有效性的经典几何手段（核的计算可用 Sutherland-Hodgman 凹多边形裁剪算法，用多边形裁剪自身实现）。

</div>


### Green-Lagrange 变形张量与 MIPS

**Green-Lagrange 张量** [Maillot et al. 93]：最早一批最小化畸变的方法之一，来自力学中材料变形的度量。若 $\mathbf{I} = \mathrm{Id}$ 则局部等距；一般情形定义 $\mathbf{L} = \mathbf{I} - \mathrm{Id}$ 度量参数化的"非等距性"。但最小化 $\mathbf{L}$ 的矩阵范数极其困难——函数高度非线性、局部极小极多。

**MIPS（Most Isometric Parameterization of Surfaces）** [Hormann and Greiner 00]：**第一个能计算自然边界**的方法。理想目标是各向异性椭圆轴长之比，即 Jacobian 的 2-范数：

$$
E_2(\mathbf{J}_T) = \|\mathbf{J}_T\|_2 \, \|\mathbf{J}_T^{-1}\|_2 = \sigma_1 / \sigma_2.
$$

由于 2-范数难以数值处理，改用 Frobenius 范数（奇异值平方和的平方根）：

$$
E_{\mathrm{MIPS}}(\mathbf{J}_T) = \|\mathbf{J}_T\|_F \, \|\mathbf{J}_T^{-1}\|_F = \frac{\mathrm{trace}(\mathbf{I}_T)}{\det(\mathbf{J}_T)}.
$$

约分后表达式非常简洁。物理解读：这是**单位参数面积上的 Dirichlet 能量**——$\mathrm{trace}(\mathbf{I}_T)$ 是 Dirichlet 能量，$\det(\mathbf{J}_T)$ 是 3D 面积与参数面积的比。[Degener et al. 03] 对这一高度非线性能量给出了更高效的求解器实现。

### 面向信号的参数化：Stretch 能量

Sander 等人 [Sander et al. 01] 从纹理映射出发，研究"存储在参数空间的信号经参数化贴到曲面上时如何畸变"。注意他们采用 $\Omega \to \mathcal{S}$ 约定——与本章约定衔接只需把 $\sigma_1$ 换成 $1/\sigma_2$（$\sigma_2$ 换成 $1/\sigma_1$）。

刻画纹理畸变的基本量是**拉伸（stretch）**：给定参数空间中一点与一个方向，分析纹理沿该方向的变形率——这正是第 3.2.2 节方向导数的概念。对三角形 $T$ 定义所有方向上的平均拉伸：

$$
E_{\mathrm{stretch}}(T) = \sqrt{\left((1/\sigma_1)^2 + (1/\sigma_2)^2\right)/2},
$$

按面积加权聚合为全局能量：

$$
E_{\mathrm{stretch}}(\mathcal{S}) = \sqrt{\frac{\sum_T A_T\, E_{\mathrm{stretch}}(T)}{\sum_T A_T}}.
$$

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch05-parameterization/b971f9482ed26bd6aa21c69b66acf1d2de7144eb8b57a215ea3c84c0d3233edd.jpg" alt="图 5.12 — stretch $L_2$ 最小化的一些结果（参数化模型由 Pedro Sander 和 Alla Shefer 提供）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 5.12 — stretch $L_2$ 最小化的一些结果（参数化模型由 Pedro Sander 和 Alla Shefer 提供）。

💡 **图解重点**：三组"上棋盘格模型 + 下彩虹色参数域"的配对（奶牛 ×2、骆驼 ×1）。彩虹色编码拉伸/畸变大小，可以观察到：参数域轮廓完整保留了动物的展开形状（腿、颈、尾自然伸出），而色彩分布相当均匀——没有像 LSCM 那样在局部出现极端色块，说明 stretch $L_2$ 能量把最大拉伸控制得较好。棋盘格在模型上的分布也印证了这一点：格子大小在躯干与四肢间过渡平缓。该形式体系特别适合纹理映射，因为它最小化的正是造成视觉伪影的那类畸变；进一步修改还可把纹理内容本身纳入优化，得到**信号自适应参数化** [Sander et al. 02]。

</div>


### 方法谱系总结

| 方法 | 边界处理 | 核心能量/原理 | 求解性质 | 有效性保证 |
|---|---|---|---|---|
| Tutte-Floater（均匀权重） | 固定于凸多边形 | 凸组合（重心平均） | 线性；GS 迭代收敛（M-矩阵） | 可证明无自交 |
| 余切权重 | 固定于凸多边形 | 离散 Laplace-Beltrami | 线性 | 钝角三角形可能失效 |
| 均值坐标权重 | 固定于凸多边形 | 均值定理，权重恒正 | 线性 | 可证明一一映射 |
| LSCM | 自由（钉 2 点） | 共形能量（二次） | 线性最小二乘 | 无翻转保证；极值不唯一 |
| Desbrun et al. | 自由 | Dirichlet 能量 + 边界共形约束 | 线性 | 与 LSCM 等价 |
| ABF | 自由 | 相对角度偏差 + 三组约束 | 非线性（Newton）/线性化对偶 | 核约束防翻转 |
| MIPS | 自由（自然边界） | $\mathrm{trace}(\mathbf{I}_T)/\det(\mathbf{J}_T)$ | 非线性 | 首个自然边界方法 |
| Stretch $L_2$ | 自由 | 平均拉伸（面向纹理） | 非线性 | 可信号自适应 |

## 本章小结

本章沿"**固定边界 → 自由边界（共形）→ 畸变优化**"的脉络展开：

1. **离散表示**：参数化 = 顶点坐标集 $\{(u_i, v_i)\}$ + 分段线性插值 $\mathbf{x}(u,v) = \alpha\mathbf{p}_i + \beta\mathbf{p}_j + \gamma\mathbf{p}_k$；有效性 = 参数域中三角形互不重叠。
2. **Tutte-Floater**：边界钉凸多边形 + 内部凸组合 ⟹ 必然有效；解 $\mathbf{A}\mathbf{u} = \bar{\mathbf{u}}$、$\mathbf{A}\mathbf{v} = \bar{\mathbf{v}}$；权重三选一（均匀/余切/均值），均值权重恒正最稳妥。
3. **共形性**：$\mathbf{x}_v = \mathbf{n} \times \mathbf{x}_u$，局部相似变换；离散化为 LSCM 二次能量 $E_{\text{LSCM}} = \sum_T A_T \|\mathbf{M}_T \mathbf{v} - (\mathbf{M}_T \mathbf{u})^\perp\|^2$，需钉 2 点定规范；与 Desbrun 谐波法通过「面积 = Dirichlet − 共形能量」等价。
4. **ABF**：以角度为未知量，$E_{\mathrm{ABF}} = \sum_T \sum_k ((\alpha_k^T - \beta_k^T)/\beta_k^T)^2$，配内角和、顶点角和、正弦乘积三组约束，畸变分布更均衡。
5. **畸变度量**：保角 $\sigma_1 = \sigma_2$、保面积 $\sigma_1\sigma_2 = 1$、等距 $\sigma_1 = \sigma_2 = 1$（仅可展曲面可达）；$\mathbf{I}_T = \mathbf{J}_T^T\mathbf{J}_T$，$\sigma_{1,2}$ 由 $E, F, G$ 显式给出。
6. **优化技巧**：核约束防翻转；渐进网格多分辨率加速；纹理应用选 stretch 能量并可信号自适应。
7. **边界**：本章限于圆盘拓扑；全局参数化见 [Gu and Yau 03/04, Ray et al. 06, Tong et al. 06] 等；开源实现见 CGAL、OpenMesh、OpenNL、Graphiten、Meshlab。

## 复习自检清单

- ☐ 能陈述 Tutte 重心坐标映射定理的两个条件，并解释为什么"边界凸多边形 + 内部凸组合"能保证参数化无自交。
- ☐ 能写出 Floater 方法的线性系统（式 5.2），说明右端项如何由边界坐标构造，并解释为什么 M-矩阵性质保证 Gauss-Seidel 收敛。
- ☐ 能比较均匀、余切、均值坐标三种权重 $a_{i,j}$ 的公式与优劣，特别是说明余切权重在钝角三角形上为何失效、均值权重为何恒正。
- ☐ 能推导（或复述）共形条件 $\nabla v = (\nabla u)^\perp$ 在三角形局部基下的离散形式，写出 LSCM 能量并解释为什么必须至少固定两个顶点。
- ☐ 能用恒等式「面积 = Dirichlet 能量 − 共形能量」说明 LSCM 与 Desbrun 谐波方法的等价性，并解释 Cauchy-Riemann 方程与共形/调和的关系。
- ☐ 能列出 ABF 方法的三组约束（内角和 $\pi$、内顶点角和 $2\pi$、正弦乘积一致性）并解释第三组约束的几何含义（绕顶点一周回到起点）。
- ☐ 能由 $\mathbf{I}_T = \mathbf{J}_T^T \mathbf{J}_T$ 的 $E, F, G$ 写出 $\sigma_1, \sigma_2$，并用它们区分保角、保面积、等距三种畸变类型；能解释为什么等距参数化只对可展曲面存在。
- ☐ 能说明核（kernel）约束如何防止三角形翻转，以及为什么非线性畸变优化常配合 Hoppe 渐进网格做多分辨率加速。

---

原书章节：*Polygon Mesh Processing* — **5. Parameterization**（p.75–96）
