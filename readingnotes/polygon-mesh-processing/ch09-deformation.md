---
title: "第 9 章 · 网格变形"
chapter: 9
---

# 第 9 章 · 网格变形

<div class="src-note">
本页为《Polygon Mesh Processing》<b>9. Deformation</b>（p.163–192）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

本章是《Polygon Mesh Processing》中交互式形状编辑的压轴章节，解决的核心问题是：给定三角网格曲面 $\mathcal{S}$，如何根据用户指定的少量约束（手柄区域的位移 $\bar{\mathbf{d}}_i$ 与固定区域 $\mathcal{F}$），为其余所有自由顶点计算出符合直觉、物理合理的位移场 $\mathbf{d}$。它建立在全书多个前置章节之上——离散微分算子（第 3 章的余切 Laplace-Beltrami 算子）、平滑与光顺（第 4 章的多尺度分解基础）、以及模型修复与重网格化（第 6、8 章，用于处理影响变形鲁棒性的网格缺陷）——同时其"最小化二次能量 → 求解稀疏线性系统"的范式直接依赖附录 A 的线性求解器。本章把变形方法系统分为**基于表面的变形**（变换传播、壳模型、多尺度分解、微分坐标）与**空间变形**（FFD、Cage、RBF）两大类，并统一揭示其线性化本质及在大旋转/大平移下的失效模式，为读者建立"选方法"的工程判断力。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/e37ec4ac7ea16979baf1d98445ff4250a5e1f94097ba4770dff0ae074b28b1c1.jpg" alt="图 9.0 — 第 9 章的章节题图：一个被&quot;变形&quot;得歪扭扭曲的绿色数字 9，顶部还插着一根红色操纵杆。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.0 — 第 9 章的章节题图：一个被"变形"得歪扭扭曲的绿色数字 9，顶部还插着一根红色操纵杆。

💡 **图解重点**：这个被拉伸、扭转、局部隆起的数字 9 正是本章主题的视觉隐喻——用户通过"操纵杆"（手柄约束）拖拽网格，整个形状像软壳一样连续变形。它直观预告了本章的核心对象：一个由稀疏用户控制驱动、在整张网格上平滑传播的位移函数。

</div>


## 本章要点

- 变形在数学上完全由位移函数 $\mathbf{d}$ 描述：$\mathcal{S}' = \{\mathbf{p} + \mathbf{d}(\mathbf{p}) \mid \mathbf{p} \in \mathcal{S}\}$；离散网格上 $\mathbf{d}$ 分片线性，只需存储顶点位移向量。
- 所有本章方法本质上都是**线性方法**：最小化二次型变形能量，归结为求解稀疏线性系统（可高效交互求解），但线性化在大旋转/大平移下会产生反直觉伪影。
- 基于表面的方法（$\mathbf{d}: \mathcal{S} \to \mathbb{R}^3$）控制粒度细、逐顶点可约束，但鲁棒性与效率强烈依赖网格复杂度与三角形质量；空间变形（$\mathbf{d}: \mathbb{R}^3 \to \mathbb{R}^3$）与网格解耦，对退化三角形、非流形、海量网格都更鲁棒。
- 壳模型能量（拉伸 + 弯曲，式 9.4）经线性化后得到双调和 PDE $-k_s\Delta\mathbf{d} + k_b\Delta^2\mathbf{d} = \mathbf{0}$，产生 $C^1$ 连续变形，是 CAD 类小变形场景的首选。
- 多尺度变形通过"分解—编辑—重建"三个算子实现细节保持；细节编码方式（位移向量 → 法向位移 → 位移体积/变形迁移）在保真度与计算成本之间逐级权衡。
- 微分坐标编辑（梯度/拉普拉斯）与壳模型在数学上等价（$\Delta^2\mathbf{p}' = \Delta\delta$ 等价于 $\Delta^2\mathbf{d} = \mathbf{0}$），差别在于如何建模局部旋转；梯度法解 Poisson 系统（$C^0$ 连续、擅长旋转），拉普拉斯法解双调和系统（$C^1$ 连续、隐式优化旋转）。
- 空间变形中：FFD/Cage 的最小二乘-最小范数解不保证光顺性；RBF（如 $\varphi(r) = r^3$ 的三谐波核）把光顺能量"内建"于核函数中，可处理非流形、多连通分量的复杂模型（如 300 万三角形汽车）。
- 选型指南：小变形 + 高光顺要求 → 线性壳模型；角色动画的大旋转 → 微分坐标方法；大平移 + 大旋转并存 → 所有线性方法都吃力，需非线性方法（PriMo、ARAP 等）或将大变形拆成小步序列。

## 核心内容与图文精讲

### 变形的数学表述：位移函数与约束

给定曲面 $\mathcal{S}$ 到目标曲面 $\mathcal{S}'$ 的变形由位移函数 $\mathbf{d}$ 定义：

$$
\mathcal{S}' := \{\mathbf{p} + \mathbf{d}(\mathbf{p}) \mid \mathbf{p} \in \mathcal{S}\}.
$$

对离散三角网格，$\mathbf{d}$ 是分片线性的，完全由顶点位移 $\mathbf{d}_i = \mathbf{d}(\mathbf{p}_i)$ 决定。用户通过两类约束控制变形：手柄区域 $\mathcal{H}$ 上指定位移 $\mathbf{d}(\mathbf{p}_i) = \bar{\mathbf{d}}_i$，固定区域 $\mathcal{F}$ 上 $\mathbf{d}(\mathbf{p}_i) = \mathbf{0}$。核心问题即：如何为剩余的自由区域 $\mathcal{R} = \mathcal{S} \setminus (\mathcal{H} \cup \mathcal{F})$ 确定位移，使结果符合用户预期。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/c9761d45b9e994cba009ff39d0921d0886651014886201c0f2e23bc8d4997154.jpg" alt="图 9.1 — 位移函数将曲面 $\mathcal{S}$ 变形为 $\mathcal{S}&#x27;$：用户移动黄色手柄区域 $\mathcal{H}$、保持灰色固定区域 $\mathcal{F}$ 不动，蓝色无约束区域 $\mathcal{R}" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.1 — 位移函数将曲面 $\mathcal{S}$ 变形为 $\mathcal{S}'$：用户移动黄色手柄区域 $\mathcal{H}$、保持灰色固定区域 $\mathcal{F}$ 不动，蓝色无约束区域 $\mathcal{R}$ 应以直观、物理合理的方式变形。

💡 **图解重点**：左图是一块平坦的蓝色网格，灰色边缘为 $\mathcal{F}$，中央黄色小圆片为 $\mathcal{H}$，红色操纵杆指示拖拽方向；中间箭头标注映射 $\mathbf{p} \mapsto \mathbf{p} + \mathbf{d}(\mathbf{p})$；右图显示拖拽后 $\mathcal{H}$ 被拉成尖锥状隆起，变形以光滑的锥形波向外扩散，而灰色边界纹丝不动。这张图确立了全章的"三区"问题设定，后续所有方法都是在回答"蓝色区域 $\mathcal{R}$ 里的位移如何插值"。

</div>


本章方法分为两大类：

- **基于表面的变形**（9.1–9.4 节）：$\mathbf{d}: \mathcal{S} \to \mathbb{R}^3$ 定义在原曲面上，通过网格计算求得。优点是可逐顶点约束、控制精细；缺点是鲁棒性与效率受网格复杂度和三角形质量影响。
- **空间变形**（9.5–9.6 节）：$\mathbf{d}: \mathbb{R}^3 \to \mathbb{R}^3$ 扭曲整个嵌入空间，隐式变形嵌入其中的曲面。不依赖网格计算，对网格质量不敏感。

所有方法均为线性技术（求解线性系统以最小化二次能量），其局限在 9.7 节讨论，非线性方法在 9.8 节简述。

### 9.1 变换传播：标量场混合

最直观的做法是构造一个标量混合场 $s: \mathcal{S} \to [0,1]$（手柄处为 1、固定区为 0、支撑区内平滑过渡），用它对用户的刚体变换 $\mathbf{T}$ 进行衰减混合：

$$
\mathbf{p}_i' = s(\mathbf{p}_i)\,\mathbf{T}(\mathbf{p}_i) + (1 - s(\mathbf{p}_i))\,\mathbf{p}_i.
$$

标量场有两种典型构造方式。其一是**距离比**（式 9.1）：

$$
s(\mathbf{p}) = \frac{\mathrm{dist}_{\mathcal{F}}(\mathbf{p})}{\mathrm{dist}_{\mathcal{F}}(\mathbf{p}) + \mathrm{dist}_{\mathcal{H}}(\mathbf{p})},
$$

距离可取曲面测地距离（效果更好但计算复杂）或空间欧氏距离（更快）。其二是**调和场**（式 9.2）：求解 $\Delta s = 0$，配 Dirichlet 约束 $s=1$（$\mathcal{H}$ 上）、$s=0$（$\mathcal{F}$ 上）。调和场保证光滑，距离场可能有 $C^1$ 不连续；两者都可再套一个传递函数 $t: [0,1] \to [0,1]$ 调整混合曲线。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/37d18cba2a32ee84aaea89458fda4453be1e2df1d352288b449e6e49e0c7896d.jpg" alt="图 9.2（左）— 在球面上指定蓝色的变形支撑区域 $\mathcal{R}$ 与绿色的手柄区域 $\mathcal{H}$。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.2（左）— 在球面上指定蓝色的变形支撑区域 $\mathcal{R}$ 与绿色的手柄区域 $\mathcal{H}$。

💡 **图解重点**：注意支撑区域 $\mathcal{R}$ 的边界呈明显的**阶梯状锯齿**——这是网格离散化的直接后果。这提示我们：任何基于网格距离/拉普拉斯的标量场，其光滑性都受限于网格分辨率，边界处的不自然是离散方法的固有特征。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/e04160f5cbd755d3281655a0bff93809c4189e390ecc8d81bae2208e2c51d3a8.jpg" alt="图 9.2（中）— 构造出的光滑标量场的等值线（黑色），其中红色为 $\frac{1}{2}$ 等值线；场值在手柄处为 1、支撑区外为 0。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.2（中）— 构造出的光滑标量场的等值线（黑色），其中红色为 $\frac{1}{2}$ 等值线；场值在手柄处为 1、支撑区外为 0。

💡 **图解重点**：等值线以绿色手柄为中心呈同心圆状向外扩散，间距大致均匀，说明标量场从 1 到 0 单调平滑过渡。红色半值等值线是视觉上判断"变形影响范围中点"的实用参考。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/05461430f0975c19230a65aadd46c01657c16474e334d79469dca754c13f3167.jpg" alt="图 9.2（右）— 用该标量场在手柄处传播并衰减变换后的结果：球顶被拉成锥形隆起。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.2（右）— 用该标量场在手柄处传播并衰减变换后的结果：球顶被拉成锥形隆起。

💡 **图解重点**：变形严格按标量场等值线同心衰减，形成规则的"洋葱式"锥形。这正是变换传播的特征——形状完全由混合权重决定，与材料力学无关；等值线间距直接决定了隆起的坡度。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/1146aaa57789792c9391dd0d57c79751bfd38a4f4e46cb244881b7af3fa6be42.jpg" alt="图 9.3（左）— 球面上的闭合多边形手柄区域（绿色虚线框）被整体提起。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.3（左）— 球面上的闭合多边形手柄区域（绿色虚线框）被整体提起。

💡 **图解重点**：关键在于手柄是**闭合多边形**——它的内部顶点也属于 $\mathcal{H}$，将被整体平移。这为下一图揭示的问题埋下伏笔：多边形内部本应保持平坦，但基于距离的传播会错误地"拉扯"内部。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/a176ef679101684b91214d82492de522b4f30a0742f902d82299d4bec25b8a97.jpg" alt="图 9.3（中）— 基于测地距离传播该平移的结果：手柄多边形内部出现了一个凹陷（dent）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.3（中）— 基于测地距离传播该平移的结果：手柄多边形内部出现了一个凹陷（dent）。

💡 **图解重点**：仔细看绿色虚线框内部——它不是平坦地被抬起，而是**中央塌陷成一个坑**。原因是测地距离场在手柄内部以多边形中心为"源"重新计算，中心点距 $\mathcal{F}$ 与 $\mathcal{H}$ 的距离关系与边缘不同，导致混合权重错乱。这是变换传播方法"距离驱动而非物理驱动"缺陷的典型暴露。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/1b61f087f6e466fde6dde1c97559661ea3d9d16577edb9c33fb3621000681a22.jpg" alt="图 9.3（右）— 通过最小化物理启发的变形能量得到的结果：手柄多边形整体被平滑提起，内部保持平坦。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.3（右）— 通过最小化物理启发的变形能量得到的结果：手柄多边形整体被平滑提起，内部保持平坦。

💡 **图解重点**：同一约束下，能量最小化方法给出的形状符合直觉——多边形像一块被手指托起的薄壳，内部刚性跟随、边界平滑弯曲。对比中图的凹陷，可以清晰看到"物理能量插值"优于"距离混合"的地方，这直接引出下一节的壳模型。

</div>


### 9.2 基于壳的变形：拉伸 + 弯曲能量

把曲面想象成一层物理薄壳（皮肤/薄板），变形能量同时惩罚拉伸与弯曲。用第一、第二基本形式的差可写出弹性薄壳能量（式 9.3）：

$$
E(\mathcal{S}') = \iint_\Omega k_s \left\| \mathbf{I}'(u,v) - \mathbf{I}(u,v) \right\|_F^2 + k_b \left\| \mathbf{II}'(u,v) - \mathbf{II}(u,v) \right\|_F^2 \,\mathrm{d}u\,\mathrm{d}v,
$$

其中 $k_s, k_b$ 分别是抗拉伸与抗弯曲刚度。该非线性能量对交互应用太贵，因此用位移函数的偏导数替代基本形式之差，得到线性化的薄壳能量（式 9.4）：

$$
E(\mathbf{d}) = \iint_\Omega k_s\left(\|\mathbf{d}_u\|^2 + \|\mathbf{d}_v\|^2\right) + k_b\left(\|\mathbf{d}_{uu}\|^2 + 2\|\mathbf{d}_{uv}\|^2 + \|\mathbf{d}_{vv}\|^2\right)\,\mathrm{d}u\,\mathrm{d}v.
$$

注意这与第 4.3 章的膜能量/薄板能量几乎相同，只是把位置 $\mathbf{p}$ 换成了位移 $\mathbf{d}$——即最小化**面积变化量**与**曲率变化量**。变分得 Euler-Lagrange 方程：

$$
-k_s \Delta \mathbf{d} + k_b \Delta^2 \mathbf{d} = \mathbf{0},
$$

离散时把 $\Delta$ 换成余切 Laplacian（式 3.11），双 Laplacian 递归定义为 Laplacian 的 Laplacian：

$$
\Delta^2 \mathbf{d}_i := \frac{1}{2A_i} \sum_{v_j \in \mathcal{N}_1(v_i)} (\cot\alpha_{i,j} + \cot\beta_{i,j})\,(\Delta\mathbf{d}_j - \Delta\mathbf{d}_i).
$$

配上约束（式 9.6）后形成线性系统（式 9.7）：

$$
\left[-k_s \mathbf{L} + k_b \mathbf{L}^2\right] \mathbf{x} = \mathbf{b},
$$

其中 $\mathbf{x}, \mathbf{b}$ 是 $n \times 3$ 矩阵，需对 $x, y, z$ 三个坐标各解一次（多右端项问题）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/65beb53c922e9b39e3f82e1d191f475e2cc0d44da217408fc400a2cc3a3012d2.jpg" alt="图 9.4 — 平面上固定灰色区域 $\mathcal{F}$、提起黄色手柄 $\mathcal{H}$，在蓝色区域 $\mathcal{R}$ 内最小化式 (9.4) 的壳能量。左：纯拉伸（$k_s=1, k_b=0$）；中：纯弯曲（$k" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.4 — 平面上固定灰色区域 $\mathcal{F}$、提起黄色手柄 $\mathcal{H}$，在蓝色区域 $\mathcal{R}$ 内最小化式 (9.4) 的壳能量。左：纯拉伸（$k_s=1, k_b=0$）；中：纯弯曲（$k_s=0, k_b=1$）；右：加权组合（$k_s=1, k_b=10$）。

💡 **图解重点**：三张对比图差异显著——纯拉伸（左）形成陡峭的锥形，变形集中在手柄附近、过渡急促；纯弯曲（中）形成宽缓的钟形隆起，曲率变化被平滑分摊；组合（右）介于两者之间但更饱满。这直观展示了 $k_s/k_b$ 比值就是"变形软硬"的旋钮：$k_b$ 越大，变形越像柔性薄板而非橡皮膜。

</div>


工程要点：

- 该方法产生 $C^1$ 连续变形；离散网格上 $C^1$ 约束仅由 $\mathcal{F} \cup \mathcal{H}$ 的**前两圈**固定/手柄顶点决定，其余约束顶点不影响解，可从系统中剔除。
- 每次用户拖拽手柄只改变右端项 $\mathbf{b}$，可用附录中针对多右端项的求解器；若限制手柄为仿射变换，还可预计算变形基函数，每帧只需评估基函数而无需重新求解。
- 相比变换传播，代价是每帧解线性系统，但配合合适求解器仍可交互；换来的是物理上直觉得多的结果。

### 9.3 多尺度变形：分解—编辑—重建

线性化的壳能量无法正确处理精细几何细节的**局部旋转**——这是本质上的非线性行为。多尺度技术的思路：用第 4 章的平滑/光顺把曲面分解为低频基曲面 $\mathcal{B}$（全局形状）与高频细节 $\mathcal{D} = \mathcal{S} \ominus \mathcal{B}$，只变形 $\mathcal{B}$，再把细节加回去：$\mathcal{S}' = \mathcal{B}' \oplus \mathcal{D}$。可推广到多级层次 $\mathcal{S} = \mathcal{S}_0, \mathcal{S}_1, \ldots, \mathcal{S}_k = \mathcal{B}$，各级细节 $\mathcal{D}_{i+1} = \mathcal{S}_i \ominus \mathcal{S}_{i+1}$ 依次重建。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/0c4f9d5deda843bd14456418abebce37392c67d8cb14dd95cb763f932e61df03.jpg" alt="图 9.5 — 提起带尖刺平面的右侧条带 $\mathcal{H}$：纯线性化变形无法实现细节的局部旋转；基于法向位移的多尺度方法能正确旋转细节但也使其扭曲（最左排尖刺可见）；最右为非线性技术的更精确结果。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.5 — 提起带尖刺平面的右侧条带 $\mathcal{H}$：纯线性化变形无法实现细节的局部旋转；基于法向位移的多尺度方法能正确旋转细节但也使其扭曲（最左排尖刺可见）；最右为非线性技术的更精确结果。

💡 **图解重点**：四联图从左到右：原始尖刺平面 → 线性壳变形（尖刺仍竖直朝上，没有随曲面倾斜，显得"漂浮"）→ 法向位移多尺度（尖刺正确倾斜了，但最左一列尖刺明显被压扁/拉长变形）→ 非线性方法（尖刺既倾斜又保持形状）。这张图是全章的"问题总览图"：它同时展示了线性方法的失效、多尺度的补救及其残留缺陷、以及非线性方法的天花板。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/f51c22f333d602d92a8d32b589941dd344a3e72aceb212c7b8febe9ee710c880.jpg" alt="图 9.6 — 正弦波的多尺度变形：频率分解得到虚线所示的低频分量（左）；把该低频线弯成弧形再把高频加回去，得到期望的整体形状变形（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.6 — 正弦波的多尺度变形：频率分解得到虚线所示的低频分量（左）；把该低频线弯成弧形再把高频加回去，得到期望的整体形状变形（右）。

💡 **图解重点**：左图实线是高频正弦叠加在虚线低频基线上；右图中虚线基线被弯成大弧，实线波形"骑"在弧线上整体旋转倾斜。这是"低频管全局、高频管细节"这一多尺度哲学最简洁的 2D 演示。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/6d461b48c991e227c9dfdb8945e18011b601fe7330107c6a582bd19b6aff20d7.jpg" alt="图 9.7 — 通用多尺度编辑框架的三个算子：分解算子（分离低/高频）、编辑算子（变形低频分量）、重建算子（把细节加回修改后的基曲面）。框架下半部分隐藏在多尺度内核中，设计者只看到顶行的多尺度编辑。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.7 — 通用多尺度编辑框架的三个算子：分解算子（分离低/高频）、编辑算子（变形低频分量）、重建算子（把细节加回修改后的基曲面）。框架下半部分隐藏在多尺度内核中，设计者只看到顶行的多尺度编辑。

💡 **图解重点**：图中人脸模型 $\mathcal{S}$（蓝色，橙色区域为约束）经"分解"（$\ominus$ 符号）得到光滑无皱纹的基曲面 $\mathcal{B}$，被剥离的皱纹存入"Geometric Details"框 $\mathcal{D}$；$\mathcal{B}$ 经"变形"成皱眉的 $\mathcal{B}'$；再经"重建"（$\oplus$）把皱纹加回，得到顶行右侧带完整皮肤细节的皱眉表情 $\mathcal{S}'$。这个流程图是多尺度编辑管线的标准范式，也说明细节表示 $\mathcal{D}$ 的设计（下三小节）才是各方法的分水岭。

</div>


#### 9.3.1 位移向量表示

最直接的细节表示是逐顶点位移向量 $\mathbf{h}_i = \mathbf{p}_i - \mathbf{b}_i$（要求 $\mathcal{S}$ 与 $\mathcal{B}$ 连通性相同）。关键技巧是**在局部坐标系中编码**：用法向 $\mathbf{n}_i$ 与两个切向 $\mathbf{t}_{i,1}, \mathbf{t}_{i,2}$ 分解（式 9.8）：

$$
\mathbf{h}_i = \alpha_i \mathbf{n}_i + \beta_i \mathbf{t}_{i,1} + \gamma_i \mathbf{t}_{i,2},
$$

基曲面变形时局部标架随之旋转，细节按 $\mathbf{p}_i' = \mathbf{b}_i' + \alpha_i \mathbf{n}_i' + \beta_i \mathbf{t}_{i,1}' + \gamma_i \mathbf{t}_{i,2}'$ 重建。切向的选取是启发式的（如取入射边在切平面上的投影）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/207551d0ab4fc5cca72f9ee9788849fc8c108cf5bfbf4820a095c51f27e5f660.jpg" alt="图 9.8 — 位移若相对全局坐标系表示则得不到期望结果（左）；相对随基曲面 $\mathcal{B}$ 局部切平面旋转的局部标架存储细节，才得到几何直觉的解（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.8 — 位移若相对全局坐标系表示则得不到期望结果（左）；相对随基曲面 $\mathcal{B}$ 局部切平面旋转的局部标架存储细节，才得到几何直觉的解（右）。

💡 **图解重点**：左右两图对比同一弯曲弧线：左图中细节波形相对世界坐标"冻结"，弧线两端（曲率最大处）的尖刺被严重压扁甚至倒伏；右图中尖刺随局部切平面一起旋转，波形沿整条弧线保持均匀。结论：细节必须"骑"在局部标架上，才能在大弯曲下保持形状。

</div>


#### 9.3.2 法向位移

长位移向量在大弯曲下不稳定，因此希望位移尽量短——即把 $\mathbf{p}_i$ 连到它在 $\mathcal{B}$ 上的**最近点**而非对应顶点，且位移垂直于 $\mathcal{B}$：

$$
\mathbf{p}_i = \mathbf{b}_i + h_i \cdot \mathbf{n}_i, \quad h_i \in \mathbb{R}.
$$

由于逐顶点位移一般不平行于法向，需要重采样。若从 $\mathcal{B}$ 顶点沿法向射线求与 $\mathcal{S}$ 的交点，会重采样细节曲面并引入混叠；更好的做法（Kobbelt et al. 99b）是对每个 $\mathbf{p}_i \in \mathcal{S}$ 用**局部 Newton 迭代**在 $\mathcal{B}$ 上找基点 $\mathbf{b}_i$，使 $(\mathbf{p}_i - \mathbf{b}_i) \parallel \mathbf{n}_i$。$\mathbf{b}_i$ 是三角形 $(\mathbf{a},\mathbf{b},\mathbf{c})$ 内的任意点，用重心坐标 $\mathbf{b}_i = \alpha\mathbf{a} + \beta\mathbf{b} + \gamma\mathbf{c}$ 表示，法向按 Phong 风格重心插值：

$$
\mathbf{n}_i = \frac{\alpha\mathbf{n_a} + \beta\mathbf{n_b} + \gamma\mathbf{n_c}}{\|\alpha\mathbf{n_a} + \beta\mathbf{n_b} + \gamma\mathbf{n_c}\|},
$$

Newton 迭代求 $f(\alpha,\beta,\gamma) = (\mathbf{p}_i - \mathbf{b}_i) \times \mathbf{n}_i$ 的根；从最近三角形出发，重心坐标变负时跳到相邻三角形。变形后按

$$
\mathbf{p}_i' = (\alpha\mathbf{a}' + \beta\mathbf{b}' + \gamma\mathbf{c}') + h_i \cdot \frac{\alpha\mathbf{n_a}' + \beta\mathbf{n_b}' + \gamma\mathbf{n_c}'}{\|\alpha\mathbf{n_a}' + \beta\mathbf{n_b}' + \gamma\mathbf{n_c}'\|}
$$

重建。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/7f95569a3950d80f567108501498dd9c715fad9087fd2f92d8327cf4f7b0f268.jpg" alt="图 9.9 — 上：原始曲面 $\mathcal{S}$（橙色）分解为低频基曲面 $\mathcal{B}$（黄色）与高频法向位移 $\mathcal{D}$（右上）；下：基曲面变形为 $\mathcal{B}&#x27;$ 时法向随之旋转，位移曲面" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.9 — 上：原始曲面 $\mathcal{S}$（橙色）分解为低频基曲面 $\mathcal{B}$（黄色）与高频法向位移 $\mathcal{D}$（右上）；下：基曲面变形为 $\mathcal{B}'$ 时法向随之旋转，位移曲面 $\mathcal{S}' = \mathcal{B}' \oplus \mathcal{D}$ 给出期望结果。

💡 **图解重点**：右侧两个红框放大图是精髓——上框中黑色箭头从黄色基曲面**垂直**指向橙色细节曲面上的圆点（法向位移）；下框中基曲面弯曲后，箭头随插值法向一起**倾斜**，但长度 $h_i$ 不变，圆点仍精确落在变形后的细节位置。这展示了法向位移的两个优势：位移短、无需启发式切向；且 $\mathbf{b}_i$ 是任意曲面点，$\mathcal{S}$ 与 $\mathcal{B}$ 的连通性可以不同——甚至可以对基曲面重网格化以提高数值鲁棒性。书中还指出，图 9.7 的例子中一般位移平均比法向位移长约 9 倍。

</div>


#### 9.3.3 高级技术：位移体积与变形迁移

法向位移的根本问题是**相邻位移向量互不耦合**：强弯曲时相邻法向的夹角增大/减小，细节被拉伸/压缩；极端情况下（$B'$ 的曲率大于位移长度 $h_i$）相邻法向相交，曲面局部自交。

- **位移体积**（Botsch and Kobbelt 03）：每个三角形 $(\mathbf{p}_i,\mathbf{p}_j,\mathbf{p}_k)$ 与其在 $\mathcal{B}$ 上的对应点构成三棱柱，以棱柱**体积**为细节系数并在变形中保持不变。局部体积保持带来更自然的结果且避免自交，但重建不再是线性过程，计算成本更高。
- **变形迁移**（Sumner and Popović 04 的方法，Botsch et al. 06c 用于多尺度）：把基曲面变形 $B \mapsto B'$ 迁移到细节曲面 $\mathcal{S}$ 上，只需解一个稀疏线性 Poisson 系统。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/3f7d007d3cad7ba6ae654e451c327b213f1cc6d940e800d46f4d9f964bf022ea.jpg" alt="图 9.10 — 弯曲带尖刺的平面时：法向位移（左）扭曲几何细节、几乎导致自交；位移体积（中）与变形迁移（右）取得更自然的结果。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.10 — 弯曲带尖刺的平面时：法向位移（左）扭曲几何细节、几乎导致自交；位移体积（中）与变形迁移（右）取得更自然的结果。

💡 **图解重点**：左图中凹面内侧的尖刺明显被**压扁汇聚**，几近互相穿透——这是"曲率 > 位移长度导致法向相交"的直观演示；中、右两图的尖刺则保持了各自的体积感和间距，锥体饱满不塌陷。三图构成细节编码的保真度阶梯：法向位移（快但会挤）→ 位移体积（保体积、较贵）≈ 变形迁移（质量接近位移体积、只需 Poisson 求解）。

</div>


### 9.4 微分坐标编辑

多尺度方法需要显式构建层次，对几何/拓扑复杂的模型较繁琐。另一类方法直接修改**微分表面属性**（梯度或 Laplacian），再重建匹配目标微分坐标的曲面。

#### 9.4.1 基于梯度的变形

对分片线性的坐标函数 $\mathbf{p}: \mathcal{S} \to \mathbb{R}^3$，每个三角形 $T$ 内有常数 Jacobian 矩阵 $\mathbf{J}_T = \nabla\mathbf{p}|_T \in \mathbb{R}^{3\times 3}$（三行分别是 $x,y,z$ 坐标的梯度，按式 3.9 计算）。用局部变换矩阵修改目标梯度：

$$
\mathbf{J}_T' = \mathbf{M}_T \mathbf{J}_T,
$$

然后求新顶点位置使变形后网格的梯度最接近 $\mathbf{J}_T'$。连续情形即最小化 $E(f) = \iint_\Omega \|\nabla f - \mathbf{g}\|^2$，Euler-Lagrange 方程为 $\Delta f = \operatorname{div}\mathbf{g}$（式 9.9），离散化得 Poisson 系统（式 9.10）：

$$
\mathbf{L} \cdot (\mathbf{p}_1', \ldots, \mathbf{p}_n')^T = (\operatorname{div}\mathbf{J}'(v_1), \ldots, \operatorname{div}\mathbf{J}'(v_n))^T,
$$

对三个坐标各解一次，并施加 $\mathcal{H} \cup \mathcal{F}$ 上的约束保证非奇异。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/876e9fa231048c75d12717993cc75db2530fa2adc8cab7b32f360fa8e4770efb.jpg" alt="图 9.11 — 用梯度编辑把圆柱弯 $90°$（左）。把手柄的阻尼局部旋转传播到各三角形（及其梯度 $\mathbf{J}_T$）会撕裂网格（中），但求解 Poisson 系统 (9.10) 能重新连接它们并得到期望结果（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.11 — 用梯度编辑把圆柱弯 $90°$（左）。把手柄的阻尼局部旋转传播到各三角形（及其梯度 $\mathbf{J}_T$）会撕裂网格（中），但求解 Poisson 系统 (9.10) 能重新连接它们并得到期望结果（右）。

💡 **图解重点**：中间图是理解该方法的钥匙——每个三角形被独立旋转后**互相脱开**，圆柱变成一堆悬浮的碎片（法向朝向也乱了）；右图通过解 Poisson 系统把这些碎片"缝合"回连续曲面，弯出光滑的 90° 弯管。直觉：先允许网格碎裂以表达目标局部旋转，再用最小二乘重建把碎片焊回去。

</div>


与壳模型对比：梯度法只需解 Poisson 系统，比双调和系统更稀疏、稍快；但只保证变形区域边界处 $C^0$ 连续（壳模型是 $C^1$）。

#### 9.4.2 基于 Laplacian 的变形

设置类似，但操作逐顶点 Laplacian：计算初始 $\delta_i = \Delta(\mathbf{p}_i)$，修改为 $\delta_i' = \mathbf{M}_i \delta_i$，再求匹配的目标坐标。连续问题 $\min \iint \|\Delta\mathbf{p}' - \delta'\|^2$ 给出 $\Delta^2 \mathbf{p}' = \Delta\delta'$，离散为双调和系统 $\mathbf{L}^2 \mathbf{p}' = \Delta\delta'$，同样对三个坐标求解并加约束。原始文献用均匀 Laplacian，但实验表明余切 Laplacian 对不规则网格效果更好。

**与壳模型的等价性**（重要结论）：若忽略局部变换、直接用原始 Laplacian 求解 $\Delta^2\mathbf{p}' = \Delta\delta$ 并施加约束，代入恒等式 $\mathbf{p}' = \mathbf{p} + \mathbf{d}$ 与 $\delta = \Delta\mathbf{p}$，可得 $\Delta^2\mathbf{d} = \mathbf{0}$——正是壳模型（$k_s = 0$ 时）的 Euler-Lagrange 方程。因此两类方法在数学骨架上等价，差别仅在于**如何建模几何细节的局部旋转**（多尺度 vs. Laplacian 局部变换）；且 Laplacian 编辑给出 $C^1$ 连续变形。

#### 9.4.3 局部变换的构造

**变形梯度传播**：用户给出手柄仿射变换 $\mathbf{T}(\mathbf{x}) = \mathbf{M}\mathbf{x} + \mathbf{t}$，其梯度 $\mathbf{M}$ 含旋转与缩放/剪切。由于旋转与缩放需不同方式插值，先用**极分解**分离：对 SVD $\mathbf{M} = \mathbf{U}\pmb{\Sigma}\mathbf{U}^T$，取

$$
\mathbf{R} = \mathbf{U}\mathbf{V}^T, \qquad \mathbf{S} = \mathbf{V}\pmb{\Sigma}\mathbf{V}^T, \qquad \mathbf{R}\mathbf{S} = \mathbf{M},
$$

再用标量场 $s_i$ 分别插值：

$$
\mathbf{M}_i = \mathrm{slerp}(\mathbf{R}, \mathrm{Id}, s_i) \cdot ((1-s_i)\mathbf{S} + s_i\,\mathrm{Id}),
$$

其中 slerp 是四元数球面插值；面的变换用三顶点混合均值 $s_T = (s_i+s_j+s_k)/3$。该方法对旋转非常有效（见图 9.11），但**对平移不敏感**——给 $\mathbf{T}$ 加平移 $\mathbf{t}$ 不改变 $\mathbf{M}$，对含大平移的变形会给出反直觉结果。

**隐式优化**（Sorkine et al. 04）：同时优化新顶点位置与局部旋转，最小化

$$
E(\mathbf{p}') = \sum_{i=1}^n A_i \left\| \mathbf{M}_i \delta_i - \Delta\mathbf{p}_i' \right\|^2,
$$

其中 $\mathbf{M}_i$ 依赖 $\mathbf{p}'$。为避免非线性优化，把 $\mathbf{M}_i$ 限制为**线性化相似变换**（反对称矩阵形式）：

$$
\mathbf{M}_i = \begin{bmatrix} s_i & -h_{i,z} & h_{i,y} \\ h_{i,z} & s_i & -h_{i,x} \\ -h_{i,y} & h_{i,x} & s_i \end{bmatrix},
$$

通过约束 $\mathbf{M}_i(\mathbf{p}_i - \mathbf{p}_j) = \mathbf{p}_i' - \mathbf{p}_j'$（对所有一邻域顶点）把 $(s_i, \mathbf{h}_i)$ 表为 $\mathbf{p}'$ 的线性组合，代回后成为线性最小二乘问题。代价：线性化旋转在大变形下产生伪影（见 9.7）。

### 9.5 自由变形（FFD）：空间变形

基于表面的方法计算量与鲁棒性都受制于网格：退化三角形使余切权重（式 3.11）无定义、系统奇异；缝隙/非流形使局部邻域不一致；超复杂网格的系统规模不可解。空间变形绕开这一切：用三变量函数 $\mathbf{d}: \mathbb{R}^3 \to \mathbb{R}^3$ 扭曲环境空间，隐式变形嵌入对象，且不依赖特定曲面表示（可同样用于点模型）。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/ffd3ba41b28a592cdfd8d1740fa2039f408e0e242021c0085cd8fcbfa1a46b91.jpg" alt="图 9.12 — 空间变形扭曲对象周围的嵌入空间，从而隐式变形对象本身。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.12 — 空间变形扭曲对象周围的嵌入空间，从而隐式变形对象本身。

💡 **图解重点**：左图是一个规整的长方体晶格（8 个黑色控制点）包裹着人头模型；右图中晶格被扭曲变形（边变成曲线、控制点移位），人头的面部/头部形状**跟随**晶格一起变形。关键直觉：用户始终只操作空间中少数控制点，从不直接接触网格——这就是"空间变形"与"表面变形"的本质分野。

</div>


#### 9.5.1 基于格点的 FFD

经典 FFD（Sederberg and Parry 86）用三变量张量积 B 样条表示空间位移（式 9.12）：

$$
\mathbf{d}(u,v,w) = \sum_i \sum_j \sum_k \delta\mathbf{c}_{ijk}\, N_i(u) N_j(v) N_k(w),
$$

线性索引化后写为 $\mathbf{d}(\mathbf{u}) = \sum_{l=1}^n \delta\mathbf{c}_l N_l(\mathbf{u})$。每个顶点 $\mathbf{p}_i$ 有固定参数值 $\mathbf{u}_i$，变形 $\mathbf{p}_i' = \mathbf{p}_i + \mathbf{d}(\mathbf{u}_i)$ 中 $N_l(\mathbf{u}_i)$ 可预计算。直接拖控制点太繁琐且变形支撑难预测，因此 Hsu et al. 92 提出**手柄式接口**：给定表面点约束 $\mathbf{d}(\mathbf{u}_i) = \bar{\mathbf{d}}_i$，解线性系统

$$
\begin{bmatrix} N_1(\mathbf{u}_1) & \cdots & N_n(\mathbf{u}_1) \\ \vdots & \ddots & \vdots \\ N_1(\mathbf{u}_m) & \cdots & N_n(\mathbf{u}_m) \end{bmatrix} \begin{pmatrix} \delta\mathbf{c}_1 \\ \vdots \\ \delta\mathbf{c}_n \end{pmatrix} = \begin{pmatrix} \bar{\mathbf{d}}_1 \\ \vdots \\ \bar{\mathbf{d}}_m \end{pmatrix}
$$

（式 9.13）。该 $m \times n$ 系统可能超定或欠定，用**伪逆**求最小二乘-最小范数解：同时最小化约束误差 $\sum_i \|\mathbf{d}(\mathbf{u}_i) - \bar{\mathbf{d}}_i\|^2$ 与控制点移动量 $\sum_l \|\delta\mathbf{c}_l\|^2$。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/a7f1875225c12a6d014291b1882a08ec039d8d529e53e574a950366b6263418f.jpg" alt="图 9.13 — FFD 用 3D 控制格点指定体素位移函数（左）；格点基函数的规则排布可能导致变形曲面上的混叠伪影（右）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.13 — FFD 用 3D 控制格点指定体素位移函数（左）；格点基函数的规则排布可能导致变形曲面上的混叠伪影（右）。

💡 **图解重点**：左图两联显示规则的正方体晶格包裹球体，以及拖拽顶部控制点后球被捏成"水滴/灯泡"形——变形完全由晶格决定。右图更值得警惕：变形球体表面出现一排**锯齿状波纹**（右侧伪影着色图中呈彩虹色条带），这是变形方向与规则晶格轴不对齐时基函数采样不足导致的混叠。补救办法是用可预变形的更灵活晶格，但复杂变形下搭建困难。

</div>


FFD 的两个固有缺陷：超定时约束只能最小二乘满足；欠定时剩余自由度由"控制点移动最小"决定，而非像壳模型那样优化"变形最光顺"。

#### 9.5.2 基于 Cage 的 FFD

Cage 方法是 FFD 的推广：用任意形状的粗糙三角网格"控制笼"替代规则晶格，更好地贴合对象形状与结构。顶点表示为笼控制点的线性组合：

$$
\mathbf{p}_i = \sum_{l=1}^n \mathbf{c}_l\, \varphi_l(\mathbf{p}_i),
$$

其中 $\varphi_l$ 是**广义重心坐标**（对应 FFD 中的样条基 $N_l$）。预计算权重后，移动笼顶点 $\mathbf{c}_l \mapsto \mathbf{c}_l + \delta\mathbf{c}_l$ 即得位移 $\mathbf{d}(\mathbf{p}_i) = \sum_l \delta\mathbf{c}_l \varphi_l(\mathbf{p}_i)$；满足用户约束同样解式 (9.13) 形式的系统（$N_l(\mathbf{u}_i)$ 换成 $\varphi_l(\mathbf{p}_i)$）。控制更灵活，但最小范数解仍不保证光顺。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/bc9b95a9009f3e4e9111d6a308457ab4a10119df13431ea133c778694a24c8f9.jpg" alt="图 9.14 — 用基于笼的空间变形操纵一匹马：表面顶点通过广义重心坐标相对笼表示并变形。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.14 — 用基于笼的空间变形操纵一匹马：表面顶点通过广义重心坐标相对笼表示并变形。

💡 **图解重点**：左图马匹被大量贴合身体各部位的小笼（头部、颈、躯干、每条腿、尾巴都有独立小笼）包裹；右图抬起马前腿、昂起马头——每个笼的局部变形通过重心坐标权重平滑传导到马体。这展示了 cage 方法的核心优势：**分层局部控制**，每个笼只影响其权重非零的区域，天然适合姿态编辑。

</div>


### 9.6 径向基函数（RBF）

RBF 把"插值约束 + 中间光顺"的问题搬到空间域。三变量 RBF 变形是径向对称核的叠加：

$$
\mathbf{d}(\mathbf{x}) = \sum_{j=1}^n \mathbf{w}_j\, \varphi(\|\mathbf{c}_j - \mathbf{x}\|) + \pi(\mathbf{x}),
$$

$\pi$ 为保多项式精度的低次多项式（叙述中省略）。把核放在约束点上（$\mathbf{c}_j = \mathbf{p}_j$），权重由对称线性系统（式 9.15）解出，然后 $\mathbf{p}_i' = \mathbf{p}_i + \mathbf{d}(\mathbf{p}_i)$。

核函数选择决定复杂度与光顺度：**紧支撑核**给出稀疏系统、可插值大量约束，但光顺性不如**全局支撑核**。Duchon 证明全局核 $\varphi(r) = r^3$ 给出三谐波函数（$\Delta^3\mathbf{d} = \mathbf{0}$），最小化三阶导数能量

$$
\int_{\mathbb{R}^3} \|\mathbf{d}_{xxx}\|^2 + \|\mathbf{d}_{xxy}\|^2 + \cdots + \|\mathbf{d}_{zzz}\|^2\,\mathrm{d}\mathbf{x},
$$

概念上等价于最小变差曲面与三谐波曲面——光顺能量"内建"于核中（表面方法则需显式优化）。代价是稠密系统 (9.15)，数值上更难解。工程优化：约束变化时只需对新右端项做回代（矩阵分解一次即可）；限制仿射手柄变换时可预计算基函数，在 GPU 上评估可实现每秒数百万点的实时空间变形。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/4b0124b035fd368d1c5104ea1bf3c9daa15de5749dd4ef88c90083ff7e250659.jpg" alt="图 9.15 — 用三个独立手柄拉伸汽车引擎盖，同时刚性保持轮拱形状。该 300 万三角形模型由 1 万个独立连通分量组成，既非 2-流形也不有一致定向。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.15 — 用三个独立手柄拉伸汽车引擎盖，同时刚性保持轮拱形状。该 300 万三角形模型由 1 万个独立连通分量组成，既非 2-流形也不有一致定向。

💡 **图解重点**：左图汽车覆盖着彩色分块的 cage/手柄区域（引擎盖、前轮拱、后轮拱各一块），右图显示引擎盖被拉长而轮拱保持原状。这个例子是空间变形的"杀手级应用"：模型有 1 万个互不连通的组件、非流形、定向不一致——任何依赖邻域一致性的表面方法（余切 Laplacian 等）都会直接失败，而 RBF/空间方法完全不受影响。

</div>


注意：FFD/Cage/RBF 的变形结果对约束都是**线性依赖**的，因此同样无法实现局部细节旋转等非线性效果，大变形局限与表面方法一致。

### 9.7 线性方法的局限与非线性思路

书中特意选取"最坏情况"而非最好结果来对比各方法（对照非线性方法 PriMo 作为参照）：

- **壳模型 + 多尺度**：纯平移效果好、光顺且保细节；但壳能量线性化后，**大旋转**下失效。
- **基于梯度的编辑**：用变换梯度更新面梯度，**旋转**变形效果好；但显式旋转传播对平移不敏感，平面例子既不光滑也不保细节。
- **Laplacian 编辑（隐式优化）**：隐式优化局部旋转，平移和旋转都相对较好；但旋转线性化在**大变形**下产生伪影。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch09-deformation/b0eda3c704be7824b186d4c9a3ae9f7cb4a53139a38ee47ab176ce5228bfa706.jpg" alt="图 9.16 — 对比矩阵：行为方法（原始模型 / 非线性变形 PriMo / 壳模型+多尺度 / 梯度编辑+调和传播 / Laplacian 编辑+隐式优化），列为三种极端变形（纯平移、120° 弯曲、135° 扭转）。这些极端例子特意选" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 9.16 — 对比矩阵：行为方法（原始模型 / 非线性变形 PriMo / 壳模型+多尺度 / 梯度编辑+调和传播 / Laplacian 编辑+隐式优化），列为三种极端变形（纯平移、120° 弯曲、135° 扭转）。这些极端例子特意选取以暴露各方法的局限。

💡 **图解重点**：逐列细读——**纯平移列**：PriMo 与壳模型+多尺度的尖刺平面结果几乎完美；梯度法结果整体歪斜、尖刺方向混乱；Laplacian 法尖刺被拉长扭曲。**120° 弯曲列**：四种方法都弯出了光滑弯管，差异细微。**135° 扭转列**：壳模型+多尺度出现明显的"沙漏腰"（中段被拧细）；梯度法扭转段尚可但过渡生硬；Laplacian 法扭转处出现褶皱与截面塌陷；只有 PriMo 保持均匀柱形。结论与 9.8 节指南一致：平移看壳模型、旋转看微分坐标、平移+旋转并存的极端情形只有非线性方法扛得住。

</div>


选型指南（9.8 节）：

- **CAD/工程应用**：变形量小、要求高光顺度与边界连续性 → 线性化壳模型最合适。
- **角色动画**：肢体绕关节的大旋转 → 微分坐标方法更好；旋转甚至可从草图界面或动作捕捉获得。
- **大平移 + 大旋转**：所有线性方法都吃力 → 用非线性技术，或把大变形拆成小步序列/加密约束（代价是交互变复杂）。

非线性方法简述：Pyramid 坐标（拉普拉斯坐标的刚体运动不变非线性版本）；Huang et al. 的非线性体素图 Laplacian + cage 子空间优化；Au et al. 的 handle-aware 等值线技术；Shi et al. 结合骨架逆运动学的 Laplacian 变形；**PriMo**（三角棱柱薄层 + 非线性弹性能 + 棱柱刚性约束 + 层次优化）；**ARAP**（as-rigid-as-possible，逐顶点一环的交替优化）；Eigensatz & Pauly 的位置/度量/曲率约束全局优化。非线性空间变形：Sumner et al. 的局部刚性惩罚、Botsch et al. 的刚性六面体体素 PriMo 扩展、以及无散度向量场方法（天然保体积、无自交，但难以精确满足用户约束）。

## 本章小结

**核心公式链**：

| 方法 | 能量/目标 | 线性系统 | 连续性 | 擅长/失效 |
|---|---|---|---|---|
| 变换传播 (9.1) | 标量场混合 $\mathbf{p}' = s\mathbf{T} + (1-s)\mathbf{p}$ | 无（或调和场求 $s$） | — | 快；闭合手柄内部出凹陷 |
| 壳模型 (9.4)–(9.7) | $k_s\|\nabla\mathbf{d}\|^2 + k_b\|\Delta\mathbf{d}\|^2$ | $[-k_s\mathbf{L} + k_b\mathbf{L}^2]\mathbf{x} = \mathbf{b}$ | $C^1$ | 平移好；大旋转失效 |
| 多尺度 (9.3) | $\mathcal{S}' = \mathcal{B}' \oplus \mathcal{D}$ | 取决于细节编码 | — | 保细节；法向位移大弯曲自交 |
| 梯度编辑 (9.10) | $\min\|\nabla\mathbf{p}' - \mathbf{J}'\|^2$ | $\mathbf{L}\mathbf{p}' = \operatorname{div}\mathbf{J}'$（Poisson） | $C^0$ | 旋转好；平移不敏感 |
| Laplacian 编辑 | $\min\|\Delta\mathbf{p}' - \delta'\|^2$ | $\mathbf{L}^2\mathbf{p}' = \Delta\delta'$（双调和） | $C^1$ | 隐式旋转；大变形线性化伪影 |
| FFD/Cage (9.13) | 插值约束 | $[N_l(\mathbf{u}_i)]\,\delta\mathbf{c} = \bar{\mathbf{d}}$（伪逆） | — | 网格无关；最小范数解不光顺、晶格混叠 |
| RBF (9.15) | 核内建光顺（$r^3$ → 三谐波） | 稠密对称系统 | — | 非流形/多组件模型唯一可行 |

**关键结论**：

1. 梯度/Laplacian 编辑与壳模型数学等价（$\Delta^2\mathbf{p}' = \Delta\delta \Leftrightarrow \Delta^2\mathbf{d} = \mathbf{0}$），差异在局部旋转的建模方式。
2. 细节编码保真度阶梯：位移向量（全局系错误 → 局部标架正确）< 法向位移（短、无切向启发式，但会挤压自交）< 位移体积 ≈ 变形迁移（保体积，后者仅需 Poisson 求解）。
3. 表面方法 vs. 空间变形的分水岭：网格质量依赖性与拓扑鲁棒性。
4. 线性化是本章所有方法共同的原罪：壳模型败于大旋转、微分坐标法败于大平移+旋转组合，非线性方法（PriMo、ARAP）或"化整为零"是出路。

## 复习自检清单

- ☐ 能写出变形的位移函数定义 $\mathcal{S}' = \{\mathbf{p} + \mathbf{d}(\mathbf{p})\}$，并说明手柄 $\mathcal{H}$、固定区 $\mathcal{F}$、自由区 $\mathcal{R}$ 三类约束如何进入线性系统。
- ☐ 能比较变换传播中标量场的两种构造（距离比式 9.1 vs. 调和场式 9.2）在光滑性与计算成本上的权衡，并解释图 9.3 中"手柄内部凹陷"的成因。
- ☐ 能从基本形式差的壳能量 (9.3) 推导出线性化能量 (9.4) 与 Euler-Lagrange 方程 $-k_s\Delta\mathbf{d} + k_b\Delta^2\mathbf{d} = \mathbf{0}$，并说明 $k_s/k_b$ 比值对变形形态的影响。
- ☐ 能画出多尺度编辑的"分解—编辑—重建"三算子流程图，并解释为什么位移向量必须在局部标架中编码（图 9.8 的对比）。
- ☐ 能描述法向位移的 Newton 迭代求基点过程（重心坐标、Phong 插值法向、$f = (\mathbf{p}_i - \mathbf{b}_i) \times \mathbf{n}_i$），并说明其在大弯曲下自交的几何条件（$B'$ 曲率 > 位移长度）。
- ☐ 能证明 Laplacian 编辑（不修改 $\delta$ 时）与壳模型的 Euler-Lagrange 方程等价，并指出梯度法（Poisson、$C^0$）与 Laplacian 法（双调和、$C^1$）的求解差异。
- ☐ 能写出极分解 $\mathbf{M} = \mathbf{R}\mathbf{S}$ 的 SVD 公式与 slerp 混合公式，并解释为什么变形梯度传播对平移不敏感。
- ☐ 能根据图 9.16 的对比矩阵，为"CAD 小变形""角色大旋转动画""平移+旋转混合大变形"三个场景分别选出合适方法并说明理由。

---

原书章节：*Polygon Mesh Processing* — **9. Deformation**（p.163–192）
