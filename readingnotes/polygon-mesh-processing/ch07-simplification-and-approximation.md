---
title: "第 7 章 · 网格简化与形状逼近"
chapter: 7
---

# 第 7 章 · 网格简化与形状逼近

<div class="src-note">
本页为《Polygon Mesh Processing》<b>7. Simplification & Approximation</b>（p.123–142）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

本章讨论**网格简化与形状逼近（Simplification & Approximation）**：把给定的多边形网格转换为面、边、顶点更少的新网格，同时用用户定义的质量准则（几何失真如 Hausdorff 距离、法向偏差，或视觉外观如颜色、特征）约束误差。它处于几何处理管线的"复杂度控制"环节：上承第 2 章的网格数据结构（边折叠需要 halfedge/winged-edge 支持）、第 3 章的微分几何（法向、曲率用于公平性准则）与第 6 章的重网格化（重采样式简化在此讨论），下启第 8 章模型修复、第 9 章变形以及实时渲染、渐进传输等应用。由于许多简化方案是逐顶点迭代且可逆的，它们还能反向运行以重建细节，支撑自适应细化与几何数据的渐进传输。核心前置依赖是 Euler 算子（保持 Euler 示性数）与二次误差度量（QEM）的平面回归思想。

## 本章要点

- **四大概念范式**：顶点聚类（线性时间、鲁棒但质量一般）、增量式简化（平均 $O(n\log n)$、最坏 $O(n^2)$、质量高）、重采样（最general但易混叠，归第 6 章）、网格逼近（最小化明确误差度量）。
- **顶点聚类**用直径小于容差 $\varepsilon$ 的胞元划分包围盒，每胞元取一个代表顶点；可能破坏 2-流形性，但这反而能大幅降低如"海绵"这类拓扑复杂模型的复杂度；其全局误差保证是保守的（实际误差常远小于胞元半径），对精细平面网格尤其浪费。
- **QEM** 把到一组支撑平面的平方距离和写成对称 $4\times4$ 矩阵二次型 $\bar{\mathbf{x}}^T\mathbf{Q}\bar{\mathbf{x}}$，无论多少平面参与，存储与求值都是常数时间；最优代表点由最小二乘系统 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 给出，宜用 SVD 伪逆求稳健解。
- **半边折叠（halfedge collapse）** 无自由度，把全局候选选择与局部拓扑编辑彻底解耦，使简化方案模块化；合法性由 **link condition** 刻画，违反会产生非流形夹持顶点或翻折三角形。
- **距离度量三档**：误差累积（最廉价、可保守上界）、误差二次型（高效、既非严格上界也非严格下界）、Hausdorff 距离（最锐利但最昂贵，需维护原顶点到简化网格的归属）。
- **公平性准则**（等边三角形、法向跳变、颜色/纹理畸变）与距离度量分离，可即插即用，构成可定制简化工具箱。
- **VSA** 用平面代理（proxy）逼近分块区域，提供 $\mathcal{L}^2$ 与对法向敏感的 $\mathcal{L}^{2,1}$ 两种度量；Cohen-Steiner 用 Lloyd 式聚类得高质量结果但可能产生退化/翻折，Marinov 贪心法保证无翻折并自然生成多分辨率层级但易陷局部最优。
- **核外方法**面向超大规模网格：Lindstrom 单遍聚类、Lindstrom–Silva 多遍外排序、Wu–Kobbelt 流式简化（固定工作集 + 随机多选优化，免全局堆），并可用 processing sequences 改善内存与质量。

## 核心内容与图文精讲

### 四大范式总览：复杂度与质量的权衡

原书开篇把简化方法分为四类，并给出各自的计算复杂度与质量特征。理解这张"选型地图"是后续所有细节的框架：

| 范式 | 典型复杂度 | 质量 | 关键优点 | 关键缺点 |
|---|---|---|---|---|
| 顶点聚类 | 线性 $O(n)$ | 一般 | 高效、鲁棒、可改拓扑 | 复杂度削减非最优、可能非 2-流形 |
| 增量式简化 | 平均 $O(n\log n)$，最坏 $O(n^2)$ | 高 | 可纳入任意用户准则、可逆 | 需维护候选堆、全局阈值时昂贵 |
| 重采样 | 视方法而定 | 高（可强制细分连通性） | 可得多分辨率表示 | 采样未对齐特征时产生混叠，常需预分割 |
| 网格逼近 | 视优化策略而定 | 高 | 最小化明确误差度量 | 实现复杂 |

一个反复出现的工程判断是：**可逆性**（逆操作可紧凑编码）是渐进传输与自适应细化的前提，这直接导向后文对 Euler 算子的强调。

### 7.1 顶点聚类：胞元划分与代表顶点

顶点聚类的流程是：给定容差 $\varepsilon$，把物体包围空间划分为直径小于 $\varepsilon$ 的胞元；每个胞元计算一个**代表顶点**赋给落入该胞元的所有顶点；若一个三角形的两三个角点落入同一胞元而退化，则删除退化面，剩余面构成简化网格。形式化地，若胞元 $P$ 的代表为 $\mathbf{p}$、胞元 $Q$ 的代表为 $\mathbf{q}$，则 $\mathbf{p},\mathbf{q}$ 在简化网格中相连当且仅当原网格中至少有一对 $(\mathbf{p}_i,\mathbf{q}_j)$ 相连。

它的两个鲜明特性值得记住：其一，**可能破坏 2-流形性**——当曲面的两片穿过同一 $\varepsilon$ 胞元时拓扑改变；但这在需要降拓扑（如海绵的多孔结构）时反而是优点。其二，**全局误差保证是保守的**——实际误差通常远小于胞元半径，因此对给定阈值它并非最优复杂度削减；极端例子是精细平面网格本可零误差缩成一个三角形，聚类却仍每胞元留一个顶点。

#### 代表顶点的计算与 QEM

代表顶点取胞元中心或顶点平均"很少令人满意"。更合理的是最小二乘平面拟合。对胞元内三角形 $t_i$，记其支撑平面 $P_i=(\mathbf{x}_i,\mathbf{n}_i)$，$d_i=\mathbf{n}_i^T\mathbf{x}_i$，点到平面距离平方为

$$
\mathrm{dist}^2(\mathbf{x},P_i)=(\mathbf{n}_i^T\mathbf{x}-d_i)^2.
$$

引入齐次坐标 $\bar{\mathbf{x}}=(\mathbf{x},1)$、$\bar{\mathbf{n}}_i=(\mathbf{n}_i,-d_i)$，可写成二次型

$$
\mathrm{dist}^2(\mathbf{x},P_i)=\bar{\mathbf{x}}^T\mathbf{Q}_i\bar{\mathbf{x}},\qquad \mathbf{Q}_i=\bar{\mathbf{n}}_i\bar{\mathbf{n}}_i^T,
$$

其中 $\mathbf{Q}_i$ 是对称 $4\times4$ 矩阵。对胞元 $C$ 内所有三角形求和得**二次误差度量（QEM）**：

$$
E(\mathbf{x})=\bar{\mathbf{x}}^T\left(\sum_{t_i\in C}\mathbf{Q}_i\right)\bar{\mathbf{x}}=:\bar{\mathbf{x}}^T\mathbf{Q}\bar{\mathbf{x}}.\tag{7.1}
$$

误差等值面是椭球，故称"二次"度量；无论多少平面贡献，都只存一个 $4\times4$ 矩阵 $\mathbf{Q}$。最小化 $E$ 的最优位置由最小二乘系统给出：

$$
\underbrace{\left(\sum_i\mathbf{n}_i\mathbf{n}_i^T\right)}_{\mathbf{A}}\mathbf{x}=\underbrace{\left(\sum_i\mathbf{n}_i d_i\right)}_{\mathbf{b}},\tag{7.2}
$$

与 $\mathbf{Q}$ 的分块对应为 $\mathbf{Q}=\begin{bmatrix}\mathbf{A}&-\mathbf{b}\\-\mathbf{b}^T&c\end{bmatrix}$。当法向不共面时 $\mathbf{A}$ 满秩可直接求解，但为稳健通常用基于 SVD 的伪逆。对不规则三角化，可用面积等权重 $w_i$ 加权，即 $\mathbf{Q}=\sum_i w_i\mathbf{Q}_i$，最优解仍为 $\mathbf{A}\mathbf{x}=\mathbf{b}$。

下面三张图正是原书图 7.1 的三个面板，直观对比了不同代表策略的效果。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/04bcad5b9f90cd7e5b49bd24d47f2c08b38a04d8ae29b2c4e132ceb9688ac109.jpg" alt="图 7.1（左）— 原始稠密网格，作为顶点聚类的输入。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.1（左）— 原始稠密网格，作为顶点聚类的输入。

💡 **图解重点**：画面是一个曲面拐角的特写，表面被极密、近乎规则的三角化覆盖，细到几乎呈连续曲面质感（青色面 + 白色线框）。它正对应 7.1.1 的前提假设：当 $\varepsilon$ 足够小时，单个胞元内的曲面片是"分段平坦"的，因此可用平面回归求代表点。同时它也暗示聚类的浪费——如此精细的（局部）平面网格本可零误差地缩成极少数三角形，聚类却会机械地每胞元保留一个顶点。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/94a3666ff51286c1eca7414f3f3faf868d50c63d38195eb952a7027b37ce935a.jpg" alt="图 7.1（中）— 以&quot;平均（average）&quot;方式选取代表顶点的聚类结果。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.1（中）— 以"平均（average）"方式选取代表顶点的聚类结果。

💡 **图解重点**：同一几何被聚成明显更粗的网格，三角形变大且排布较为杂乱、各向异性强，平坦面与曲面的过渡处显得"块状"。这正印证原文"取胞元中心或顶点平均很少令人满意"：平均位置并不尊重局部切平面，导致形状保真度下降。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/ac3e92d0a5097bfbaddb979bdbee60d40d2bd15854b5d0bb1cdc30683ee179db.jpg" alt="图 7.1（右）— 以&quot;基于二次误差度量（quadric-based）&quot;方式选取代表顶点的聚类结果（原书图 7.1 完整图注所在面板）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.1（右）— 以"基于二次误差度量（quadric-based）"方式选取代表顶点的聚类结果（原书图 7.1 完整图注所在面板）。

💡 **图解重点**：相比中图，此面板的三角形虽同样粗，但排布更贴合曲面的分段平坦结构——平坦区域呈现干净的大三角形，曲面拐角的几何特征被更好地保留。这直观说明 QEM 最小二乘平面拟合作为代表策略的优越性：它让代表点落在所有相关切平面的"最佳折中"位置，而非简单平均。

</div>


### 7.2 增量式简化：逐顶点删除与候选堆

增量算法每次删除一个顶点，依据用户准则选择最佳候选。准则分两类：**二元准则**（是否允许删除，如全局误差阈值、最小长宽比）与**连续准则**（给删除后网格质量打分，如各向同性三角形优于各向异性、相邻法向跳变小优于大）。每删一个顶点，邻域几何改变，准则须重新评估——这是迭代中最昂贵的部分。为维持候选顺序，通常用**可修改堆**保存候选，重评估时删除再插入，使大网格下更新代价仅约 $O(\log n)$。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/f7446ca512e72e9888813714549cab2038cc9a989d1afae90da587d90d656a8b.jpg" alt="图 7.2 — dragon 网格（577,512 三角形）简化到原三角形数的 10%（右上）、1%（左下）、0.1%（右下）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.2 — dragon 网格（577,512 三角形）简化到原三角形数的 10%（右上）、1%（左下）、0.1%（右下）。

💡 **图解重点**：四联图按"原图→10%→1%→0.1%"排列。左上原图鳞片、龙角、爪趾细节丰富；右上 10% 仍基本保留鳞片与轮廓；左下 1% 鳞片开始呈明显刻面化；右下 0.1% 已变成高度低多边形、棱角分明的版本，但龙头、双角、卷尾、四肢的整体轮廓与可识别性依然保持。它展示了增量简化在**两个数量级**的削减范围内仍能守住全局形状与显著特征，是"复杂度—质量"权衡的典型证据。

</div>


#### 7.2.1 拓扑操作：Euler 算子与 link condition

设计目标是操作尽可能简单——一次只删一个顶点，用"许多简单步"实现"强简化"。若需保持拓扑一致，删除算子必须是 **Euler 算子**以保持 Euler 示性数。原书给出三种操作（图 7.3）：

- **顶点删除（vertex removal）**：删一个顶点及其邻接三角形，留下 $k$ 边形洞再三角化。净效果：顶点 $-1$、边 $-3$、三角形 $-2$。
- **边折叠（edge collapse）**：把相邻顶点 $p,q$ 移到同一点 $r$，两邻接三角形退化删除。同样顶点 $-1$、边 $-3$、三角形 $-2$；自由度来自 $r$ 的选取。
- **半边折叠（halfedge collapse）**：对有序对 $(p,q)$，把 $p$ 移到 $q$ 的位置，是边折叠中 $r=\mathbf{q}$ 的特例，**无自由度**。$p\to q$ 与 $q\to p$ 视为独立操作，都需评估并入堆。

前两者都含局部优化，把"全局候选选择"与"局部优化"混在一起，设计上不干净；半边折叠则把二者彻底分离，使方案模块化。其代价是半边折叠只是对原顶点集的子采样，而完整边折叠可充当低通滤波器（如平均新位置）——但这一差异只在极强简化时才明显。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/76a148ad8d536e112f290048f8e21016ebf755da4df76aedacbfe3b70f0981ef.jpg" alt="图 7.3 — 增量简化的 Euler 操作及其逆操作：顶点删除（上）、一般边折叠（中）、半边折叠（下）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.3 — 增量简化的 Euler 操作及其逆操作：顶点删除（上）、一般边折叠（中）、半边折叠（下）。

💡 **图解重点**：三行各为一对"正向操作→逆操作"。上行：左图是带中心顶点的六边形扇形（7 顶点、6 三角形），"Vertex Removal" 后中心顶点消失、六边形洞被重新三角化（右图），逆操作为 "Vertex Insertion"。中行：左图是一排含两个内部顶点的三角带，"Edge Collapse" 把两顶点合并为单一扇心（右图），逆操作为 "Vertex Split"。下行：左图同中行，"Halfedge Collapse" 同样得到扇心结构（右图），逆操作为 "Restricted Vertex Split"。白色圆圈是顶点、灰色是三角形、双向箭头表示可逆。整图的核心直觉是：**所有操作都保持 Euler 示性数**，且逆操作可紧凑编码，从而支撑渐进传输与自适应细化。

</div>


边折叠并非总合法。$(p,q)$ 可折叠当且仅当：① 若 $p,q$ 都是边界顶点，则 $(p,q)$ 必须是边界边；② 对所有同时与 $p,q$ 相邻的顶点 $r$，存在三角形 $(p,q,r)$，即 $p,q$ 的 one-ring 交集只含与 $(p,q)$ 相对的顶点。这等价于 **link condition**。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/fd41df001f8f980102e3c88625666588f7bea411a9598eec7bfc2cc533b8507e.jpg" alt="图 7.4 — 拓扑非法的 (半)边折叠 $p\to q$ 两个示例。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.4 — 拓扑非法的 (半)边折叠 $p\to q$ 两个示例。

💡 **图解重点**：上图用黑色箭头表示把一个边界顶点"穿过内部"折叠到另一顶点，结果产生一个**红色夹持顶点**——曲面在此被捏合，形成非流形顶点。下图用黑色箭头折叠一条边，但 $p,q$ 的 one-ring 相交多于两个顶点，折叠后出现一个**红色翻折（fold-over）三角形**与一条非流形边。两图共同说明：违反 link condition 会直接制造非流形配置，因此实现中必须在折叠前显式检查该条件。

</div>


若希望连拓扑一起简化（如去孔、去柄、合并连通分量），需使用**非 Euler 算子**，最常见的是**顶点收缩（vertex contraction）**：即使 $p,q$ 不相连也可收缩为新顶点 $r$，顶点 $-1$ 而三角形数不变；这要求能表示非流形网格的灵活数据结构，因为 $r$ 周围的曲面片可能不再同胚于（半）圆盘。

#### 7.2.2 距离度量：从误差累积到 Hausdorff

保证逼近容差是多数应用的首要需求，但精确计算两网格间距离代价高昂，故用可快速评估的保守近似。简化中每个三角形 $t_i$ 关联原网格的一个子片 $S_i$，距离度量在 $t_i$ 与 $S_i$ 的顶点/面之间计算，可取最大或平均。

- **误差累积（error accumulation）**：每次折叠把角点从 $p$ 或 $q$ 移到 $r$，$r$ 到 $t_i$ 的距离是该步误差上界；为每个三角形存一个误差值并逐步累加。可用标量距离或距离向量（向量加法允许反向误差相消）。最廉价。
- **误差二次型（error quadrics）**：即 QEM。初始对每个原顶点 $p$，按其直接邻接三角形求 $\mathbf{Q}_p$；折叠 $p,q$ 到 $r$ 时累加 $\mathbf{Q}_r=\mathbf{Q}_p+\mathbf{Q}_q$，误差 $E_{\mathbf{r}}(\mathbf{r})=\bar{\mathbf{r}}^T\mathbf{Q}_r\bar{\mathbf{r}}$，最优 $r$ 由式 (7.2) 给出。由于平面可被重复计入（至多三次）会**高估**误差，而用平面距离近似三角形距离又会**低估**真实误差，故 QEM **既非严格上界也非严格下界**；但每顶点只存一个 $4\times4$ 矩阵、求值常数时间，因此最常用。
- **Hausdorff 距离**：最昂贵也最锐利，定义为"最大最小距离"：

$$
H(\mathcal{A},\mathcal{B})=\max_{\mathbf{a}\in\mathcal{A}}\min_{\mathbf{b}\in\mathcal{B}}\|\mathbf{a}-\mathbf{b}\|.
$$

一般 $H(\mathcal{A},\mathcal{B})\neq H(\mathcal{B},\mathcal{A})$，对称 Hausdorff 距离取二者最大。若把原网格顶点视为对原始几何的采样，则正确的误差估计是**单边** Hausdorff 距离 $H(\mathcal{A},\mathcal{B})$（原采样点到简化网格）。实现上需维护原顶点到简化网格三角形的归属：折叠时把被删顶点分配到局部最近三角形，并因邻接三角形形状改变而重新分配其原有数据点，使每个 $t_i$ 始终维护其子片 $S_i$ 的原顶点列表，取最远点评估。

| 度量 | 计算代价 | 误差界性质 | 存储 |
|---|---|---|---|
| 误差累积 | 最低 | 可作保守上界 | 每三角形一个标量/向量 |
| 误差二次型 | 常数时间求值 | 既非上界也非下界 | 每顶点一个 $4\times4$ 矩阵 |
| Hausdorff | 最高 | 最锐利（单边） | 每三角形一个原顶点列表 |

#### 7.2.3 公平性准则：可插拔的排序模块

距离度量决定哪些操作"合法"（不超阈值 $\varepsilon$），而增量方案还需一个**额外准则**对所有合法操作排序（决定堆顶）。最直接是用距离度量排序（总删误差增加最少者），但可换用以优化特定需求：

- **等边偏好**：用删除后邻接三角形的外接圆半径与最短边之比（Shewchuk）衡量。
- **视觉光滑偏好**：用相邻三角形法向的最大/平均跳变排序；为防止翻折，还应计算每个邻接三角形折叠前后法向夹角，接近 $180^\circ$ 时赋极高代价、不予折叠。
- **属性数据**：颜色偏差或纹理畸变（当输入带颜色/纹理时）。

这些统称**公平性准则**。把公平性准则与其余模块分离，意味着只需替换这一个过程即可适配任意用户需求，构成可定制的简化工具箱。

### 7.3 变分形状逼近（VSA）

VSA 对特征与对称高度敏感，产生各向异性的高质量逼近网格，且**不需要参数化或局部微分量估计**，还可用于网格分割。设 $\mathcal{R}=\{\mathcal{R}_1,\dots,\mathcal{R}_k\}$ 是网格 $\mathcal{M}$ 的 $k$ 个区域划分（$\mathcal{R}_1\cup\dots\cup\mathcal{R}_k=\mathcal{M}$），$\mathcal{P}=\{P_1,\dots,P_k\}$ 是代理集合，每个代理 $P_i=(\mathbf{x}_i,\mathbf{n}_i)$ 是过 $\mathbf{x}_i$、法向 $\mathbf{n}_i$ 的平面。两种度量：

$$
\mathcal{L}^2(\mathcal{R}_i,P_i)=\int_{\mathbf{x}\in\mathcal{R}_i}\left(\mathbf{n}_i^T\mathbf{x}-\mathbf{n}_i^T\mathbf{x}_i\right)^2\mathrm{d}A,
$$

被积函数是 $\mathbf{x}$ 到平面 $P_i$ 的正交距离平方；以及对法场敏感的

$$
\mathcal{L}^{2,1}(\mathcal{R}_i,P_i)=\int_{\mathbf{x}\in\mathcal{R}_i}\|\mathbf{n}(\mathbf{x})-\mathbf{n}_i\|^2\mathrm{d}A.
$$

目标是给定 $k$ 与度量 $E$，找区域与代理使全局失真

$$
E(\mathcal{R},\mathcal{P})=\sum_{i=1}^k E(\mathcal{R}_i,P_i)\tag{7.3}
$$

最小，再从代理提取网格。

#### 7.3.1 Cohen-Steiner 的 Lloyd 式聚类

算法交替两阶段。**几何划分**：固定代理，选每个区域 $\mathcal{R}_i$ 中最像其代理 $P_i$ 的三角形（最小化 $E(t,P_i)$）作种子，令 $\mathcal{R}_i=\{t_i\}$；用优先队列存候选对 $(t,P_i)$（优先级 $E(t,P_i)$），对种子邻居入队；反复弹出最小对，若 $t$ 未被"征服"（用每三角形一个 `conquered` 状态位判断，因同一三角形可同时出现在队列中至多三次）则划入 $\mathcal{R}_i$ 并把其未征服邻居入队，直至队列空。初始化时随机选 $k$ 个三角形，代理取其上一点与法向。**代理拟合**：固定划分调代理——对 $\mathcal{L}^2$ 用积分 PCA 求最小二乘拟合平面；对 $\mathcal{L}^{2,1}$ 代理法向取面积加权平均法向，基点 $\mathbf{x}_i$ 取区域重心（重网格化用）。**网格提取**：找出邻接 ≥3 个区域的顶点，投影到各代理取平均得"锚点顶点"，沿区域边界追踪连接锚点，再用输入三角网格上的"离散 Delaunay"三角化。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/e7a8dbb196ade802c3a264de9cfd3545aa99535c28c85e21efe1d2d580a11261.jpg" alt="图 7.5 — VSA 应用于 fandisk 模型。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.5 — VSA 应用于 fandisk 模型。

💡 **图解重点**：左联图把 fandisk 的不同区域用**不同颜色的平面代理**（粉、绿、黄、蓝、红、橙等）贴合显示，使"区域—代理"对应关系一目了然——每个平面只逼近一块分段平坦的曲面片。中、右两联是提取出的各向异性重网格线框/明暗图：三角形沿主曲率方向拉长，区域边界清晰，用很少的三角形就贴合了 fandisk 的台阶与曲面拐角。这正体现 VSA 的核心价值：以平面代理 + 区域划分获得高逼近质量与各向异性网格。

</div>


#### 7.3.2 Marinov–Kobbelt 的贪心形状逼近

贪心法的两大优点是**自然生成多分辨率层级**、**保证输出无翻折与退化面**；缺点是贪心易陷局部最优（实践中少见），且实现复杂、需稳健 Delaunay 三角化。

**设置与不变量**：除 $\mathcal{R},\mathcal{P}$ 外维护多边形面集 $\mathcal{F}=\{f_1,\dots,f_k\}$，每个 $f_i$ 可是带内孔的任意连通多边形。初始令每个三角形自成一区域、代理取其法向、$f_i=t_i$。全程维持**单射约束（injectivity constraint）**：$f_i$ 到 $P_i$ 的投影是单射。由此可在任意时刻提取有效网格——把 $f_i$ 投影到平面 $P_i$、做平面约束 Delaunay 三角化、再 lift 回 $f_i$ 得 $\mathcal{D}_i$。

**贪心优化**：循环至达到最大误差或区域数上限。每轮选两个区域 $\mathcal{R}_i,\mathcal{R}_j$ 合并为 $\mathcal{R}'=\mathcal{R}_i\cup\mathcal{R}_j$，新代理取面积加权平均：

$$
\mathbf{n}'=\frac{a_i\mathbf{n}_i+a_j\mathbf{n}_j}{\|a_i\mathbf{n}_i+a_j\mathbf{n}_j\|},\qquad \mathbf{x}'=\frac{a_i\mathbf{x}_i+a_j\mathbf{x}_j}{a_i+a_j},
$$

其中 $a_i=\mathrm{area}(\mathcal{R}_i)$；新面 $f'$ 通过识别并删除 $f_i,f_j$ 的公共边界边得到，随后处理价 2 顶点（内部价 2 顶点立即删除，边界价 2 顶点仅当到代理距离小于阈值才删）。所有操作仅在**不违反单射约束**时执行。

**合并优先级**：为加速，用 $\mathcal{D}_i$（三角形远少于 $\mathcal{R}_i$）近似精确 $\mathcal{L}^2$：

$$
L^2(f')=\mathcal{L}^2(\mathcal{D}_i,P')+\mathcal{L}^2(\mathcal{D}_j,P'),
$$

$\mathcal{L}^{2,1}$ 替换为 $L^{2,1}(f')=a_i\|\mathbf{n}_i-\mathbf{n}'\|^2+a_j\|\mathbf{n}_j-\mathbf{n}'\|^2$，并组合成无需用户权重的尺度无关度量

$$
E(f')=\left(1+L^2(f')\right)\cdot\left(1+L^{2,1}(f')\right).
$$

| 方法 | 优化策略 | 误差界/保证 | 输出特性 | 主要缺点 |
|---|---|---|---|---|
| Cohen-Steiner | Lloyd 式聚类（全局交替） | 低逼近误差 | 高质量各向异性网格 | 提取可能产生退化三角形与翻折 |
| Marinov 贪心 | 贪心合并 + 单射约束 | 保证无翻折 | 自然多分辨率层级 | 易陷局部最优、需近似误差、实现复杂 |

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/b5a025ae5b57dd7e62dbb0a8df206fe17c8ddf6dcabf0c4030137410b3790491.jpg" alt="图 7.6 — 贪心形状逼近创建的不同细节层次的多分辨率网格层级。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.6 — 贪心形状逼近创建的不同细节层次的多分辨率网格层级。

💡 **图解重点**：四联图从左到右细节递减：最左是接近原始的稠密版本（偏蓝紫色），随后逐级合并区域、三角形数锐减，最右只剩寥寥几个平面代理拼出的极粗版本（米色/奶油色）。fandisk 的台阶与曲面特征在每一级都被保留为干净的平面片。这直观展示了贪心法的"免费"红利——**合并过程天然嵌套**，于是直接得到一套多分辨率表示，且因单射约束每一级都保证无翻折。

</div>


### 7.4 核外方法：面向超大规模网格

当数据太大无法装入主存时，虚拟内存交换会严重拖慢性能，核外算法通过避免对网格部分的随机访问来高效简化。

- **Lindstrom（2000）**：顶点聚类 + QEM 求代表点，只需有限连通性，把网格当作"三角形汤"（每三角形是顶点坐标三元组）单遍处理，用动态哈希表快速定位、聚合金字塔，最后在核内增量构建简化网格。
- **Lindstrom–Silva（2001）**：去掉"输出须装入主存"的限制，用多遍方法，只需与输入/输出规模无关的**常数内存**；代价是更慢但更便宜的磁盘使用（相对前者约 2–5 倍开销）。把每三角形计算 QEM 所需信息写盘，用**外排序**按网格位置排序，再单遍线性扫描求 QEM 与最终顶点位置，并借鉴 Garland–Heckbert 的方案更好保留边界边。
- **Wu–Kobbelt（2004）**：**流式**核外简化，基于边折叠 + QEM，使用**固定大小的活动工作集**，与输入/输出复杂度无关；相比前两者，它能**精确指定输出网格大小**并显式控制拓扑。假设几何流大致预排序（如按某一坐标），空间相干性保证工作集相对总模型很小。简化用**随机多选优化**：随机选一小撮候选边，只折叠 QEM 误差最小者，从而**无需维护全局堆**，大幅降低计算成本。为避免不一致，只能折叠不属于"工作集与核外部分边界"的边；由于无全局连通信息，该边界无法与真实模型边界区分，故真实边界只能在全网格处理完后才简化——对大边界网格是个问题。
- **Isenburg 等（2003）**：引入 **processing sequences**（把网格表示为索引顶点与三角形的固定交错序列），可改善上述核外算法——提升 Lindstrom 聚类的内存效率与质量，并以更高相干性与显式边界信息缩小 Wu–Kobbelt 的工作集。
- **Shafer–Garland（2001）**：把核外顶点聚类与核内迭代简化结合。核心观察（也是随机多选的依据）是**边折叠的精确顺序只在极粗逼近时才重要**，故可把多次边折叠合并为单次顶点聚类得中间网格，再喂给标准贪心简化；两步都用 QEM，并把聚类阶段算出的 QEM 传递给后续迭代折叠，耦合带来显著改进。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/ch07-simplification-and-approximation/294387995114bc3a38d9968aef8b6043c1596d9e629643aeec30d41b46a2428e.jpg" alt="图 7.7 — 流式简化快照：左为尚未处理的输入数据，中为当前核内部分，右为已简化的输出；原始文件恰好从右到左预排序。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 7.7 — 流式简化快照：左为尚未处理的输入数据，中为当前核内部分，右为已简化的输出；原始文件恰好从右到左预排序。

💡 **图解重点**：一个圆柱网格被染成三个色带，清晰呈现流式处理的三阶段——左侧**金黄色**是极密的未处理输入；中间**红/白过渡带**是当前核内活动工作集与处理前沿（红色三角形标出正在折叠的边界区）；右侧**绿色**是已简化的粗网格。由于数据从右到左预排序，空间相干性使中间工作集可以远小于整体模型。这张图把"固定工作集 + 顺序流 + 随机多选免全局堆"的核外思想可视化：内存占用与模型规模解耦，代价是真实边界要等全网格处理完才能简化。

</div>


## 本章小结

**核心公式回顾**：

- QEM 误差：$E(\mathbf{x})=\bar{\mathbf{x}}^T\mathbf{Q}\bar{\mathbf{x}}$，$\mathbf{Q}=\sum_i w_i\,\bar{\mathbf{n}}_i\bar{\mathbf{n}}_i^T$；最优代表点解 $\mathbf{A}\mathbf{x}=\mathbf{b}$，$\mathbf{A}=\sum\mathbf{n}_i\mathbf{n}_i^T$，$\mathbf{b}=\sum\mathbf{n}_i d_i$。
- 误差二次型累加：$\mathbf{Q}_r=\mathbf{Q}_p+\mathbf{Q}_q$，$E_{\mathbf{r}}(\mathbf{r})=\bar{\mathbf{r}}^T\mathbf{Q}_r\bar{\mathbf{r}}$。
- 单边 Hausdorff：$H(\mathcal{A},\mathcal{B})=\max_{\mathbf{a}\in\mathcal{A}}\min_{\mathbf{b}\in\mathcal{B}}\|\mathbf{a}-\mathbf{b}\|$。
- VSA 度量：$\mathcal{L}^2=\int(\mathbf{n}_i^T\mathbf{x}-\mathbf{n}_i^T\mathbf{x}_i)^2\mathrm{d}A$，$\mathcal{L}^{2,1}=\int\|\mathbf{n}(\mathbf{x})-\mathbf{n}_i\|^2\mathrm{d}A$；全局目标 $E(\mathcal{R},\mathcal{P})=\sum_i E(\mathcal{R}_i,P_i)$。
- 贪心合并代理：$\mathbf{n}',\mathbf{x}'$ 取面积加权平均；组合误差 $E(f')=(1+L^2)(1+L^{2,1})$。

**算法/结构选型速查**：

| 维度 | 选项与判断 |
|---|---|
| 范式 | 求快求稳→顶点聚类；求质量→增量折叠；要细分连通性→重采样（第 6 章）；要最小化明确误差→逼近/VSA |
| 拓扑算子 | 保拓扑→Euler 算子（半边折叠最模块化）；改拓扑→顶点收缩（需非流形结构） |
| 合法性 | 折叠前必查 link condition（边界边条件 + one-ring 交集条件） |
| 距离度量 | 预算紧→误差累积；通用→QEM；要锐利上界→Hausdorff |
| 排序 | 距离度量或公平性准则（等边/法向跳变/颜色纹理），模块可替换 |
| VSA | 高质量但可能翻折→Cohen-Steiner；要无翻折 + 多分辨率→Marinov 贪心 |
| 核外 | 单遍聚类→Lindstrom；常数内存→Lindstrom–Silva 外排序；精确输出大小 + 免全局堆→Wu–Kobbelt 流式 |

**关键结论**：增量边折叠 + QEM 是最主流、应用最广的方案；其可逆性支撑渐进传输；公平性准则的模块化设计是构建定制简化工具箱的关键；VSA 与核外方法分别把"形状保真"与"规模可扩展"推到前沿。

## 复习自检清单

- ☐ 能说出顶点聚类、增量简化、重采样、网格逼近四大范式的复杂度、质量与优缺点，并解释为何顶点聚类对精细平面网格是"浪费"的。
- ☐ 能从点到平面距离平方推导出 QEM 的齐次二次型 $\bar{\mathbf{x}}^T\mathbf{Q}\bar{\mathbf{x}}$，并写出最优代表点的最小二乘系统 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 及 $\mathbf{Q}$ 的分块形式。
- ☐ 能区分顶点删除、边折叠、半边折叠三种 Euler 算子的自由度，并解释为何半边折叠使全局优化与局部操作解耦。
- ☐ 能完整陈述边折叠合法的 link condition 两个判据，并指出违反时产生的非流形配置（夹持顶点 / 翻折三角形）。
- ☐ 能比较误差累积、误差二次型、Hausdorff 三种距离度量的代价与误差界性质，并说明 QEM 为何既非严格上界也非严格下界。
- ☐ 能解释公平性准则（等边、法向跳变、颜色/纹理）如何作为可插拔模块影响候选堆排序，以及为何要防止法向夹角接近 $180^\circ$ 的折叠。
- ☐ 能写出 VSA 的 $\mathcal{L}^2$ 与 $\mathcal{L}^{2,1}$ 度量及全局目标式 (7.3)，并对比 Cohen-Steiner Lloyd 聚类与 Marinov 贪心法（单射约束、多分辨率、局部最优风险）的优劣。
- ☐ 能描述三种核外方法（Lindstrom 单遍、Lindstrom–Silva 外排序、Wu–Kobbelt 流式 + 随机多选）的内存特性，并解释流式法为何无需全局堆、以及真实边界为何要最后处理。

---

原书章节：*Polygon Mesh Processing* — **7. Simplification & Approximation**（p.123–142）
