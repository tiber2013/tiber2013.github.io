---
title: "附录 A · 数值计算与稀疏线性系统求解"
chapter: 10
---

# 附录 A · 数值计算与稀疏线性系统求解

<div class="src-note">
本页为《Polygon Mesh Processing》<b>A. Numerics</b>（p.193–214）的<b>中文读书笔记精读</b>，由本地视觉模型结合全书目录与原书插图辅助整理，<b>非原文逐字翻译</b>。原书 © 2010 A K Peters, Ltd.（Botsch 等著，ISBN 978-1-56881-426-1），插图仅作非商业学习研究引用。
</div>

## 本章定位

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/c6b3fa2ef1644b7f8dfe06c3bce5acc618bf9b3ba6392f20f127a38148251d76.jpg" alt="图 A.0 — 附录 A「Numerics」的章节扉页：左侧蓝色衬线字体「NUMERICS」，右侧一条蓝色竖线分隔出巨大的绿色立体字母「A」。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.0 — 附录 A「Numerics」的章节扉页：左侧蓝色衬线字体「NUMERICS」，右侧一条蓝色竖线分隔出巨大的绿色立体字母「A」。

💡 **图解重点**：这是全书的收官附录，也是前面所有章节的「工程地基」。第 4 章的光顺、第 5 章的共形参数化、第 9 章的变形，最终都要落到「解一个大型稀疏线性方程组 $\mathbf{Ax}=\mathbf{b}$」上；本附录系统回答三个问题：这类系统为什么是稀疏对称正定（spd）的、有哪些数据结构与求解算法可选、以及在实际网格规模下它们的性能与内存代价如何权衡。前置依赖是第 3 章的余切离散与第 7 章的网格简化（多重网格粗化要用），学完本附录后，读者应具备为具体几何处理任务挑选求解器（CG / 多重网格 / 稀疏 Cholesky / 稀疏 LU）的工程判断力。

</div>


## 本章要点

- **几何处理中的 Laplace/双 Laplace 系统天然具备三大好性质**：稀疏（每行约 7 个非零元，$\mathbf{L}^2$ 约 19 个）、可通过把对角阵 $\mathbf{D}$ 移到右端而对称化、加入 Dirichlet 约束后（乘 $(-1)^k$）正定——因此可以调用最高效的 spd 专用求解器。
- **数据结构上**，Triplet（COO）格式灵活但冗余，适合组装阶段；CRS/CCS 格式紧凑且矩阵-向量乘高效，是数值库的主流；实践中常先建 Triplet 再转 CRS。
- **迭代法谱系**：Jacobi/Gauss-Seidel 实现最简单但收敛慢（只消高频误差）；共轭梯度（CG）把复杂度降到 $O(n^2)$，收敛受条件数 $\kappa(\mathbf{A})$ 支配；多重网格通过粗细网格层级把复杂度降到 $O(n)$，但实现与调参困难。
- **直接法谱系**：稀疏 Cholesky 分解 $\mathbf{A}=\mathbf{LL}^T$ 配合矩阵重排序（RCM、最小度、嵌套剖分）可把填元压到 $O(n)$ 量级，从而获得与多重网格同阶的线性复杂度，且**无需任何迭代调参**、对多右端项极其友好。
- **重排序是稀疏直接法的灵魂**：同一个 500×500 矩阵，原始编号下 $\mathbf{L}$ 有 36k 个非零元，最小度排序后仅 6.2k——非零元数量直接决定分解与回代的时间。
- **实测结论（3.0 GHz Pentium4）**：对 Laplacian 系统，稀疏 Cholesky 总时间与求解时间均最优；对双 Laplacian 系统，CG 在大系统上不收敛、稀疏 LU 因选主元而填元爆炸甚至失败，只有多重网格与 Cholesky 稳健可用。
- **交互式应用（每帧解多个右端项）中，直接法优势被进一步放大**：分解一次预计算后，每帧只需 $O(n\beta)$ 的前代/回代，500k 未知量下三次求解仅约 1.7 秒，而 CG 需 47 秒。
- **内存是另一维权衡**：多重网格内存低（约 1 GB @500k），Cholesky 内存高（双 Laplacian 约 1.2 GB @500k），超大高阶系统上直接法可能受限于 RAM。

## 核心内容与图文精讲

### A.1 从 Poisson/Laplace 方程到稀疏 SPD 系统

第 3 章给出的余切离散在顶点 $v_i$ 处把 Laplace-Beltrami 算子写成一环邻域的线性组合：

$$
\Delta f(v_i) = w_i \sum_{v_j \in \mathcal{N}_1(v_i)} w_{ij}\left(f(v_j) - f(v_i)\right),
$$

其中取余切权重时 $w_i = \frac{1}{2A_i}$，$w_{ij} = \cot\alpha_{i,j} + \cot\beta_{i,j}$。把所有顶点的函数值与 Laplacian 堆成向量，即得矩阵形式 $\Delta \mathbf{f} = \mathbf{L}\mathbf{f}$，其中 $\mathbf{L} = \mathbf{DM}$：$\mathbf{D} = \mathrm{diag}(w_1,\dots,w_n)$ 是顶点权重对角阵，$\mathbf{M}$ 是对称的边权矩阵（对角元 $m_{i,i} = -\sum_{v_k \in \mathcal{N}_1(v_i)} w_{ik}$，非对角元 $m_{i,j} = w_{ij}$ 当 $v_j$ 在 $v_i$ 的一环内）。高阶算子递归定义 $\Delta^k f(v_i) = w_i \sum_j w_{ij}(\Delta^{k-1}f(v_j) - \Delta^{k-1}f(v_i))$，矩阵表示就是 $\mathbf{L}^k = (\mathbf{DM})^k$，于是求解 $\Delta^k f = b$ 等价于解线性系统

$$
\mathbf{L}^k \mathbf{x} = \mathbf{b}. \tag{A.1}
$$

选求解器之前必须分析 $\mathbf{L}^k$ 的三个性质：

- **稀疏性**：$\Delta f(v_i)$ 只依赖一环邻域，三角网格平均每顶点 6 个邻居，故 $\mathbf{L}$ 每行约 7 个非零元；10k 顶点的网格非零元占比仅约 0.07%。双 Laplacian $\mathbf{L}^2$ 每行约 19 个非零元，仍然很稀疏。
- **对称性**：$\mathbf{L} = \mathbf{DM}$ 因左乘对角阵而不对称，但把最左边的 $\mathbf{D}$ 移到右端即可对称化：

$$
\mathbf{M}(\mathbf{DM})^{k-1}\mathbf{x} = \mathbf{D}^{-1}\mathbf{b}. \tag{A.2}
$$

- **正定性**：施加 Dirichlet 约束（固定约束顶点 $v_i \in \mathcal{C}$ 的值）时，把对应列搬到右端（$\mathbf{b} \gets \mathbf{b} - x_i \mathbf{a}_i$）并删去对应行；行列同时删除保持对称性。约束后的 Laplacian 可证为负定（Pinkall & Polthier '93），乘 $-1$ 即得正定。

三条合起来，高阶 Laplacian 系统可改写为

$$
(-1)^k \mathbf{M}(\mathbf{DM})^{k-1}\mathbf{x} = (-1)^k \mathbf{D}^{-1}\mathbf{b},
$$

这是一个**稀疏、对称、正定（spd）**系统。作者还强调：网格处理中大量其他矩阵也具备同样性质——例如最小二乘正规方程 $\mathbf{A}^T\mathbf{A}\mathbf{x} = \mathbf{A}^T\mathbf{b}$ 也是 spd 的；PDE 离散因导数只依赖局部邻域而天然稀疏。这一节的全书意义在于：**它论证了几何处理的核心计算问题恰好落在数值线性代数「最好办」的那一类上**，后续所有求解器的选择都以此为前提。

### A.2 稀疏矩阵的数据结构：Triplet 与 CRS/CCS

数据结构设计有两个目标：**紧凑存储**与**高效矩阵-向量乘** $\mathbf{y}=\mathbf{Ax}$。原书用一个小例子贯穿讲解：

$$
\mathbf{A} = \begin{bmatrix} 0.0 & 1.1 & 0.0 & 0.0 \\ 2.2 & 0.0 & 3.3 & 4.4 \\ 0.0 & 5.5 & 0.0 & 6.6 \\ 0.0 & 7.7 & 8.8 & 9.9 \end{bmatrix}. \tag{A.3}
$$

**Triplet（COO/TRIAD）格式**：只存非零元，用三个等长数组 `i[]`（行号）、`j[]`（列号）、`v[]`（值）各存 NNZ 个元素。矩阵 (A.3) 表示为 `i[] = [0,1,1,1,2,2,3,3,3]`，`j[] = [1,0,2,3,1,3,1,2,3]`，`v[] = [1.1,2.2,3.3,4.4,5.5,6.6,7.7,8.8,9.9]`。矩阵-向量乘就是对所有非零元做累加 `y[A.i[k]] += A.v[k]*x[A.j[k]]`。缺点是 `i[]` 冗余存储行号，因此数值库中一般只在**读入文件、组装矩阵**的初始阶段使用。

**CRS（压缩行存储）格式**：三个数组——`v[]` 存值、`colind[]` 存列号、`rowptr[]` 存每行在 `v[]/colind[]` 中的起止位置。上例中 `rowptr[] = [0,1,4,6,9]`。常见实现技巧是加一个哨兵（sentry）`rowptr[n] = nnz`，避免矩阵乘中对最后一行做特判。矩阵乘按行遍历：`for k in [rowptr[i], rowptr[i+1]): y[i] += v[k]*x[colind[k]]`。其转置变体即 CCS/CCS（压缩列存储）。

CRS 的常见变体：对称矩阵只存下三角；对角元单独存一个数组以方便实现 Jacobi 对角预条件；**块 CRS（BCRS）**把矩阵分块后以块为单位存 `v[]`，利于 SSE 等扩展指令集与 GPU 实现（Buatois et al. '09）。CRS 的代价是「刚性」：要么逐行生成矩阵，要么先遍历一遍网格统计非零元个数再填。因此工程上的标准流程是：**先用 Triplet 组装，再用高效转换例程（如 Davis '06）转成 CRS**；OpenNL 库则提供了每行动态数组的折中方案，效率略低但更灵活。

### A.3 迭代求解器：从 Jacobi 到共轭梯度与多重网格

迭代法生成逼近序列 $\mathbf{x}^{(0)}, \mathbf{x}^{(1)}, \dots \to \mathbf{x}^*$。误差 $\mathbf{e}^{(k)} = \mathbf{x}^* - \mathbf{x}^{(k)}$ 不可知，用残差 $\mathbf{r}^{(k)} = \mathbf{b} - \mathbf{Ax}^{(k)}$ 估计，二者满足 $\mathbf{Ae}^{(k)} = \mathbf{r}^{(k)}$，故 $\|\mathbf{e}^{(k)}\| \le \|\mathbf{A}^{-1}\|\,\|\mathbf{r}^{(k)}\|$。实践中以 $\|\mathbf{Ax}^{(k)} - \mathbf{b}\| < \epsilon$ 为停机准则，并设最大迭代数 $k_{\max}$ 防止数值不收敛时死循环。

**Jacobi 与 Gauss-Seidel**：把 $\mathbf{Ax}=\mathbf{b}$ 逐行解出 $x_i$。Jacobi 用旧值更新：$x_i^{(k+1)} = \frac{1}{a_{i,i}}(b_i - \sum_{j\ne i} a_{i,j} x_j^{(k)})$；Gauss-Seidel 立即使用本轮新值：求和拆成 $j&lt;i$ 用 $x_j^{(k+1)}$、$j&gt;i$ 用 $x_j^{(k)}$。Gauss-Seidel 只需一份解向量（原地覆盖），但依赖变量顺序、本质串行；Jacobi 与顺序无关、易并行。两者都要求对角元非零，且**对角占优** $\left|a_{i,i}\right| > \sum_{j\ne i}|a_{i,j}|$ 是收敛的充分条件。它们实现极简（甚至不需要稀疏矩阵结构），但只快速消除误差高频分量，误差一旦变光滑迭代就停滞——**超过几千顶点的网格就不该用了**。

**共轭梯度（CG）**：解 $\mathbf{Ax}=\mathbf{b}$ 等价于最小化二次型

$$
\Phi(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T\mathbf{Ax} - \mathbf{b}^T\mathbf{x}.
$$

朴素梯度下降在 $\Phi$ 的陡峭山谷中走锯齿路径，收敛速度由条件数

$$
\kappa(\mathbf{A}) = \lambda_{\max}(\mathbf{A})/\lambda_{\min}(\mathbf{A}) \tag{A.4}
$$

支配。CG 沿一组 $\mathbf{A}$-共轭（$\mathbf{p}^{(j)T}\mathbf{A}\mathbf{p}^{(i)}=0,\ i\ne j$）的搜索方向依次最小化 $\Phi$，即在第 $k$ 步于 Krylov 空间 $\mathcal{K}^{(k)} = \mathrm{span}\{\mathbf{p}^{(0)},\dots,\mathbf{p}^{(k-1)}\}$ 上取最优（式 A.5）。算法只需常驻一个搜索方向：

```text
初始化 k=0, r⁽⁰⁾ = p⁽⁰⁾ = Ax⁽⁰⁾ − b
while (‖Ax⁽ᵏ⁾ − b‖ > ε) and (k < k_max)
    α = (r⁽ᵏ⁾·r⁽ᵏ⁾) / (p⁽ᵏ⁾·A p⁽ᵏ⁾)
    x⁽ᵏ⁺¹⁾ = x⁽ᵏ⁾ + α p⁽ᵏ⁾
    r⁽ᵏ⁺¹⁾ = r⁽ᵏ⁾ − α A p⁽ᵏ⁾
    β = (r⁽ᵏ⁺¹⁾·r⁽ᵏ⁺¹⁾) / (r⁽ᵏ⁾·r⁽ᵏ⁾)
    p⁽ᵏ⁺¹⁾ = r⁽ᵏ⁺¹⁾ + β p⁽ᵏ⁾
    k = k + 1
```

由于 $\mathcal{K}^{(k)}$ 嵌套，误差单调下降，至多 $n$ 步（忽略舍入）得精确解。每步开销由稀疏矩阵乘主导（$O(n)$），总复杂度最坏 $O(n^2)$。预条件很关键——作者实验发现对 Laplacian 系统，简单的对角 Jacobi 预条件往往就够用。但 CG 仍太慢，无法在大型病态系统上及时给出足够精确的解，这引出了多重网格。

**多重网格（Multigrid）**：迭代法（又称光滑器/松弛法）快速衰减误差高频、对光滑低频误差无能为力；多重网格构建粗细网格层级 $\mathcal{M}_0 \supset \mathcal{M}_1 \supset \dots \supset \mathcal{M}_k$，利用「细网格上的低频误差在粗网格上是高频」这一观察，把残差经限制算子 $\mathbf{R}_1$ 传到低层，解误差方程 $\mathbf{A}_1\mathbf{e}_1 = \mathbf{r}_1 = \mathbf{R}_1\mathbf{r}_0$，再经延拓算子 $\mathbf{P}_1$ 插回细层修正 $\mathbf{x}_0 \gets \mathbf{x}_0 + \mathbf{P}_1\mathbf{e}_1$，最后用少量 Jacobi 后光滑去掉延拓引入的高频误差。递归形式为

$$
\Phi_i = \mathbf{S}_\mu \mathbf{P}_{i+1}\Phi_{i+1}\mathbf{R}_{i+1}\mathbf{S}_\lambda,\quad i = 0,\dots,k-1,\qquad \Phi_k = \mathbf{A}_k^{-1}\mathbf{b},
$$

其中 $\mathbf{S}_\lambda,\mathbf{S}_\mu$ 分别是 $\lambda$ 次预光滑与 $\mu$ 次后光滑，最粗层用任意求解器直接解小系统。一次完整递归称为一个 **V-cycle**。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/d25fcaba049486e6e60d93a9edca39abdd0b6a4ec78069d0d69e1b1bb16af6f4.jpg" alt="图 A.1 — 三种多重网格策略在层级 $\mathcal{M}_0$（顶）到 $\mathcal{M}_3$（底）上的访问路径示意：左为 V-cycle，中为每层做一次 V-cycle 的全多重网格（full multigrid），右为级" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.1 — 三种多重网格策略在层级 $\mathcal{M}_0$（顶）到 $\mathcal{M}_3$（底）上的访问路径示意：左为 V-cycle，中为每层做一次 V-cycle 的全多重网格（full multigrid），右为级联多重网格（cascading multigrid）。

💡 **图解重点**：左图是一条干净的「V」字折线：从最细层 $\mathcal{M}_0$ 一路下降到最粗层 $\mathcal{M}_3$ 再折回，每层被访问两次；中图是「W」形锯齿：从最粗层开始逐层向上，每上一层都做一次小 V-cycle，路径反复穿越多个层级；右图则是一条近乎笔直的斜线——从底部大实心点（最粗层 $\mathcal{M}_3$，先精确求解）出发，每层只做少量迭代就升到更细一层，**每层只被访问一次**。这张图直观解释了为什么级联多重网格有实现优势：一旦某层算完就不再回头参与计算，该层数据可以立即丢弃，内存与实现都更简单。

</div>


**嵌套迭代与级联策略**：迭代法在初值足够接近解时非常高效，于是可从最粗层精确解出发，把延拓解 $\mathbf{P}_k\mathbf{x}_k^*$ 作为上一层迭代的初值，逐层向上。每层用什么迭代器？典型做法是每层做一两次 V-cycle（即全多重网格）；也可以完全避开 V-cycle，每层用 Jacobi 或 CG 等光滑器，但迭代数应按 $m_i = m\gamma^i$ 从粗到细指数递减（Bornemann & Deuflhard '96），这就是级联多重网格。

**网格上的层级构建**：计算域是不规则三角网格而非规则 2D/3D 网格，粗化用第 7 章的网格简化技术。要点有二：(1) 按边长递增顺序删边，使各层边长均匀、三角形长宽比有界，保证数值稳健性；(2) 每层只删除一个**极大独立集**（被删顶点之间互不相连）。由于层数是 $O(\log n)$，全多重网格与级联多重网格都达到 $O(n)$ 渐近复杂度，优于非层级迭代法的 $O(n^2)$。**但多重网格的主要痛点在工程侧**：层级构建、层间限制/延拓算子、专用预条件器都要精心设计，每层迭代次数只能靠经验调参——这正是作者转而推荐稀疏直接法的动机。

### A.4 稀疏直接 Cholesky 求解器：分解、带宽与重排序

直接法把 $\mathbf{A}$ 分解为结构更简单的矩阵之积。对 spd 系统，Cholesky 分解 $\mathbf{A} = \mathbf{LL}^T$ 是最优选择：

$$
\mathbf{Ax} = \mathbf{b} \iff \mathbf{LL}^T\mathbf{x} = \mathbf{b} \iff \begin{cases} \mathbf{Ly} = \mathbf{b}, \\ \mathbf{L}^T\mathbf{x} = \mathbf{y}, \end{cases}
$$

两次三角回代（前代+回代）即可。相比 LU，Cholesky 利用了对称性，且正定性保证数值上非常稳健；分解一次后可极高效地解多个右端项，且**没有任何需要按问题调的参数**（对比迭代法的迭代次数），唯一的自由度是矩阵重排序。

坏消息是：朴素 Cholesky 分解复杂度 $O(n^3)$、回代 $O(n^2)$。书中给了一个惊人的换算：$n=100$ 的系统在现代计算机上解一次约 0.01 秒，按立方复杂度外推，$n=10^6$ 需要 **10 个世纪**！即使 $\mathbf{A}$ 高度稀疏，朴素分解也不利用稀疏性，因子 $\mathbf{L}$ 一般是稠密的（所有稠密分解——LU、QR、SVD——都是立方复杂度）。

好消息是：**Cholesky 分解保持带宽**。带宽定义为

$$
\beta(\mathbf{A}) = \max_{i,j}\{|i-j| : a_{i,j} \ne 0\},
$$

即非零元离对角线的最大距离，且 $\beta(\mathbf{L}) \le \beta(\mathbf{A})$——填元（fill-in，$l_{i,j}\ne 0$ 但 $a_{i,j}=0$ 的元素）只会出现在对角线附近的带状区域内。利用这一点，分解与回代复杂度分别降为 $O(n\beta^2)$ 与 $O(n\beta)$（George & Liu '81）。更精细的界是分解还保持「包络」（envelope，每行的前导零结构）。**若 $\mathbf{L}$ 的非零元总数是 $O(n)$（带宽或包络宽度为小常数），直接法就达到与多重网格相同的 $O(n)$ 复杂度！**

于是问题变成：网格 Laplacian 系统稀疏但没有带状结构，怎么办？答案是对称的行列置换——等价于**重新编号网格顶点**——来最小化包络与填元。最优重排是 NP 完全问题，但有多种实用启发式，全部作用于无向邻接图 $\mathrm{Adj}(\mathbf{A})$（$a_{i,j}\ne 0$ 则节点 $i,j$ 连边）：

- **Cuthill-McKee / 逆 Cuthill-McKee（RCM）**：从起始节点出发在邻接图上做贪心广度优先遍历重编号，再把置换反转进一步改善，目标是压缩带宽。
- **最小度（Minimum Degree）**：利用 $\mathbf{L}$ 的非零结构可由 $\mathbf{A}$ 的结构（即 $\mathrm{Adj}(\mathbf{A})$）符号推导这一事实，通过图的消元解释显式最小化填元。它不产生带状结构，但通常非零元更少、性能更高。
- **嵌套剖分（Nested Dissection）**：基于图分割——找一小撮分离节点，删除后把图分成两个大致等大的连通分量，矩阵随之呈现「两个大对角块 + 分隔行」的分块结构，递归进行。除了显著减少填元，分块结构还**天然支持分解与求解的并行化**。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/41a7a9d0a0c2a9286bbd19790e795ed44a9b0776478dd56aef824f36c0e6075b.jpg" alt="图 A.2 — 一个 500×500 矩阵 $\mathbf{A}$（对应不规则三角网格上的 Laplacian 系统）及其 Cholesky 因子 $\mathbf{L}$ 的非零模式，四种编号方案（原始、逆 Cuthill-McKee、" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.2 — 一个 500×500 矩阵 $\mathbf{A}$（对应不规则三角网格上的 Laplacian 系统）及其 Cholesky 因子 $\mathbf{L}$ 的非零模式，四种编号方案（原始、逆 Cuthill-McKee、最小度、嵌套剖分）下 $\mathbf{L}$ 的非零元个数分别为 36k、14k、6.2k、7.1k。

💡 **图解重点**：四行对比极具冲击力。**第一行（Original）**：$\mathbf{A}$ 的非零元看似随机散布、只有对角线附近略密，但因子 $\mathbf{L}$ 的下三角几乎被「涂黑」，右下角尤其稠密——填元灾难，NNZ($\mathbf{L}$)=36k。**第二行（RCM）**：$\mathbf{A}$ 被压缩成紧贴对角线的一条窄带，$\mathbf{L}$ 同样只剩细带，NNZ 降到 14k——带宽最小化的直观效果。**第三行（最小度）**：$\mathbf{A}$ 依旧散布，但 $\mathbf{L}$ 的非零元呈稀疏散点、集中在右下角小块，NNZ 仅 6.2k，是四者中最少——显式最小化填元的威力。**第四行（嵌套剖分）**：$\mathbf{A}$ 与 $\mathbf{L}$ 都呈现清晰的分块对角结构（块间由分隔行/列相连），NNZ=7.1k，略多于最小度，但分块结构可并行。结论：重排序能把直接法的非零元数量压低近 6 倍，这是稀疏直接法可行性的根本保障。

</div>


高效实现有公开库：**TAUCS**（Toledo et al. '03）与 **CHOLMOD**（Chen et al. '08）。

### A.5 非对称不定系统：CGSQ、BiCG、GMRES 与稀疏 LU

当对称性或正定性不成立时，Cholesky 与 CG 都不能用。原书给出替代方案清单：

- **CGSQ**：对正规方程 $\mathbf{A}^T\mathbf{A}\mathbf{x} = \mathbf{A}^T\mathbf{b}$ 跑 CG。但条件数被平方（式 A.4），数值稳定性差，一般不适用。
- **BiCG（双共轭梯度）**：构造等价对称系统 $\begin{bmatrix} \mathbf{Id} & \mathbf{A} \\ \mathbf{A}^T & \mathbf{0}\end{bmatrix}\binom{\mathbf{0}}{\mathbf{x}} = \binom{\mathbf{b}}{\mathbf{0}}$ 后跑 CG。多数情况有效，但**无理论收敛保证**，病态系统下残差非单调、极不规则。
- **GMRES**：单调收敛且有保证，但每轮迭代计算量与内存都在增长。
- **BiCGStab（稳定双共轭梯度）**：BiCG 与 GMRES 的折中，收敛平滑、效率与实现难度都不错，早期参数化方法（Floater '97）即用它。

直接法方面，一般矩阵改用 **LU 分解** $\mathbf{A}=\mathbf{LU}$，同样两次三角回代：$\mathbf{Ly}=\mathbf{b}$、$\mathbf{Ux}=\mathbf{y}$。与 Cholesky 的关键区别是：**(部分)行/列选主元（pivoting）对数值稳健性至关重要**。LU 同样保持带宽与包络，最小度等重排技术也适用；但稀疏 LU 中「重排置换」与「选主元置换」两类置换无法分开处理，必须在稳定性与填元最小化之间权衡，分解因此更复杂。高效实现：**SuperLU**（Demmel et al. '99）与 **UMFPACK**（Davis '04）。

### A.6 实测性能对比：Laplacian 与双 Laplacian 系统

作者在 3.0 GHz Pentium4 / Linux 上对比四种求解器：

- **CG**：gmm++ 库的共轭梯度，用不完全 $\mathbf{LDL}^T$ 分解做预条件；
- **MG**：Botsch & Kobbelt '04a 的级联多重网格，用 SSE 指令同时解最多 4 个右端项；
- $\mathbf{LL^T}$：TAUCS 库的稀疏 Cholesky，嵌套剖分重排序；
- **LU**：SuperLU 稀疏 LU 分解（尽管系统本身是 spd，仍拿来对比）。

每个求解器给三列时间：**Setup**（算余切权重、建矩阵结构，MG 需逐层做）/ **Precomputation**（CG 的预条件、MG 的网格粗化层级、直接法的重排序+分解）/ **Solution**（对 $x,y,z$ 三个分量的三个右端项各解一次）。迭代法停机准则被设为与直接法结果可比（残差允许高一个数量级）。

**Laplacian 系统 $\Delta\mathbf{x}=\mathbf{b}$（10k–50k 与 100k–500k 未知量）**：

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/7c4b11e48f27e37bba6a845a7e4c4a89296e916cbd09046c0569169798b7f276.jpg" alt="图 A.3（上）— Laplacian 系统 10k–50k 规模下四种求解器的总时间（setup+预计算+三次求解之和）随矩阵维度的变化。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.3（上）— Laplacian 系统 10k–50k 规模下四种求解器的总时间（setup+预计算+三次求解之和）随矩阵维度的变化。

💡 **图解重点**：四条曲线从 10k 处就分层明显：点线 CG 最陡，50k 时已冲到约 10.7 秒；点划线 MG 约 5.5 秒；虚线 LU 约 3.3 秒；实线 $\mathbf{LL^T}$ 最低，仅约 1.6 秒。小规模下 CG 的预计算（不完全分解）开销就已远超直接法的重排+分解，且增长最快——**只要系统规模上到万级，直接法在总时间上全面占优**。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/06832de18e8e2e5c33dc782c7f57e78d11835d456c92fb09b4b506cea3bc280f.jpg" alt="图 A.3（下）— Laplacian 系统 100k–500k 规模下的总时间对比。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.3（下）— Laplacian 系统 100k–500k 规模下的总时间对比。

💡 **图解重点**：CG（点线）继续恶化到 500k 时约 140 秒；MG（点划线）约 55 秒；LU（虚线）与 MG 在 300k 附近交叉后被 LU 反超，500k 时约 75 秒——**LU 的选主元导致填元随规模加速膨胀**；$\mathbf{LL^T}$（实线）依然最低，约 23 秒。这张图是「稀疏 Cholesky 是 spd 系统首选」这一全书核心推荐的最直接证据。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/812e4be45b5daaed2c588264a0b9440b10290478aae32f09d78f4c1127792c59.jpg" alt="图 A.4（上）— Laplacian 系统 10k–50k 下仅计三次求解（对应交互式应用的每帧成本）的时间。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.4（上）— Laplacian 系统 10k–50k 下仅计三次求解（对应交互式应用的每帧成本）的时间。

💡 **图解重点**：只看求解列时格局变化：LU（虚线）最低（50k 时约 0.10 秒），$\mathbf{LL^T}$（实线）紧随其后（约 0.15 秒），二者几乎重合于底部；MG 约 0.57 秒，CG 约 0.98 秒。**分解预计算完成后，直接法的每帧回代成本比多重网格低约 4 倍**——这正是「同一系统、每帧换边界约束」的交互场景（如实时变形）中直接法胜出的原因。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/0736e69083a2c6754d70168673acd671a2ff11839db82703b0a3b9a6573ad08b.jpg" alt="图 A.4（下）— Laplacian 系统 100k–500k 下仅计三次求解的时间。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.4（下）— Laplacian 系统 100k–500k 下仅计三次求解的时间。

💡 **图解重点**：CG（点线）飙到约 47 秒，MG（点划线）约 5.6 秒，而 LU 与 $\mathbf{LL^T}$ 两条线在底部几乎重叠（约 1.5–1.7 秒）。规模越大，直接法「一次分解、多次回代」的摊销优势越夸张：500k 未知量下每帧三次求解，直接法比 CG 快近 30 倍。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/298ac478bcae2c57c66d4c823b4fa514167fae70d5f7e661cc0af35bd1005d94.jpg" alt="表 A.1 — Laplacian 系统 $\Delta\mathbf{x}=\mathbf{b}$（10k–50k 与 100k–500k 自由顶点）四种求解器的「setup / 预计算 / 三次求解」三列计时明细。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：表 A.1 — Laplacian 系统 $\Delta\mathbf{x}=\mathbf{b}$（10k–50k 与 100k–500k 自由顶点）四种求解器的「setup / 预计算 / 三次求解」三列计时明细。

💡 **图解重点**：细读表格可提炼三条规律：(1) **setup 列**四者接近（都是算余切权重建矩阵），说明差异全在预计算与求解；(2) **预计算列**中 $\mathbf{LL^T}$ 始终最小（500k 时 17.4 秒 vs LU 的 68.4 秒、CG 的 87.3 秒），验证 Cholesky 无需选主元、优化空间大；(3) **求解列**中 LU 与 $\mathbf{LL^T}$ 同处 0.01–1.74 秒量级，而 CG 在 500k 时高达 47.4 秒。另外注意 CG 的预计算列（不完全 $\mathbf{LDL}^T$）在大规模下急剧增长，作者指出**若去掉预条件，CG 在大系统上根本不收敛**。

</div>


**双 Laplacian 系统 $\Delta^2\mathbf{x}=\mathbf{b}$**：矩阵 setup 更复杂、条件数被平方、每行非零元从约 7 涨到约 19。

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/b365c2dfad791aa2ded8000e304055761364293712605559856be7bf4ac3ae85.jpg" alt="图 A.5（上）— 双 Laplacian 系统 10k–50k 规模下的总时间对比。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.5（上）— 双 Laplacian 系统 10k–50k 规模下的总时间对比。

💡 **图解重点**：与 Laplacian 情形相比排序大洗牌：点线 CG 最慢（50k 时约 44 秒，条件数平方后迭代数暴涨）；这次是**虚线 LU 第二慢**（约 25 秒，选主元在更稠密的 $\mathbf{L}^2$ 上填元更凶）；点划线 MG 约 9.5 秒；实线 $\mathbf{LL^T}$ 约 4.5 秒仍最优。高阶系统放大了各方法的稳健性差异。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/75a6e5913514a4c4396f923fa2653e77735f41c21251c9e0cfd43afc35e63513.jpg" alt="图 A.5（下）— 双 Laplacian 系统 100k–500k 规模下的总时间对比（图例中只剩 MG 与 $\mathbf{LL^T}$）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.5（下）— 双 Laplacian 系统 100k–500k 规模下的总时间对比（图例中只剩 MG 与 $\mathbf{LL^T}$）。

💡 **图解重点**：图例里 **CG 与 LU 消失了**——对应表 A.2 中的「—」：CG 在 100k 以上不收敛，稀疏 LU 在 200k 以上分解失败。只剩两条线：MG（点划线）500k 时约 88 秒，$\mathbf{LL^T}$（实线）约 77 秒，两者都呈清晰的线性增长。**在高阶系统上，能用的求解器只剩多重网格与稀疏 Cholesky 两个**，这是选型时的硬约束。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/b67869fb02288f2ad1226ef0a3a66c386e6d0e858d78b6310e0e6ea86229311e.jpg" alt="图 A.6（上）— 双 Laplacian 系统 10k–50k 下仅计三次求解的时间。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.6（上）— 双 Laplacian 系统 10k–50k 下仅计三次求解的时间。

💡 **图解重点**：CG（点线）在 40k 处冲到约 10.6 秒的峰值后回落到约 9 秒——残差准则下的非单调行为，是迭代法在病态系统上不可预测的典型症状；MG（点划线）约 2.3 秒；LU（虚线）约 0.26 秒与 $\mathbf{LL^T}$（实线）约 0.28 秒在底部几乎重合。直接法的每帧成本优势在高阶系统上依然成立。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/e063d707a9e7b4987451f932309bcfc0e22f9c38403b22ddd0acc0c242b837a8.jpg" alt="图 A.6（下）— 双 Laplacian 系统 100k–500k 下仅计三次求解的时间（仅 MG 与 $\mathbf{LL^T}$ 可用）。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：图 A.6（下）— 双 Laplacian 系统 100k–500k 下仅计三次求解的时间（仅 MG 与 $\mathbf{LL^T}$ 可用）。

💡 **图解重点**：MG（点划线）三次求解从 100k 的约 4 秒涨到 500k 的约 23.4 秒，且曲线在中段（200k–300k）明显变陡；$\mathbf{LL^T}$（实线）从约 0.6 秒线性涨到约 3.6 秒。**交互应用中每帧成本相差约 6.5 倍**，且 Cholesky 的线性增长更平缓可预测。

</div>


<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/appendix-a-numerics/e802bf0e4e16f9c4a696ed019156a6f106be47f749a4367f4224740bfc75ac2a.jpg" alt="表 A.2 — 双 Laplacian 系统 $\Delta^2\mathbf{x}=\mathbf{b}$（10k–50k 与 100k–500k 自由顶点）四种求解器的三列计时明细；大系统下 CG 与 LU 以「—」标记失败。" loading="lazy" />
</figure>

<div class="fig-note">

**图注**：表 A.2 — 双 Laplacian 系统 $\Delta^2\mathbf{x}=\mathbf{b}$（10k–50k 与 100k–500k 自由顶点）四种求解器的三列计时明细；大系统下 CG 与 LU 以「—」标记失败。

💡 **图解重点**：表中「—」是本章最重要的工程警示：CG 从 100k 起全部失败，LU 从 200k 起分解失败，只有 MG 与 $\mathbf{LL^T}$ 全程可用。同时注意 $\mathbf{LL^T}$ 的预计算列随规模线性增长（100k:7.29 → 500k:60.4 秒），与每行非零元约 19 个的稠密度成正比；而 MG 的预计算（网格粗化）反而很小（8–40 秒），其成本主要转移到求解列——**两种 $O(n)$ 方法的成本在 setup/预计算/求解之间的分配方式截然不同**，这直接影响「一次性求解」还是「反复求解」场景下的选型。

</div>


**内存与总结论**：多重网格的内存主要由各层级网格决定；Cholesky 的内存则显著依赖矩阵稀疏度。最大例子（500k 未知量）上，MG 对 Laplacian/双 Laplacian 系统分别耗约 1 GB / 1.1 GB，而 Cholesky 分别约 600 MB / 1.2 GB——**超大高阶系统上直接法可能因 RAM 不足而失败，多重网格仍能工作**。总体结论：稀疏直接求解器是多重网格的有力替代，所有实验中稀疏 Cholesky 都比 MG 快，多右端项场景下优势更大。此外还有 out-of-core 稀疏直接法（Meshar et al. '06）可在控制内存占用的同时保留直接法效率；OpenNL 库可作为这些稀疏求解器的统一前端。

## 本章小结

**核心公式速查**：

- 余切 Laplacian：$\Delta f(v_i) = w_i\sum_j w_{ij}(f(v_j)-f(v_i))$，$w_i = \frac{1}{2A_i}$，$w_{ij} = \cot\alpha_{ij}+\cot\beta_{ij}$；$\mathbf{L}=\mathbf{DM}$，$\mathbf{L}^k=(\mathbf{DM})^k$。
- SPD 化：$(-1)^k\mathbf{M}(\mathbf{DM})^{k-1}\mathbf{x} = (-1)^k\mathbf{D}^{-1}\mathbf{b}$（移 $\mathbf{D}$ 到右端 + 约束消行消列 + 乘 $(-1)^k$）。
- CG 目标函数 $\Phi(\mathbf{x})=\frac12\mathbf{x}^T\mathbf{Ax}-\mathbf{b}^T\mathbf{x}$；条件数 $\kappa(\mathbf{A})=\lambda_{\max}/\lambda_{\min}$。
- Cholesky：$\mathbf{A}=\mathbf{LL}^T$，两次三角回代；带宽 $\beta(\mathbf{A})=\max\{|i-j|:a_{ij}\ne 0\}$，$\beta(\mathbf{L})\le\beta(\mathbf{A})$；复杂度分解 $O(n\beta^2)$、回代 $O(n\beta)$。

**求解器选型对照表**（原书表 A.3 + 实测补充）：

| 方法 | 复杂度 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|---|
| Jacobi/GS | 每迭代 $O(n)$ | 实现极简、低内存 | 收敛慢，>几千顶点不可用 | 教学、极小规模 |
| CG（+预条件） | 最坏 $O(n^2)$ | 实现简单、低内存 | 性能低，病态/高阶大系统不收敛 | 中小规模、内存受限 |
| 多重网格 | $O(n)$ | 高效、低内存（500k 约 1 GB） | 实现难、调参难 | 超大系统、内存受限、单次求解 |
| 稀疏 Cholesky | $O(n\beta^2)$ 分解 + $O(n\beta)$ 回代 | 高效、无参数、多右端项摊销佳、公开库（TAUCS/CHOLMOD） | 内存高（双 Laplacian 500k 约 1.2 GB）、实现复杂 | spd 系统首选，尤其交互式多右端项 |
| 稀疏 LU（SuperLU/UMFPACK） | 类似 | 适用非对称 | 选主元致填元多，双 Laplacian 大系统失败 | 非对称不定系统 |

**非对称不定系统**：CGSQ（条件数平方，慎用）、BiCG（无收敛保证）、GMRES（单调但成本递增）、BiCGStab（折中，早期参数化用）；直接法用带选主元的稀疏 LU。

**一句话结论**：对几何处理中最常见的稀疏 spd 系统（Laplacian 及其高阶幂、最小二乘正规方程），**稀疏 Cholesky + 好的重排序（最小度/嵌套剖分）是默认首选**；系统超大或内存吃紧时退回多重网格；非对称不定系统才考虑 BiCGStab 或稀疏 LU。

## 复习自检清单

- ☐ 能写出 Laplacian 矩阵 $\mathbf{L}=\mathbf{DM}$ 的构造，并说明如何通过「移 $\mathbf{D}$ 至右端 + Dirichlet 约束消行消列 + 乘 $(-1)^k$」把 $\mathbf{L}^k\mathbf{x}=\mathbf{b}$ 化为稀疏对称正定系统。
- ☐ 能说出 $\mathbf{L}$ 与 $\mathbf{L}^2$ 每行大约的非零元个数（约 7 与约 19），并解释为什么 PDE 离散矩阵天然稀疏。
- ☐ 能徒手把 4×4 示例矩阵 (A.3) 分别写成 Triplet 与 CRS 格式，并解释 CRS 中哨兵 `rowptr[n]=nnz` 的作用及「先 Triplet 组装后转 CRS」的工程流程。
- ☐ 能默写 CG 的完整迭代步骤，并解释条件数 $\kappa(\mathbf{A})$ 如何影响收敛、为什么 Krylov 空间上的 $\mathbf{A}$-共轭方向能避免梯度下降的锯齿路径。
- ☐ 能画出 V-cycle、全多重网格、级联多重网格三种层级访问路径（对照图 A.1），并说明级联法「每层只访问一次、算完即弃」的实现优势与 $m_i=m\gamma^i$ 的迭代数分配。
- ☐ 能解释带宽 $\beta(\mathbf{A})$ 与包络的定义、$\beta(\mathbf{L})\le\beta(\mathbf{A})$ 的含义，以及为什么 $\mathbf{L}$ 非零元为 $O(n)$ 时直接法达到 $O(n)$ 复杂度。
- ☐ 能对比 Cuthill-McKee（最小化带宽）、最小度（显式最小化填元）、嵌套剖分（分块 + 可并行）三种重排序的原理，并读出图 A.2 中 36k/14k/6.2k/7.1k 的 NNZ 差异。
- ☐ 能根据表 A.1/A.2 说明：为什么交互式多右端项应用中最看重「求解列」时间、为什么双 Laplacian 大系统上 CG 与稀疏 LU 会失败、以及内存约束如何在多重网格与 Cholesky 之间做最终取舍。

---

原书章节：*Polygon Mesh Processing* — **A. Numerics**（p.193–214）
