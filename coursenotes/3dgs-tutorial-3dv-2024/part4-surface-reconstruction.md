---
title: "第 3 讲 · 表面重建与 3D Gaussian Splatting：SuGaR 与 Gaussian Frosting"
description: "3DV 2024：3D Gaussian Splatting 教程 中文图文笔记"
---

# 表面重建与 3D Gaussian Splatting：SuGaR 与 Gaussian Frosting

> **3DV 2024：3D Gaussian Splatting 教程 · L03** ｜ 42 分钟 ｜ [原视频](https://www.youtube.com/watch?v=X5KrYh7xcHk)

> 3D Gaussian Splatting Tutorial（3DV 2024, Davos）Part 4
> 讲者：Antoine Guédon（Imagine Team, LIGM, Ecole des Ponts / Univ Gustave Eiffel / CNRS）
> 时长：42 分 09 秒

## 核心结论

3DGS 的显式点云虽然渲染极快、便于移动，但难以直接雕刻、绑骨、重光照，游戏与动画工业仍需要三角网格这样的图结构表面表示。直接把 NeRF 时代的 Marching Cubes 套在 3DGS 的密度场上会失败：真实场景有数百万个微小高斯，提取结果布满孔洞且出现内外双层表面。SuGaR（CVPR 2024）给出三项贡献——用「真实密度 ≈ 理想密度」的正则化把高斯对齐到表面、基于深度图采样加 Poisson 重建的网格提取、以及把扁平高斯绑定到三角形上的混合表示，从而做到「动网格、高斯跟着动」，可在 Blender 中组合与动画。其局限是高光「几何作弊」和毛发等模糊材质难以用纯表面表达；后续工作 Gaussian Frosting 在网格外包一层厚度自适应的高斯「糖霜层」，在保留可编辑性的同时恢复到甚至超过原版 3DGS 的渲染质量。

## 1. 动机：为什么 3DGS 需要网格 [00:03 - 04:22]

讲者的出发点是把辐射场搬进视频游戏：NeRF / Instant-NGP 时代既做不到 60 FPS 实时渲染，其隐式表示（网格特征或 MLP）也难以用传统软件做动画。3DGS 解决了速度问题，且显式表示让移动、动画化高斯变得容易——这是 3DGS 最大的优点之一。但对 3D 艺术家来说，直接对一团静态点云做雕刻（sculpt）、重拓扑、分割、绑骨动画或重光照几乎不可行（讲者亲自在 Blender 里试过，"a nightmare"）；例如光照计算需要表面法线。

三角网格（triangle mesh）仍是图形学、动画和游戏的默认表示：它不只是顶点点云，而是建立在顶点之上的**图结构**，因此内存高效、易变形/编辑/雕刻，并支持碰撞、光照等基于物理的交互。

![3D网格模型（Meshes）示意图：展示了一个由三角形面片构成的低多边形几何体](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0002_00-02-22.jpg)

*图：网格（Meshes）是由三角形面片构成的 organized 结构，而非散乱点云。*

从 NeRF 提取网格已有 NeuS、Instant-NeuS、BakedSDF 等方法，但它们要么训练很慢、要么快了就不准。于是本讲围绕两个问题展开：

1. 能否直接利用 Gaussian Splatting 重建三角网格？
2. 能否把网格作为 Gaussian Splatting 表示的底层结构，便于编辑与动画？

![关于高斯泼溅与网格表示结合的两个核心研究问题列表](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0003_00-03-45.jpg)

*图：本讲的两条核心研究问题——用 GS 重建网格，以及用网格作为 GS 的底层结构。*

若两者都成立，就可以用传统软件动画化网格，再用高斯光栅化器渲染出高真实感图像，甚至利用法线对高斯做重光照、加 shader。讲者预告：答案是肯定的（至少是第一次成功的尝试），且比 Instant-NeuS 这类快速 NeRF 方法更快、更准。

## 2. 标准做法及其在 3DGS 上的失败 [04:23 - 09:30]

### 2.1 辐射场到网格的标准流程：隐式场 + Marching 算法

从辐射场提取网格的标准做法，是对编码场景几何的隐式函数（密度函数或 SDF）应用 Marching Cubes 等 marching 算法：

1. 场景表面 = 隐式场在某个水平 $\lambda$ 上的等值面（isosurface），场值高于/低于 $\lambda$ 分别对应物体外部/内部（依约定而定）；
2. 铺一个体素网格，在每个格点评估隐式场；
3. 根据格点值与 $\lambda$ 的大小关系定位表面与网格的交点，进而构建三角网格。

![隐式场等值面提取示意图：展示 field > λ 与 field < λ 区域及 Isosurface λ 边界](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0005_00-05-09.jpg)

*图：等值面提取示意——field > λ 与 field < λ 的区域以 Isosurface λ 为界。*

这套流程在 NeRF 上简单且有效。但换成 3DGS，其密度场是所有高斯按不透明度加权求和：

$$
d(p) = \sum_{g} \alpha_g \exp\left(-\frac{1}{2}(p-\mu_g)^T \Sigma_g^{-1} (p-\mu_g)\right)
$$

![在隐式场网格上应用Marching算法的示意图及高斯混合密度函数公式](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0006_00-06-05.jpg)

*图：3DGS 的密度函数——各高斯函数按不透明度 α_g 加权求和，再在体素网格上做 marching。*

### 2.2 为什么直接 Marching Cubes 不行

即使假设高斯已经很好地对齐表面（如何做到见第 3 节），直接 marching 仍有一连串问题：

- **网格分辨率不够时得到空网格**：密度值在格点上几乎处处为 0；
- **提高分辨率后得到一堆分离的小曲面**：网格里全是孔洞，只能继续加密分辨率，不可扩展；
- **就算分辨率足够，也会得到两层非常接近的表面**：一层在物体外表面、一层在物体内部。根本原因是高斯只分布在表面附近，密度场并不具备「物体内部一个值、外部另一个值」的性质，最终产生大量多余顶点。

![Marching算法提取出的曲面轮廓与高斯椭球分布的对比图](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0007_00-07-01.jpg)

*图：Marching 提取出的等值面（绿色轮廓）与高斯椭球分布的对比——表面附近的双层等值面问题。*

结论：不能把 NeRF 的标准策略直接搬到 Gaussian Splatting，需要专为 3D 高斯定制的方法。

### 2.3 相关工作的两条旁路

- **DreamGaussian**（生成式框架，单图生成 3D 内容）：确实对 3DGS 密度场用了 Marching Cubes，但它只用几千个（约 5k）且尺寸大得多的高斯来得到粗网格，这种设定下 marching 可行；真实场景中 3DGS 会产出**数百万个微小高斯**，直接 marching 得到的网格千疮百孔。

![Marching Cubes在真实场景中失效的对比：左侧为实景照片，右侧为3DGS生成的数百万高斯点云](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0008_00-08-22.jpg)

*图：Marching Cubes 只在几千个高斯（5k）时有效；实际 3DGS 产生数百万高斯，真实场景下失效。*

- **NeuSG**：联合优化 NeuS（网格化 SDF NeRF）与 3DGS，把 3DGS 当作 NeuS 的额外正则化工具。效果不错，但概念上是「从 NeRF 重建网格、高斯只是辅助」，而非从 GS 提取网格，且不够轻量——重建单个网格需要 16 小时。

![NeuSG方法特点总结页，列出联合优化、正则化工具及计算耗时等要点](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0009_00-09-22.jpg)

*图：NeuSG——联合优化 NeuS 与 3DGS，优化耗时 16 小时。*

## 3. SuGaR 贡献一：理想密度正则化，让高斯对齐表面 [09:30 - 16:50]

SuGaR（Surface-Aligned Gaussian Splatting，与 Vincent Lepetit 合作，CVPR 2024）的三项贡献：

1. 鼓励 3D 高斯与表面对齐的**正则化项**；
2. 专为 3D 高斯定制的**网格提取方法**；
3. **精细化（refinement）方法**：把新的高斯绑定到网格三角形上，得到混合表示——移动网格时高斯自动跟随。

### 3.1 思路：先想清楚「理想密度」长什么样

一种朴素做法是加多个显式正则项（压扁每个高斯、强制相邻高斯互相对齐等），但这不优雅，且实践中有破坏性——会抹掉场景细节。SuGaR 换了个问法：**如果高斯已经完美对齐表面，密度函数应该是什么形态？** 然后让真实密度向这个理想形态收敛。理想场景有三个假设，密度公式随之逐步化简：

**假设 #1：高斯之间重叠有限、在表面上铺展均匀。** 此时采样点 $p$ 附近的密度几乎完全由离它最近的那个高斯 $g^*$ 决定（其他高斯太远、贡献可忽略），于是可以去掉求和：

$$
d(p) \approx \alpha_{g^*} \exp\left(-\frac{1}{2}(p-\mu_{g^*})^T \Sigma_{g^*}^{-1} (p-\mu_{g^*})\right)
$$

**假设 #2：高斯要么完全不透明、要么完全透明。** 若表面可以半透明，把真实表面定义为密度的等值面就没有意义。因此不透明度应为 0 或 1；$\alpha=0$ 的高斯直接丢弃，剩下的统一取 $\alpha_{g^*}=1$：

$$
d(p) \approx \exp\left(-\frac{1}{2}(p-\mu_{g^*})^T \Sigma_{g^*}^{-1} (p-\mu_{g^*})\right)
$$

![高斯密度函数公式及高斯椭球沿曲面排列的示意图，说明不透明或全透明的假设](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0011_00-12-10.jpg)

*图：假设 #2——高斯应不透明或全透明，否则等值面无意义；此时密度只由最近高斯 g\* 决定。*

**假设 #3：高斯尽可能扁平。** 三个缩放因子中最小的一个应接近 0（远小于另外两个）。记最小缩放因子为 $s_g$、对应轴为 $n_g$，公式化简为「理想密度」：

$$
\bar{d}(p) = \exp\left(-\frac{1}{2 s_{g^*}^2}\,\langle p-\mu_{g^*},\, n_{g^*}\rangle^2\right)
$$

此时最短轴 $n_{g^*}$ 就近似等于表面法线。

### 3.2 正则化项：真实密度与理想密度之差

有了理想密度 $\bar{d}$，正则化就非常简单：最小化真实密度与理想密度的差异（课件中写作 $\mathcal{R} = |d(p)-\bar{d}(p)|$，采样点取自高斯中心附近、按高斯分布采样）。这是一种**非破坏性**的方式，推动高斯收敛到理想对齐状态。实践中还额外加了一个对密度梯度的正则项以加速对齐（演讲中略过技术细节）。

### 3.3 进阶：SDF 约束应对杂乱背景

密度正则对前景物体效果很好，但杂乱背景有时会对不齐。可以进一步把理想密度改造成理想 SDF：由于 $|\langle p-\mu_{g^*}, n_{g^*}\rangle|$ 正是点 $p$ 到表面的距离，可从密度反解出带符号距离（课件公式 $f(p)=\pm s_{g^*}\sqrt{-2\log d(p)}$）。有了「距离」而非「密度」，就能在深度空间引入强深度正则，提升背景质量。演讲强调不必记细节，**核心思想只有一句：最小化「由高斯导出的实际函数」与「高斯对齐表面时该函数的理想版本」之间的差异**。

![SDF约束下的理想密度公式及其几何示意图，展示了点p到曲面中心μ_g的投影关系](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0012_00-14-26.jpg)

*图：SDF 约束下的理想密度公式与几何示意——⟨p−μ_g\*, n_g\*⟩ 给出点到表面的投影距离。*

效果对比：同一平面场景，无正则化时高斯虽贴近表面但排列混乱；加上 SuGaR 正则后高斯整齐地贴在平面上。

![带背景几何的场景对齐示例，展示厨房、客厅和庭院的RGB图像与对应的深度图对比](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0013_00-15-51.jpg)

*图：带背景几何的场景对齐示例——厨房、儿童房、庭院的渲染图与对应网格/深度。即便存在大面积单色表面（表面重建的经典难点），背景也基本对齐真实表面。*

### 3.4 其他对齐工作

也有别的工作对齐高斯与表面但不做网格重建，例如 GaussianPro（Progressive Propagation），其正则化能得到很好看的法线，讲者推荐关注。

![高斯与表面对齐的其他方法对比，展示GaussianPro与本方法的渲染图像及法线图差异](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0014_00-16-30.jpg)

*图：GaussianPro 与本方法的对比——渲染图与法线图（画面标注 PSNR 35.83 / 36.88）。*

## 4. SuGaR 贡献二：面向点云的网格提取 [16:50 - 21:27]

### 4.1 换工具：Poisson 表面重建

3DGS 是显式 3D 表示，何必用为隐式场设计的 Marching Cubes？SuGaR 改用**基于点云的 Poisson 表面重建**，输入是采样在场景表面上的 3D 点及其法线。

Poisson 重建的概念：寻找另一个隐式场 $\chi$（指示函数），它与密度 $d$ 有近似相同的等值面和法线，但边界值性质好得多——**物体内部为 1、外部为 0**，通过求解一个 Poisson 问题得到，这样的场才真正适合 marching。可以把它当作一个「输入带法线的点集、输出表面网格」的黑盒工具。

![将等值面重建视为 Poisson 问题的 2D 直观示意图（有向点、指示梯度、指示函数、表面）](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0015_00-17-48.jpg)

*图：等值面重建作为 Poisson 问题的 2D 直观示意——有向点 V、指示梯度 ∇χ_M、指示函数 χ_M、表面 ∂M；场在物体内为 1、外为 0，"Much better for marching!"。*

### 4.2 关键难点：在哪里采样表面点

高斯泼溅本质是「增强的点云」，但两种直觉采样都行不通：

- **用高斯中心**：高斯有空间尺寸，中心间距随尺寸变化，点在表面上分布不均匀，Poisson 结果全是孔洞；
- **按高斯分布采样**：即使瞄准某个特定等值面，得到的点也不在表面上，而是带噪声地落在物体「内部」。

![表面采样点的方法论：指出使用高斯中心或分布采样的局限性](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0016_00-18-53.jpg)

*图：两种失败的采样策略——高斯中心不行，按高斯分布采样也不行（点落在物体内部）。*

正确目标是：**只在密度函数等值面的可见部分采样**（密度场有外、内两层等值面，取我们看得见的外层）。SuGaR 的做法：

1. 用高斯光栅化器从**训练视角渲染深度图**；
2. 把像素**反投影**成 3D 点 $p$，每帧得到一个点云；
3. 由于 alpha blending，深度不完美、点未必落在表面上：以对应高斯的标准差为核长度，在 $p$ 的线性邻域内（课件标注搜索范围 $3\sigma_g$，对应 99.7% 置信区间）搜索最近的等值面点并细化——几乎总能找到；
4. 法线直接取该点处**密度函数的归一化梯度** $\nabla d(p)/\|\nabla d(p)\|$。

![基于深度图反投影的表面采样原理示意图，标注了3σ采样区间](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0017_00-19-40.jpg)

*图：深度图反投影采样原理——从训练视角渲染深度、反投影像素为 3D 点，在 3σ 采样区间内寻找等值面点。*

### 4.3 消融对比

三档设置逐级改善：

| 设置 | 结果 |
|---|---|
| vanilla 3DGS + Marching Cubes（无正则） | 噪声大、孔洞多 |
| vanilla 3DGS + SuGaR 提取方法（无正则） | 仍然混乱，但孔洞明显减少 |
| SuGaR 正则化 + SuGaR 提取方法 | 表面光滑、孔洞极少，效果最令人满意 |

![网格提取对比页：vanilla 3DGS 无正则化 Marching Cubes 的噪声结果](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0018_00-20-48.jpg)

*图：网格提取对比的基线——vanilla 3DGS 无正则化直接 Marching Cubes，网格充满噪声与孔洞。*

## 5. SuGaR 贡献三：混合表示——把高斯绑定到三角形 [21:27 - 23:33]

有了对齐的高斯和干净的网格，下一步是构建**混合表示（Hybrid Representation：Mesh + Gaussians）**：用非常扁平的高斯给网格表面「贴纹理」，并重新参数化高斯，使其在网格变形、旋转、缩放、动画时自动跟随调整。做法与 Jonathan 前一讲展示的思路类似：

- **位置**：用三角形内的**重心坐标（barycentric coordinates）**表示高斯均值，网格动则均值动；
- **旋转**：把旋转矩阵写在三角形的局部坐标系里，只学习三角形平面内的 **2D 旋转**，用**复数 $x+iy$** 替代四元数存储，渲染时再即时换算成四元数，保证高斯始终贴合表面；
- **缩放**：高斯非常扁（法线方向缩放因子极小），三角形变形时按简单规则自动调整旋转与缩放。

![将高斯绑定到三角形的示意图，展示重心坐标与复数编码的2D旋转](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0019_00-22-29.jpg)

*图：高斯绑定到三角形——重心坐标定位均值，复数 x+iy 编码三角形平面内的 2D 旋转。*

相关工作中有一个思路非常接近的方法：它以**已有网格为输入**（不做网格重建），专注于网格上高斯的参数化，绑定方式与 SuGaR 类似但形变模型更精细，能更好地适配网格的大尺度形变，讲者同样推荐关注。

## 6. 结果、实时查看器与组合/动画工作流 [23:33 - 26:44]

结果展示中，左侧是混合表示（网格 + 高斯「纹理」），右侧是无纹理的裸网格：高斯实质上充当了纹理工具，借助高斯光栅化器得到远好于传统 RGB 纹理网格的渲染质量。因为有网格，还可以通过操纵网格来编辑场景。

讲者演示了一个自建的**实时 Web 查看器**（Vite + Three.js，基于 Mark Kellogg 的 JS 版 3DGS 实现），支持三种模式切换：

- **Hybrid**：网格覆盖薄高斯，用高斯泼溅渲染，效果最好；
- **Textured**：网格 + 传统 RGB 纹理，效果尚可但逊于混合渲染；
- **Wireframe**：线框模式，可以看到大 triangles 结构不错，但草等细节处网格更难重建好。

![SuGaR Viewer 界面中展示的自行车场景重建效果，包含草地、长椅和白色自行车](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0021_00-24-21.jpg)

*图：SuGaR Viewer——户外自行车场景（草地、长椅、白色自行车）的重建效果。*

![SuGaR Viewer 网页界面，展示儿童房场景的 3D 高斯泼溅重建结果及 Hybrid/Textured/Wireframe 切换按钮](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0022_00-25-04.jpg)

*图：SuGaR Viewer——儿童房（Playroom）场景，界面提供 Hybrid / Textured / Wireframe 切换。*

室内场景同样适用。随后是「有趣的部分」——**组合与动画**：分别拍摄若干场景 → SuGaR 重建出各场景的混合表示，以及带传统颜色纹理的网格 → 导入 Blender 等传统软件做摆放、组合、绑骨（rig）与动画 → 用高斯光栅化器渲染出高真实感结果。

![SuGaR 组合与动画工作流图，展示输入图像经 SuGaR 生成混合表示（Mesh+Gaussians）与传统纹理结合后导入 Blender 的过程](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0023_00-26-09.jpg)

*图：组合 + 动画工作流——输入图像/视频 → SuGaR → 混合表示（Mesh + Gaussians）+ 传统颜色纹理网格 → Blender 中组合与动画。*

## 7. SuGaR 的局限 [26:44 - 27:53]

- **高光「几何作弊」**：高斯倾向于用虚假几何来复现镜面高光。SuGaR 的正则化能缓解，但强高光表面仍会在网格上留下凸起（bumps）或凹洞（cavities）。网格仍是动画/编辑的极好代理，但高光场景得不到完美表面。
- **渲染性能低于 vanilla 3DGS**（虽优于其他基于表面的方法）：把世界重建成一张表面后，体积效应和毛发、草等**模糊材质（fuzzy materials）**很难恢复。

![SuGaR 局限性说明页，指出高斯分布通过几何欺骗来模拟高光，可能导致网格出现凹凸或空洞](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0024_00-27-09.jpg)

*图：局限页——高斯通过几何作弊复现高光；正则化可缓解，但强高光表面仍会产生网格凹凸或空洞。*

## 8. Gaussian Frosting：可变厚度的高斯「糖霜层」 [27:53 - 31:44]

针对上述局限，讲者介绍了即将挂 arXiv 的新工作 **Gaussian Frosting: Editable Complex Radiance Fields**。它仍以网格为基础（网格用与 SuGaR 类似、略有改进的策略重建），核心创新是在网格周围构建一层**厚度可变的 frosting layer**，由 3D 高斯组成：

- 厚度**自适应场景复杂度**：需要更多体积渲染的地方（如猫毛）糖霜更厚；木头、塑料等平坦表面处则非常薄；
- 即便对毛发这样的精细结构，也能得到很好的法线。

![Gaussian Frosting 论文标题页，展示猫窝场景的渲染图、Frosting layer 几何层及 Normals 法线图](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0025_00-28-12.jpg)

*图：Gaussian Frosting——渲染结果、Frosting layer 几何层与法线图（示例为讲者的猫）。*

编辑能力与 SuGaR 相同：在 Blender 里操纵网格即可做组合与动画（演示：巴斯光年骑着巨猫跳过长椅）。

![复杂场景编辑演示：将巴斯光年和猫模型合成到户外自行车场景中](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0026_00-29-15.jpg)

*图：复杂场景编辑演示——把巴斯光年与猫模型合成进户外自行车场景。*

关键优势在**模糊材质的遮挡与细节**：SuGaR 中所有高斯都贴在网格上，猫毛无法正确遮挡雕像的腿；Frosting 中高斯有离开表面的自由，能真实呈现毛发及其精细遮挡。

![SuGaR与Frosting两种方法在猫和玩具场景下的渲染结果对比图](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0027_00-29-50.jpg)

*图：SuGaR vs Frosting——猫与玩具场景对比，Frosting 恢复了毛发的体积感与遮挡。*

总体上，Frosting 达到与原版 3DGS 相当的渲染性能，同时保留 SuGaR 式网格方法的编辑能力；在模糊材质多的场景甚至**超过 vanilla 3DGS**（如头发、面部胡须的恢复）。原因是 frosting 层提供了高效的**致密化（densification）判据**：只在真正需要、且靠近表面的地方增加高斯。

![Gaussian Frosting与3DGS在人物头部细节（头发和皮肤）上的渲染质量对比](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0028_00-30-30.jpg)

*图：3DGS vs Frosting——人物头部（头发、皮肤）细节对比，Frosting 在模糊材质场景可优于原版 3DGS。*

SuGaR 代码已开源（github.com/Anttwo/SuGaR），仓库将很快更新包含 Frosting 的大改动。

## 9. Q&A 要点 [31:58 - 42:04]

**渲染速度（SuGaR 混合表示）**：实时，约 60 FPS。额外计算很轻：复数转四元数、用重心坐标从顶点算高斯位置都很快。

**训练时间**：比 vanilla 3DGS 长。得到网格约需 20–50 分钟（视场景与高斯数量）；混合表示的 refinement 可选——代码里的短配置只需几分钟就足够好看，为达到论文中的最佳指标可再精化约一小时，总计约 45 分钟到 1.5 小时。

![SuGaR 演示界面中显示混合表示（Hybrid representation）渲染模式的场景截图，包含一只猫](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0031_00-33-15.jpg)

*图：SuGaR Viewer 的 Hybrid 模式——网格覆盖薄 3D 高斯并用高斯泼溅渲染（Q&A 期间展示）。*

**为什么选 Poisson 而不是 TSDF/体积融合**：概念上喜欢 Poisson「用另一个更适合 marching 的场替换密度」的含义；尚未尝试体积融合，但它对训练图像未覆盖的区域有优势，计划近期尝试。

**Frosting 里高斯是否对齐网格**：不对齐。只要留在 frosting 层内，高斯的旋转、缩放都自由，因此能顺着猫毛方向排列——这正是精细遮挡效果的来源；SuGaR 的高斯被绑死在网格上才做不到。

**表面能否参与优化 / 重光照**：优化其实分两半——前半段无表面，约在中点提取网格；SuGaR 后半段优化绑定在三角形上的高斯，Frosting 则先利用表面对齐高斯的不确定度确定各处糖霜厚度，再优化层内高斯。有网格就有法线，可以对高斯加 shader、改颜色，欢迎做重光照的人在 SuGaR 网格上尝试。

**与 Adaptive Shells 的比较**：核心思想相似，实现方式很不同。得益于高斯泼溅，渲染质量与量化指标更好；速度上 Frosting 约 45 分钟–1.5 小时，而 Adaptive Shells 合成场景约 8 小时、真实场景约 12–20 小时。

**几何精度对比**：计算了 Chamfer 距离，与 NeuS、Instant-NeuS 比较，多数场景明显优于 Instant-NeuS；未与 Neuralangelo 比较（其速度慢了太多，只选同速度量级的方法），但承认其论文结果惊艳，值得未来对比。

![Gaussian Frosting 论文幻灯片，展示将 3D 资产（马、骑士）编辑并融合进辐射场场景的效果对比](/coursenotes/3dgs-tutorial-3dv-2024/part4-surface-reconstruction/kf_0032_00-39-00.jpg)

*图：Gaussian Frosting 的可编辑性展示——将马、骑士等 3D 资产编辑并融合进辐射场场景。*

**能否用网格加速渲染**：目前混合表示只会比 vanilla 3DGS 略慢（先从网格实例化高斯，再走同样的光栅化管线）。理论上或许可利用网格已有的大三角面提前处理遮挡来提速，但讲者坦言不知道怎么做，"counting on the CUDA people"。终极目标仍是让 Gaussian Splatting 进入视频游戏。

## 要点回顾

- **动机**：3DGS 显式、快、易动，但点云无法雕刻/绑骨/重光照；工业管线需要网格这种图结构表面。
- **标准做法失效**：对 3DGS 密度场 $d(p)=\sum_g \alpha_g \exp(-\tfrac12 (p-\mu_g)^T\Sigma_g^{-1}(p-\mu_g))$ 直接 Marching Cubes，会得到空网格→碎面片→内外双层表面；数百万微小高斯下完全不可扩展（DreamGaussian 的 5k 大高斯是特例；NeuSG 是 NeRF 为主、16 小时的另一条路）。
- **SuGaR 正则化**：推导理想密度 $\bar d(p)=\exp(-\tfrac{1}{2s_{g^*}^2}\langle p-\mu_{g^*},n_{g^*}\rangle^2)$（最近高斯 + 不透明 + 扁平三假设），最小化真实与理想密度之差，非破坏性地把高斯对齐表面；SDF 变体引入深度正则改善背景。
- **SuGaR 网格提取**：改用 Poisson 重建（内 1 外 0 的指示场）；表面点来自训练视角深度图反投影 + 在 $3\sigma$ 邻域内细化到可见等值面，法线取密度归一化梯度。
- **SuGaR 混合表示**：扁平高斯绑定三角形——重心坐标定位置、复数编码平面内 2D 旋转、简单规则调缩放；动网格高斯跟随，可在 Blender 组合/动画，约 60 FPS 实时渲染。
- **局限**：高光几何作弊产生凹凸；纯表面难以表达毛发/草等体积材质，渲染指标低于 vanilla 3DGS。
- **Gaussian Frosting**：网格外包厚度自适应的高斯糖霜层，层内高斯自由取向；保留编辑能力，恢复体积遮挡，模糊材质场景可超过原版 3DGS，且远比 Adaptive Shells 快。
