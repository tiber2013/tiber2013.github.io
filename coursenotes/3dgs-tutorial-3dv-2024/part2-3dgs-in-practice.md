---
title: "第 1 讲 · 3D Gaussian Splatting in Practice（3DV 2024 Tutorial Part 2）"
description: "3DV 2024：3D Gaussian Splatting 教程 中文图文笔记"
---

# 3D Gaussian Splatting in Practice（3DV 2024 Tutorial Part 2）

> **3DV 2024：3D Gaussian Splatting 教程 · L01** ｜ 51 分钟 ｜ [原视频](https://www.youtube.com/watch?v=X5KrYh7xcHk)

> 讲者：Bernhard Kerbl（TU Wien / Inria GraphDeco）｜时长 50:55｜3DV 2024, Davos
> 课程主页：https://3dgstutorial.github.io/ ｜官方代码：https://github.com/graphdeco-inria/gaussian-splatting

![3DV 2024 会议演讲标题页，主题为 3D Gaussian Splatting: Splattting in Practice，讲者 Bernhard Kerbl](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0001_00-00-00.jpg)

## 核心结论

本讲是 3DGS 教程的实践篇，围绕四个主题展开：跑通 GraphDeco 官方代码、盘点第三方生态、用传统图形管线渲染 3DGS、以及压缩模型体积。讲者在现场用一台 Windows 11 笔记本从零克隆仓库、搭建 Conda 环境并成功跑起训练与实时查看器，同时坦诚分享了 `cl.exe not found`、非法内存访问等常见坑及绕法。只要图形 API 支持 alpha 混合，3DGS 就能转化为三角形光栅化：预乘 alpha 输出 + `glBlendFunc(ONE_MINUS_DST_ALPHA, ONE)` 即可复现体渲染积分，唯一剩下的难题是每帧对高斯排序。体积是 3DGS 走向移动端/网络分发的最大瓶颈（每个高斯 59×4 字节、单场景数十 MB 到 1 GB+），Compact3D、EAGLES、LightGaussian 及两篇 CVPR'24、一篇 I3D'24 工作分别用码本量化、剪枝、SH 蒸馏、熵最小化等手段压缩；其中 I3D'24 方法以约 27 倍压缩、极小质量损失取得当前最佳质量-体积权衡，厨房场景可从 280 MB 压到 11 MB 在手机上流畅浏览。

## 讲座定位与内容大纲 [00:00 - 02:19]

Part 1（Georgios Kopanas）讲完理论后，本讲回答"如何把公开的代码真正跑起来"。由于内容密集，讲者提前几分钟开讲，并预告问题留到咖啡时间交流。四个主题：

1. **Running the GraphDeco code**：官方代码库的构成、安装、训练、查看与评估；
2. **3DGS Everywhere Else**：工业界与游戏引擎等其他环境中的 3DGS；
3. **3DGS Rendering with Graphics Pipelines**：在没有强 compute 支持、只有图形管线的平台上渲染 3DGS；
4. **Reducing the Size of 3DGS Models**：针对 Part 1 指出的"表示体积庞大"问题，介绍最早的压缩研究进展。

![3DGS in Practice – Overview 大纲页，列出四个主题：运行 GraphDeco 代码、其他场景的 3DGS、图形管线渲染、模型尺寸缩减](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0002_00-01-42.jpg)

本讲在四部分教程中的位置（Part 3 动态高斯、Part 4 表面重建由其他讲者负责）：

![3D Gaussian Splatting 教程官网首页，展示四部分课程大纲及讲师信息](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0003_00-03-05.jpg)

## 从零搭建 GraphDeco 运行环境 [02:19 - 16:26]

讲者做了一个"相当大胆"的尝试：现场按仓库主页的说明一步步安装。演示机配置：

- Windows 11
- CUDA 11.7
- Conda 4.9.2（几年前的旧版本，新版本同样可行且更好）
- Microsoft Visual Studio 2019

![当前系统环境介绍幻灯片，列出了Windows 11、CUDA 11.7等配置及官方仓库链接](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0004_00-04-29.jpg)

流程是：按 README 的指引克隆仓库（讲者把目录命名为 G3DV），然后用 `environment.yml` 创建 Conda 环境，预计构建耗时 5–10 分钟：

```bash
conda env create --file environment.yml
conda activate gaussian_splatting
SET DISTUTILS_USE_SDK=1   # Windows only
```

![3D Gaussian Splatting GitHub 仓库 README 中的软件要求与本地 Conda 环境搭建步骤](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0017_00-24-41.jpg)

约 13 分钟后（15:31 处）回到终端，两个 CUDA 扩展 `diff-gaussian-rasterization` 与 `simple-knn` 均构建安装成功，环境就绪：

![Anaconda Prompt 中安装 diff-gaussian-rasterization 与 simple-knn 依赖的终端输出](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0011_00-15-31.jpg)

随后讲者用官网提供的数据（Tanks & Temples、Deep Blending 场景）现场启动训练，在这台约 8 年机龄的"相当弱"的笔记本上训练正常收敛——换更新的笔记本或台式机会流畅得多。

## 代码库结构、训练与输出格式 [04:28 - 07:14]

**发布前传**：GraphDeco 并不是第一个发布该论文代码的团队。在官方代码整理到可发布状态之前，社区已有人仅凭 preprint 就做出了可运行的原型（`taichi_3d_gaussian_splatting`）。它基于 Taichi 实现，可移植性好、几乎没有底层 CUDA 代码，对编程初学者更友好；虽然遵循同样的方法架构，但两套代码的设计截然不同，显然是一次"净室（clean-room）"实现。

**GraphDeco 仓库的组成**：

1. 输入数据集（可直接拿来玩）；
2. PyTorch 脚本（Python）：在任何 Python/Conda 环境里都易于运行；
3. C++/CUDA 子模块（递归克隆）：为 PyTorch 定制的扩展，负责光栅化这类 PyTorch 本身做不快的"硬活"；SIBR 查看器为可选组件。

跑起来只需要三样东西：COLMAP 格式的数据、配好的 Python 环境、训练脚本：

```bash
python train.py -s <path to COLMAP dataset>
```

![3D Gaussian Splatting生态系统介绍，含GraphDeco仓库目录结构与训练命令](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0005_00-06-47.jpg)

**输出是自定义的 `.ply` 格式**：便携、易解析，但注意它不是标准 ply 语义——直接丢进 MeshLab 之类的查看器看不到视相关（view-dependent）效果；需要额外解析并配一个简单的自定义渲染器，才能获得完整的可视化体验。

## 远程训练查看器：观察优化过程 [07:14 - 17:25]

训练客户端是一个**瘦客户端（thin client）**：它附着在训练进程上，"搭便车"利用训练过程中不断生成的图像，让训练进程为你当前选定的视角额外渲染图像，再经 TCP/IP 协议传回客户端显示。

- 可以指定不同 host/port 连接不同训练实例，实现真正的远程查看；
- 最简单的用法：训练在后台跑着，直接双击可执行文件，自动连上 localhost；
- Windows 用户可直接使用官网预编译的 `SIBR_remoteGaussian_app.exe`，不想折腾复杂依赖构建的话非常方便；也可以自行从源码构建。

![远程训练客户端详解，补充了SIBR_remoteGaussian_app.exe的构建或使用方式](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0006_00-08-29.jpg)

界面支持切换视角、选择上采样倍率、随时暂停/继续训练。讲者强调：3DGS 优化是高度动态的过程——大量移动、自适应与致密化（densification），用远程查看器观察训练"发生了什么"，是他个人认为理解优化过程最重要的手段之一。

现场演示中，远程查看器成功连上笔记本上正在跑的训练（画面显示约 13.94 FPS / 71.73 ms）：

![SIBR Remote Gaussian Viewer 界面，显示点云渲染视图与相机控制参数面板](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0012_00-16-58.jpg)

## 常见部署困难与绕法 [09:32 - 12:26]

既然是"in practice"，就不能只展示好的一面。讲者列出了社区最常遇到的问题：

- **`cl.exe not found`**：构建 CUDA 扩展时的晦涩报错，本质是环境找不到 MSVC 的编译器/链接器。官方 issue 区有很多高赞方案；讲者本人的经验是：把安装说明里的 `SET DISTUTILS_USE_SDK=1` 这一行去掉（或加上）通常就能解决，或者把 MSVC 加入 Path。
- **Illegal memory access**：偏爱出现在 RTX 40xx 显卡或 Ubuntu 上，具体成因尚不明确，可能与驱动或数据局部性（data locality）规范有关；绝大多数用户不受影响。
- **无多 GPU 支持**：团队开发时只有单 GPU 工作站，发布后也没时间完善。好消息是 Inria 已聘请专职工程师，未来几个月这些"生活质量"问题有望改善。
- **无内建 batch 训练支持**：这只是实现层面的问题。若想一次 step 前对多张图像做多次 backward 以增强训练鲁棒性，可以用 PyTorch 手动实现：多次 backward 保留多个计算上下文，再做一次统一的 step，等效于一次 batch 更新。

![3D Gaussian Splatting 部署中遇到的 cl.exe 缺失与非法内存访问错误及解决方案幻灯片](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0008_00-10-45.jpg)

## 实时高斯查看器 [12:26 - 19:31]

Real-Time Gaussian Viewer 面向高性能渲染，目标是交互式应用下数百 FPS：

- **独立渲染器**，能用 CUDA + OpenGL Interop 就用；如果笔记本不支持细粒度 interop，或者"一张卡渲染、另一张卡显示"，interop 会失效，此时走 CPU 回传的 workaround，代价约 5–10 FPS；
- 直接读取 `train.py` 生成的 `.ply` 文件；
- 便利功能：**把高斯显示为椭球**（直观看到训练后/训练中场景几何的结构与分布）、**裁剪到感兴趣区域（crop box）**、**每个相机旁显示对应的 ground truth 图像**（帮助定位训练视图与真值的差异）。

![Real-Time Gaussian Viewer 功能介绍幻灯片，列出 CUDA+OpenGL 渲染、读取 .ply 文件及椭球可视化等特性](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0009_00-13-35.jpg)

**帧率提示**：如果担心 FPS，别忘了关掉 VSync——演示中画面先锁在 30 FPS，关闭 VSync 后立刻跳到 100+ FPS。

现场用预编译的 SIBR Gaussian viewer 加载了 Mip-NeRF 360 的 room 场景（已收敛的预训练模型）做实时渲染演示。期间发现后台训练还没停、抢占了资源，停掉训练并切到 checkpoint 模式后一切正常；由于录屏采集的限制帧率停在约 9 FPS，但实时渲染与 crop box 等功能均按预期工作。

![sibr_3Dgaussian 软件界面，展示客厅场景的实时渲染及相机参数控制面板](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0013_00-18-33.jpg)

## 渲染与评估脚本 [14:37 - 15:27]

如果你改了方法、或者不相信论文里的数字，官方提供了完整的复现工具链：

- `render.py`：生成训练集/测试集的渲染图；
- `metrics.py`：对渲染结果计算相关误差指标；
- `full_eval.py`：一键复现论文的全部定量评估（训练 → 渲染 → 对比 → 汇总所有数据集结果）。在当前一代 GPU（如 RTX 3090）上约需 **6–8 小时**。

![Rendering & Evaluation 幻灯片，列出用于渲染和评估的 Python 脚本及其功能说明](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0014_00-19-37.jpg)

## 官方查看器路线图 [19:44 - 21:38]

Inria 聘请的专职工程师将为官方代码带来这些改进：

- **Improved TopView**：更清晰的俯视图，把可用视角/当前激活视角用颜色编码关联起来，SfM 输入点云可自定义显示大小；
- **On-demand Images Overlay**：按需以 alpha 叠加方式显示图像，快速找出重建结果与 ground truth 分歧的视角，解释"分数为什么不符合预期"；
- **Altitude Interpolation and Locking**：锁定 up 向量（初始导航系统曾让不少用户困惑），并在关键相机之间做正确的插值，便于录制平滑的长相机路径；
- **VR support via OpenXR**：与半工业半学术的团队合作，基于标准化 OpenXR 实现虚拟现实支持。

![GraphDeco 3DGS Roadmap (Engineer) 完整路线图，包含 TopView、图像叠加、高度插值锁定和 VR OpenXR 支持](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0015_00-21-30.jpg)

## 3DGS 生态：第三方实现与信息源 [21:38 - 25:26]

3DGS 生态发展极快，很难跟上最新趋势。讲者推荐三个跟踪信息的"人格化"渠道：

1. **Janusch Patas（Twitter 上的 MrNeRF）**：维护精选论文列表（awesome-3D-gaussian-splatting），收录最近几天/几周的新进展；
2. **Jonathan Stephens**：擅长横向对比不同终端方案，例如 Polycam vs Luma AI 的优劣；
3. **Radiance Fields（radiancefields.com）**：辐射场领域的新闻平台，自然也包括 3DGS。

已有的适配/实现（非穷举）：Luma AI、Polycam、Nerfstudio，社区贡献的 Unity 与 Unreal 插件（均为非官方关联的开发者所作），以及个人开发者做的 Web 方案。

![3DGS 应用生态概览，列出 Luma AI、polycam、gsplat.tech 和 nerfstudio 等工具](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0016_00-23-12.jpg)

**Luma AI**：推出基于 3DGS 的 Interactive Scenes，重建完成后有一个非常出彩的"场景逐步显现"的揭幕效果；覆盖多平台——移动端 App、Web 查看器，以及执行得相当出色的 Unreal Engine 5 插件。讲者评价：工业界工程师的产品比学术版查看器功能更顺滑、更完整。

**gsplat.tech**：干净、响应迅速的 Web 端 3DGS 查看方案。现场演示中，即便用会场 Wi-Fi，几秒内就能下载并打开一个场景文件——这直接回应了 Part 1 提到的"文件动辄数百 MB"的问题：Web 端图形渲染方案已经在想办法消解大文件带来的分发难题（具体怎么做到的，见后文压缩部分）。

## 图形管线渲染：alpha 混合与预乘技巧 [25:26 - 31:44]

原始 3DGS 实现重度依赖现代 GPU 的 compute 能力，因为训练需要**可微渲染**。但如果只关心**渲染**，这些限制大多消失：只要图形 API 提供 alpha 混合，3DGS 就非常容易实现——单像素的合成公式本来就是 alpha 混合的一个特例，而 alpha 混合是 OpenGL/Vulkan 等固定功能三角形管线自带的：

$$
I(x) = \sum_i \alpha_i(x)\, c_i \prod_{j}^{i} \bigl(1 - \alpha_j(x)\bigr), \qquad \alpha = o\,G(x), \qquad G(x) = e^{-\frac{1}{2}(x-\mu)^T \Sigma'^{-1} (x-\mu)}
$$

![3D高斯泼溅与Alpha混合的核心公式及顶点着色器阶段示意](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0018_00-27-09.jpg)

**把高斯泼溅转成三角形光栅化**（现代 API 做法不止一种，这里讲其中一种），四个阶段：

1. **Vertex Shader**：每个输入高斯发射一个顶点，拉取均值 $\mu$ 等属性传给下一阶段；
2. **Geometry Shader**：拉取协方差等信息，把点实例化为真实几何——一个足够覆盖投影高斯（含协方差范围）的四边形，即两个三角形，送入光栅化；
3. **Fragment Shader**：对每个片元求值高斯衰减 $G(x)$ 乘以不透明度 $o$，得到该像素的 $\alpha$；
4. **Blending**：按从前到后的顺序做 alpha 混合，完成体渲染积分。

![高斯泼溅渲染管线四阶段流程图：顶点、几何、片元着色器及混合](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0019_00-28-17.jpg)

**混合的具体设置**（"小机关"）：

- 帧缓冲颜色清为背景色、**alpha 缓冲清零**；
- 片元着色器输出**预乘 alpha** 的四维值：RGB 分量 = 颜色 × $\alpha$，第四分量 = $\alpha$；
- 混合函数设为：

```c
glBlendFunc(GL_ONE_MINUS_DST_ALPHA, GL_ONE);
```

**为什么这样就等价于体渲染？** 逐步推导：初始累积 alpha $A_1 = 0$，第一个片元混入的颜色为 $(1-0)\,\alpha_1 c_1$，正是想要的结果；alpha 通道按同一规则累积为 $A_2 = \alpha_1$，于是第二个片元贡献 $(1-\alpha_1)\,\alpha_2 c_2$——恰好是两个高斯的正确合成。推广到第 $n+1$ 步，只需验证

$$
1 - A_{n+1} = (1 - \alpha_n)(1 - A_n)
$$

而 OpenGL 每步实际执行的更新 $A_{n+1} = \alpha_n (1 - A_n) + A_n$ 与之数学等价（初等代数即可证明，讲者留给感兴趣的听众）。因此这套简单设置在一般情形下都成立。

![预乘Alpha混合的GLSL代码逻辑及累积不透明度推导公式](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0020_00-29-25.jpg)

## 排序：图形管线方案剩下的唯一难题 [31:44 - 33:32]

上面的混合要求高斯**按深度从前到后有序**。好消息：图形管线保证"primitive order"——即使一次 draw call 画 1000 个高斯，索引 0…n 也会按序混合，无需拆成多次调用。

坏消息：**这个顺序得先建立起来**。管线替你做了所有事，唯独排序要自己来——这就是为什么所有讨论"图形管线上的 3DGS 实现"最终都归结为"怎么排序"。数百万高斯每帧都要为当前视角重新排序，"不难，但也不平凡"：

- **GPU 排序**：快，但需要 compute shader 这类通用计算支持，并非所有平台都有；
- **CPU 排序**：较慢（还要回传索引），常见于 Web/移动端方案，可以用增量式或周期性排序来摊薄开销。

讲者判断：对大多数用例这个问题已接近解决，已有非常干净的方案，尽管可能还剩一些有趣的问题。

![Sorting Gaussians 完整内容页，对比 GPU 与 CPU 排序的优劣及 compute shader 需求](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0022_00-33-23.jpg)

## 存储成本与早期压缩实践 [33:32 - 35:54]

3DGS 训练快、渲染快、还挺便携（图形管线也能跑），那还缺什么？答案很直白：**体积**。在移动设备上走网络分发时，下载速度会"杀死"你的应用：

- 生成的 `.ply` 从几十 MB 到超过 1 GB 不等；比 Plenoxels 表示小，但仍远大于可比的 NeRF 场景；
- 拆解单个高斯的成本：**59 个属性 × 4 字节**，而场景里有数百万个高斯。

![Aras Pranckevičius关于游戏引擎优化的博客文章列表，包含重排序、纹理编码和调色板技术](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0023_00-35-04.jpg)

最早且极具启发性的压缩来自 **Aras Pranckevičius 的博客**（游戏引擎视角）：数据重排序、纹理编码、调色板。现场切换压缩/未压缩版本对比，肉眼几乎看不出退化，早期版本就已达到 **12 倍甚至更高**的压缩比：

- https://aras-p.info/blog/2023/09/13/Making-Gaussian-Splats-smaller/ （×12+）
- https://aras-p.info/blog/2023/09/27/Making-Gaussian-Splats-more-smaller/

## 压缩研究综述：Compact3D、EAGLES、LightGaussian [35:54 - 42:40]

接下来是学术界的方案。讲者特别说明：部分论文还是 preprint，为避免破坏双盲评审，不透露作者姓名。

### Compact3D：k-means 码本 + 直通估计器（STE）

核心概念是**量化码本（quantized codebook）**，后面会反复出现：

1. 把所有高斯看作若干组 $d$ 维属性向量的集合——位置 3 维、缩放 3 维、旋转 3/4 维等，各自视为独立的属性向量；
2. 对每种属性向量用 **k-means** 学一个码本：从 $k$ 个聚类中心出发；
3. 内存中保留并持续优化**未量化**的属性；渲染时把每个属性**吸附（snap）到最近的 $d$ 维聚类中心**，用量化值参与可微渲染；
4. 量化步骤在反向传播时会断梯度，解法是**直通估计器（straight-through estimator, STE）**：给出有偏但可优化的梯度，让离散/量化甚至二值化的量也能参与优化；
5. 定期更新聚类中心位置，循环往复。这是最早的方案之一，已经相当高效。

![Compact3D 方法幻灯片，介绍使用 k-means 学习量化码本的四步流程](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0024_00-37-54.jpg)

### EAGLES：量化潜向量 + 选择性压缩

同样基于量化、码本和 STE，但改为直接存储**量化的潜在整数向量** $\mathbf{q} \in \mathbb{Z}^l$，渲染时挂接 MLP 把 $\mathbf{q}$ 解码回各属性。关键观察：**不同参数对量化的敏感度不同**——旋转、不透明度、球谐系数（SHs）"很能扛"，可以重度量化而不明显伤质量；其他属性则不行，因此压缩更有选择性。

![EAGLES 方法幻灯片，说明使用量化潜在整数向量表示旋转、不透明度和球谐系数](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0025_00-39-36.jpg)

训练上也有改进，例如**渐进式由粗到细（coarse-to-fine）训练**：先用低分辨率图像训练，随训练逐步提高分辨率。这引入层级行为——先解决全场景的粗糙结构，再逐步补细节，"先解决大问题，细的留到后面"。

### LightGaussian：剪枝 + SH 蒸馏 + 属性压缩

出发点是另一个观察：**训练出的场景里高斯实在太多了**。

1. **显著性分数剪枝**：统计每个高斯实际投影到的像素数（可见性），并计入其体积与不透明度：

$$
GS_j = \sum_{i=1}^{MHW} \mathbb{1}\bigl(G(X_j), r_i\bigr) \cdot \sigma_j \cdot \gamma(\Sigma_j)
$$

2. **SH 蒸馏**：最高阶 SH band 占了大量存储但可被"拒绝"——用师生（teacher-student）架构把 3 个 band 蒸馏进 2 个 band：

$$
\mathcal{L}_{\mathrm{distill}} = \frac{1}{HW} \sum_{i=1}^{HW} \bigl\| C_{\mathrm{teacher}}(r_i) - C_{\mathrm{student}}(r_i) \bigr\|_2^2
$$

并引入**伪视角（pseudo views）**（比训练集更多的视角）以充分覆盖视相关行为，使蒸馏更彻底；

3. **其余属性压缩**：位置用 GPCC 库做无损压缩（点云数据的标准化无损方案）；其他属性仍用 k-means 优化码本，但有个小巧思——聚类分配时按第 1 步的显著性分数给高斯加权。

![LightGaussian 方法幻灯片，包含剪枝显著性分数公式和师生蒸馏损失函数](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0026_00-42-26.jpg)

## 两篇 CVPR'24 压缩方案 [42:40 - 46:18]

### Compact 3D Gaussian Representation for Radiance Field：二值掩码 + 残差码本

三个要点：

1. **可学习的二值掩码**：再次使用 STE，但这次是更极端的应用——为每个高斯学一个 yes/no 的掩码参数，决定它是否参与渲染；
2. **多级残差码本（residual codebooks）**：不是在 $d$ 维空间一步找到最优拟合，而是叠加多个码本的输出——第一级码本给出大致的解，后续各级用（可能更短的）索引累加残差，逼近原始配置，尽可能无损；
3. **Hash grids + MLP 表示视相关颜色**：观察到颜色用这种结构压缩效果极好，而 SH 表示视相关效果略有不足，hash grids + MLP 恰好擅长强视相关效应。

整体流程：N 个高斯 → 二值掩码筛除 → 对缩放/旋转做残差向量量化（R-VQ）→ 视相关颜色单独表示。

![Compact 3D Gaussian Representation for Radiance Field (CVPR '24) 论文介绍页，列出STE掩码参数与残差码本两个核心贡献](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0027_00-43-34.jpg)

### Compressed 3D Gaussian Splatting：最小化熵再压缩

思路很漂亮：**先消歧、降熵，再交给通用压缩器**。

- **消解协方差表示的歧义**：两个高斯若恰好相差 90° 旋转翻转，朝向其实相同，本可用同一配置表示；
- **提取标量缩放因子**：两个高斯若归一化朝向相同、各轴相对缩放也相同，提出一个公共标量后就是"同一个高斯"。这样剩余属性的熵被压到极低（只剩一个标量承载尺度信息）；
- 低熵数据喂给 deflate 这类通用熵编码器，压缩效果极佳；
- 再配上图形管线渲染提升速度。两项措施合起来：压缩率高，渲染速度也显著改善。

![通过分解标量缩放因子来最小化熵，解决协方差表示的歧义性，右侧配有高斯椭球示意图](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0028_00-45-16.jpg)

## I3D'24：Reducing the Memory Footprint of 3DGS [46:18 - 48:47]

最后一篇是讲者团队自己的工作（当时已被 I3D 2024 条件接收），思想与前述工作相关但各有巧思：

1. **基于可辨细节的剪枝**：不是简单数密度，而是对 3D 空间各处推算"要建模图像中可辨别的细节，所需的最大合理高斯密度是多少"，以此为准则在整个 3D 空间过滤冗余高斯；
2. **可变 SH 分配**：不一刀切地把所有高斯的 SH 从 3 降到 2，而是让**每个高斯自己决定**需要 0/1/2/3 个 SH band；
3. **k-means 聚类属性 + 码本 + 16-bit 量化**；
4. 附带对同期 preprint 工作的完整评测，以及一个**移动端原型**。

![章节标题页：Reducing the Memory Footprint of 3D Gaussian Splatting (I3D '24)](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0029_00-46-20.jpg)

改造后的训练流程分三步引入压缩，各自的压缩比与 PSNR 变化：

| 步骤 | 引入时机 | PSNR 变化 | 压缩比 |
|---|---|---|---|
| 1. 剪枝（冗余计算 + 阈值） | 从头到尾 | +0.03 dB | 2.37× |
| 2. 自适应 SH 分配 | 训练中途 | −0.14 dB | 8.0× |
| 3. 码本量化 | 训练之后 | −0.21 dB | 27.4× |

![紧凑 3DGS 场景的三步训练流程：剪枝、SH 分配、码本量化及各自压缩比](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0030_00-48-05.jpg)

**移动端实测**：通过 Web 连接的完整移动客户端，下载 kitchen 场景基线约 **280 MB**；压缩版仅 **11 MB**，几秒下完，从头到尾都流畅得多，且手机上的交互帧率显著更高。

## 方法怎么选？协同空间 [48:47 - 50:03]

I3D'24 论文里包含了与 EAGLES、Compact3DGS、Compact3D、LightGaussian 等在 Mip-NeRF360、Deep Blending、Tanks & Temples 等数据集上的定量对比（SSIM/PSNR/LPIPS/训练时间/内存）：

![多数据集定量对比表：Mip-NeRF360, Deep Blending, Tanks&Temples](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0031_00-48-51.jpg)

当前结论（会随新方法出现而变化）：该方法提供两档设置——

- **推荐档（高压缩）**：体积最小，质量第二好；
- **Low 档（低压缩）**：体积稍大，整体质量最佳。

即在合理压缩比下取得最佳质量-体积权衡。更重要的是**方法之间存在明确的协同空间**：没有任何一个方法集齐了所有技巧。讲者展望：若把"低熵优化"（CVPR'24 那篇）与 I3D'24 方法结合，或许能压破 5 MB、进入个位数 MB 区间。

## 结语 [50:03 - 50:55]

正式内容到此结束。讲者的个人近况：接下来 6 个月将加入卡内基梅隆大学 Human Sensing Lab，之后在寻找教职（preferably in Europe），欢迎交流 3DGS、实时/高性能图形、辐射场相关话题与后续合作。

![演讲者未来计划幻灯片：加入卡内基梅隆人类感知实验室并寻找教职](/coursenotes/3dgs-tutorial-3dv-2024/part2-3dgs-in-practice/kf_0032_00-50-21.jpg)

## 要点回顾

- **四大主题**：跑通 GraphDeco 代码 → 第三方生态 → 图形管线渲染 → 模型压缩。
- **安装**：克隆仓库（含递归子模块）→ `conda env create --file environment.yml` → 构建 `diff-gaussian-rasterization` 与 `simple-knn`；训练只需 COLMAP 数据 + `python train.py -s <数据路径>`；输出为自定义 `.ply`（标准查看器看不到视相关效果）。
- **常见坑**：`cl.exe not found` 增/删 `SET DISTUTILS_USE_SDK=1` 或把 MSVC 加入 Path；非法内存访问多见于 RTX 40xx/Ubuntu；暂无多 GPU 与内建 batch 训练（可手动多次 backward 再 step）。
- **两个查看器**：远程瘦客户端经 TCP/IP 观察训练动态（理解优化的利器）；实时查看器用 CUDA+OpenGL Interop（失效则 CPU 回传，损失约 5–10 FPS），支持椭球可视化、裁剪、GT 对照；嫌帧率低先关 VSync。
- **评估**：`render.py` / `metrics.py` / `full_eval.py`，RTX 3090 上完整复现约 6–8 小时。
- **图形管线渲染**：高斯 → 顶点 → 几何着色器生成覆盖四边形 → 片元求 $\alpha = oG(x)$ → 预乘 alpha 输出 + 帧缓冲 alpha 清零 + `glBlendFunc(ONE_MINUS_DST_ALPHA, ONE)`，等价于前到后体渲染积分；管线保证 primitive order，但每帧排序需自己做（GPU compute shader 快；CPU 慢，可增量/周期排序）。
- **体积账**：每高斯 59×4 字节 × 数百万个；场景几十 MB 到 1 GB+，下载速度是移动端瓶颈。
- **压缩谱系**：Aras 博客（重排/纹理编码/调色板，×12+）→ Compact3D（k-means 码本 + STE）→ EAGLES（量化潜整数向量，只重压旋转/不透明度/SH，coarse-to-fine 训练）→ LightGaussian（显著性剪枝 + SH 师生蒸馏 + GPCC 无损位置压缩）→ CVPR'24 掩码+残差码本+hash grid 颜色 → CVPR'24 熵最小化 + deflate → I3D'24 细节感知剪枝 + 逐高斯 SH 分配 + 16-bit 码本（27.4× 压缩、−0.21 dB，kitchen 280 MB → 11 MB）。
- **选型**：I3D'24 方法两档设置当前质量-体积权衡最佳；各方法技巧可协同，未来有望压进个位数 MB。
