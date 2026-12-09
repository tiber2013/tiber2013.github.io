---
title: "第 2 讲 · NeRF 手把手代码级精讲 · Part 2｜抽 3D mesh、去噪与给 mesh 上颜色"
description: "NeRF 手把手代码级精讲（AI葵） 中文图文笔记"
---

# NeRF 手把手代码级精讲 · Part 2｜抽 3D mesh、去噪与给 mesh 上颜色

> **NeRF 手把手代码级精讲（AI葵） · L02** ｜ 33 分钟 ｜ [原视频](https://www.youtube.com/watch?v=t06qu-gXrxA)

> 合集：**nerf**（共 2 集）· 第 2 集 · 33:17
> 来源：AI葵 频道（配套讲解 kwea123 的 `nerf_pl` 仓库）· 英文讲解 + 画面繁体中文字幕
> 笔记依据：平台自动字幕（en-orig 原声轨）+ 24 张关键帧画面 + 仓库 `README_mesh.md` 画面文字

> **内容核对（重要）**：资源清单把本集标为「体渲染与训练闭环」，但本集**实际讲的是从训练好的 NeRF 里抽出带颜色的 3D mesh**：体素占据预测、marching cubes、连通片去噪、顶点反投影取色，以及用 NeRF 自身判断遮挡。视频**没有**推导体渲染积分公式，也没有讲训练循环；体渲染只在「σ 沿射线的分布」这一处被间接用到。本笔记按实际内容撰写。目录名沿用清单里的分集标签，仅为对应用户命名。

## 核心结论

官方 `nerf` 源码能从模型里抽 3D mesh，但只有白模；这一集给出作者的**上色方案**并配了 Colab notebook。整条流水线是四步：把空间切成体素格并逐格问 NeRF 拿到占据分数 σ → 用 **marching cubes** 抽三角网格 → 只保留**最大连通片**去掉漂浮噪点 → 把每个顶点反投影回各张训练照片取 RGB 并平均。最麻烦的是**遮挡**：被别的部位挡住的顶点会把前面的颜色（例如脸）错误贴到自己身上。作者的解法很巧——复用 NeRF 自己，沿「相机原点 → 顶点」这条射线累加 σ，累加值高就判为遮挡、该视角不赋色，靠多视角互补再平均。README 还点明一条硬限制：**只有 360 inward-facing 场景能这么抽 mesh**，forward-facing 要覆盖的体素体积大到算不动。Colab 里最费手工的是靠交互式可视化**试错收紧 bounds**，以及设 512³ 级别的网格分辨率。

## 一、目标、前置与资料在哪 [00:00 - 02:08]

![README 展示的彩色 mesh 成果（乐高玩具与手办）](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0001_00-00-00.jpg)

- 上集（Part 1）讲了用 `nerf_pl` 复现官方结果、以及用自拍数据训练；结尾预告「给重建出来的 mesh 加颜色」。
- 官方项目页展示的 mesh 可以拖动旋转，但**全白、没有颜色**；很多人在 issue 里问怎么上色，作者给出了这一集的方法，成果是彩色的乐高玩具和自己手办的 mesh。

![官方代码抽出的无颜色白色 mesh](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0002_00-01-00.jpg)

- 仓库里有一份文字版说明 `README_mesh.md`（`github.com/kwea123/nerf_pl/blob/master/README_mesh.md`），视频讲的就是这份文档；里面还链接了这支讲解视频。
- 前置要求：默认读者**已经理解 NeRF 怎么工作**（尤其是输出里的 σ 是什么），不清楚的先看论文或 Two Minute Papers 的讲解。

![README_mesh 文档：Reconstruct mesh 的 Step 1/2/3](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0003_00-01-51.jpg)

## 二、四步流水线：从 σ 场到三角网格 [02:08 - 07:00]

README_mesh 里写的是 Step 1 `Predict occupancy`、Step 2 `Perform marching cube algorithm`、Step 3 `Remove noise`；Step 4 上色是作者新增的。文档特别提醒：要用 **`extract_mesh.ipynb`（notebook）**，不要用 `.py` 脚本，选参数的建议都写在 notebook 注释里。

### 2.1 Step 1：体素化空间，逐格问 NeRF 要 σ [02:08 - 04:27]

![手绘：把整个 3D 空间切成立方体网格](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0004_00-02-46.jpg)

- 把整个 3D 空间沿 XYZ 切成小立方体（一个覆盖物体的 cuboid / grid volume）。
- 对每个格子取一个 3D 坐标 $(x,y,z)$ 送进训练好的 NeRF，读它输出的 **σ（occupancy score）**：空格子接近 0 或很小（口述举例 0~10），被物体占据的格子会很高（举例 50 左右，具体看模型和数据）。

![手绘：网格平面、3D 坐标与 σ 占据分数](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0005_00-03-42.jpg)

- **一条重要限制**（README 原文）：mesh 构建只适用于 **360 inward-facing 场景**；forward-facing 场景要覆盖整个空间需要巨大的体素体积，逐格预测占据「computationally impossible」。这也解释了为什么上一集训练自己的数据时要走 `--spheric`。

### 2.2 Step 2：Marching Cubes 抽网格 [04:27 - 05:39]

![手绘：占据预测与 marching cubes 两步流程](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0006_00-05-05.jpg)

- 有了每个格子的占据情况，交给 **marching cubes** 就能抽出三角网格的顶点（vertices）与面（faces）。
- 到这一步和官方仓库的代码完全一样；**不需要颜色就可以在这里停下并导出白模**。

![带漂浮碎块噪点的白色 mesh](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0007_00-06-00.jpg)

### 2.3 Step 3：只保留最大连通片去噪 [05:39 - 06:57]

- Step 1 的占据预测可能出错，网格上会挂着一些漂浮的小碎块。
- 网格由三角面组成，互相连通的面构成一个连通片；**统计各连通片的三角形数量，只保留最大的那一簇**，把其余小簇全部丢掉。画面里白模上的零星碎块就是这么清掉的。

## 三、Step 4 上半：顶点反投影取色 + 多视角平均 [07:00 - 10:50]

![手绘：手办轮廓与网格顶点（上色讲解起点）](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0008_00-07-24.jpg)

- 先忽略三角形，只求每个**顶点**的颜色。做法是把训练时用过的原始照片再拿出来用。
- 对某个顶点：连一条「顶点 ↔ 相机中心」的直线，与相机的成像平面相交，得到像素坐标；取那张照片上该像素的 RGB，赋给这个顶点。

![手绘：相机中心到顶点的投影线与遮挡关系](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0009_00-12-56.jpg)

- 对**所有训练视角**重复一次，同一个顶点会拿到很多个 RGB 候选；最后**取平均**作为该顶点的最终颜色。
- 乍看很直接，但直接这么做会出明显错误（下一节）。

## 四、Step 4 下半：遮挡判断（全片最核心的技巧） [10:50 - 22:20]

### 4.1 症状：脸被印到披风上

![3D 查看器（紫色背景）中的手办上色结果](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0013_00-20-48.jpg)

- 上色结果里，脸部和一部分披风颜色正常，但披风上出现了一块诡异的「脸」。
- 原因是 **occlusion（遮挡）**：那个披风顶点在当前相机视角里其实**被头挡住了**，可反投影的连线照样穿过头部打到成像平面，于是取到的是脸的颜色，被错误赋给了披风顶点。

### 4.2 用 NeRF 自己判断遮挡 [14:08 - 20:15]

![白板：可见与被遮挡两条 σ 曲线对比](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0011_00-18-01.jpg)

- 从**相机原点**出发，沿射线一路采样到目标顶点，把沿途的 σ 画成「σ – distance」曲线：
  - **可见顶点**：射线中途几乎全空，曲线低平，累加（曲线下面积）很小，口述示例约 **0.2**；
  - **被遮挡顶点**：射线穿过实体（比如脸），σ 出现一个尖峰再回落，累加值很大，示例约 **0.8**。
- 于是用一个阈值分数判定：**高 → 遮挡 → 该视角不给这个顶点赋色；低 → 可见 → 正常赋色**。
- 作者特别说，这个「拿 NeRF 预测遮挡」的用法**论文和原代码里都没写**，是他自己想到的、把 σ 再榨一次的用法。

![手绘：沿射线的 σ–distance 占用分布](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0010_00-15-43.jpg)

### 4.3 多视角互补，最后平均

![MeshLab 中查看的顶点色点云（遮挡处留黑）](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0012_00-20-15.jpg)

- 加了遮挡判断后，单视角点云里被挡住的部分会留黑（不赋值）；换个能看见它的相机角度，这些顶点又会被正常上色。
- 把所有视角里**有效**的颜色汇总平均，就得到干净的彩色 mesh。作者强调这是整个方法里最复杂的一环：先正确判遮挡、再做颜色平均。

![3D 查看器中手办的彩色 mesh 侧视](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0016_00-23-34.jpg)

## 五、Colab 实操：`extract_mesh_colab.ipynb` [22:20 - 31:15]

### 5.1 前置与 Load model [22:20 - 25:00]

- 前提：已经按 Part 1 训练好自己的模型。先跑安装单元格，再 **Mount Drive**——上色必须用到当时的训练照片。

![extract_mesh_colab.ipynb 的 Load model 配置单元格](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0017_00-24-30.jpg)

「Load model」单元格（按画面逐字整理）：

```python
# Change here #
img_wh = (4032, 3024)   # 输入图像的完整分辨率
dataset_name = 'llff'   # 'blender' 或 'llff'（自己的数据）
scene_name = 'silica'   # 任意名字
root_dir = '/content/drive/My Drive/colab-nerf/my/silica'  # 含 images/ 与位姿的数据目录
ckpt_path = '/content/silica.ckpt'                        # 模型路径
##############

kwargs = {'root_dir': root_dir, 'img_wh': img_wh}
if dataset_name == 'llff':
    kwargs['spheric_poses'] = True
    kwargs['split'] = 'test'
else:
    kwargs['split'] = 'train'

chunk = 1024*32
```

- 自己的数据走 `llff` 分支会带 `spheric_poses=True`，与上集 360° 训练呼应；`dataset_name`、`root_dir`、`ckpt_path`、分辨率都要按自己的情况改。

### 5.2 搜 tight bound：靠交互可视化试错 [25:00 - 28:30]

![交互式占据网格可视化：bounds 设错时只剩头部与噪声](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0018_00-26-48.jpg)

- notebook 里最关键的一步是**收紧搜索范围**：要改 x / y / z 的上下界，以及判定「格子是否被占据」的 **sigma 阈值**。
- 起步建议三个轴都设 `-1 ~ 1`，执行单元格会弹出一个交互式 3D 窗口显示占据点云，用肉眼判断物体有没有被完整框住。
- 作者的第一次尝试：画面里一大片噪声、只有人物的头露在下方 → bounds 设错了；于是调低 z 的下界把身体、腿也包进来，反复几次才得到 tight bound。
- **三个轴的范围必须保持一致**（marching cubes 要求规则立方体），改了下界就要同步改上界；这一步只能试错，没有更聪明的自动方法。收紧范围既省推理时间，也能少带噪声。
- 只要白模的话，到这里就能执行导出（notebook 里给出传 `vertices`、`triangles`、输出 `.dae` 的无色导出调用），不必往下走。

### 5.3 重启、设网格分辨率、出 `.ply` [28:30 - 31:15]

![Runtime → Restart runtime，并把配置变量复制到新单元格](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0020_00-29-07.jpg)

- 要上色前，先 **Runtime → Restart runtime** 释放显存；然后把上面几格的配置变量**复制到新单元格**（画面注释 `# Copy the variables you have above here!`）。
- 设控制体素网格分辨率的参数（口述称作 grid）：示例 **512**，即把 XYZ 各切 512 份、约 $512^3$ 个格子；数值越大网格越精细，但耗时和显存也越大。
- 执行后先逐格预测占据（512³ 明显更慢），期间可能报 large allocation 之类的警告，作者说忽略即可。

![notebook 执行输出：逐格预测占据](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0021_00-31-26.jpg)

- 最终产物是 **`<name>.ply`**，从 notebook 文件列表里下载。

![彩色 mesh 与原始训练照片对比](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0019_00-28-12.jpg)

### 5.4 查看、对比与再用 [31:15 - 33:17]

![MeshLab 软件界面 / 模型查看](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0023_00-32-23.jpg)

- 用 **MeshLab** 打开 `.ply`；初始显示偏暗，切一下 shading 就能看到原有的顶点颜色。作者也把最终 mesh 和原始拍摄照片并排做了对比。
- 还展示了一位观众用同一套代码生成的 seculent / succulent plant 模型，mesh 干净、颜色正确。

![把 .ply 彩色 mesh 导入 Unity 等 3D 程序](/coursenotes/nerf-hands-on/part2-volume-rendering-and-mesh/kf_0024_00-33-04.jpg)

- `.ply` 可以直接丢进 Unity 等 3D 渲染程序当素材用。

## 要点回顾

1. 四步：σ 占据网格 → marching cubes → 最大连通片去噪 → 顶点反投影取色（多视角平均）。
2. 上色最大坑是**遮挡**；解法是沿「相机 → 顶点」射线累加 σ，高分判遮挡、该视角弃权，靠多视角补齐再平均（示例 0.2 vs 0.8）。
3. **只有 360 inward-facing 场景能抽 mesh**；forward-facing 的体素体积大到算不动。
4. Colab 关键参数：`img_wh=(4032,3024)`、`dataset_name='llff'`（带 `spheric_poses=True`）、`root_dir`、`ckpt_path`、`chunk=1024*32`。
5. **tight bound 必须试错**，且三轴范围要一致；上色前重启 runtime 并复制变量；网格分辨率示例 512³，产物 `.ply`。
6. 只要白模，在 marching cubes / 去噪之后导出即可，不必跑遮挡与上色。
7. 本集没有讲体渲染积分或训练闭环；这部分内容属于 NeRF 原论文。

## 字幕勘误（自动字幕把术语听错了）

| 字幕里 | 实际 |
|---|---|
| North / node / nerve | NeRF |
| Sigma / occupancy score | $\sigma$（体密度 / 占据分数） |
| marching cube algorithm | Marching Cubes |
| occlusion / a clu's | occlusion / occluded |
| mental / mantle | mantle（手办的披风） |
| tight bound / bounce | tight bound / bounds |
| and grid / five times | 网格分辨率参数（示例 512） |
| seculent / secure land plant | succulent（多肉植物） |
| dot PL y | `.ply` 文件 |
| law / love works | NeRF 的工作方式 |
| silica | 作者手办场景名 `silica` |

## 视频来源

- Part 2：https://www.youtube.com/watch?v=t06qu-gXrxA
- 仓库与文字版说明：https://github.com/kwea123/nerf_pl · `README_mesh.md`
- 同合集第 1 集：`../Part1_原理与光线坐标系推导/note.md`
