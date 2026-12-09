---
title: "第 1 讲 · NeRF 手把手代码级精讲 · Part 1｜用 nerf_pl + Colab 复现官方结果与训练自己的数据"
description: "NeRF 手把手代码级精讲（AI葵） 中文图文笔记"
---

# NeRF 手把手代码级精讲 · Part 1｜用 nerf_pl + Colab 复现官方结果与训练自己的数据

> **NeRF 手把手代码级精讲（AI葵） · L01** ｜ 24 分钟 ｜ [原视频](https://www.youtube.com/watch?v=TQj-KUQophI)

> 合集：**nerf**（共 2 集）· 第 1 集 · 24:09
> 来源：AI葵 频道（配套讲解 kwea123 的 `nerf_pl` 仓库）· 英文讲解 + 画面繁体中文字幕
> 笔记依据：平台自动字幕（en-orig 原声轨）+ 24 张关键帧画面

> **内容核对（重要）**：资源清单把本集标为「原理与光线坐标系推导」，但本集**实际全程在演示 Colab 操作步骤**：安装 `nerf_pl`、复现 LLFF `fern` 数据、用 COLMAP 处理自拍数据并训练 360° 视角。视频里**没有**推导光线方程、相机坐标系或体渲染公式，只在开头用示意图讲了「NeRF 能做新视角合成」。本笔记按视频实际内容撰写，不补写视频未讲的推导。目录名沿用清单里的分集标签，仅为对应用户命名。

## 核心结论

这一集是一份**可照做的工程操作手册**，不是原理课。作者把自己的 `nerf_pl`（PyTorch Lightning 版 NeRF）封装成几个 Colab notebook，让没有 Linux、没有本地 GPU 的人也能复现官方结果。复现官方 LLFF `fern` 只需改一个数据路径就能开训，默认 30 epoch、约 5~8 小时；测试阶段换上 checkpoint 路径，会生成 120 张虚拟视角并合成 360° GIF。想换成自己拍的数据，关键有两步：拍摄时画面里**只允许出现物体和单一地面**，以及先用 `colmap_colab.ipynb` 的 `img2poses.py` 求出各相机的相对位姿（`poses_bounds.npy`）。最后改走「360 degree inward facing」单元格，比 forward-facing 多了 `--spheric --use_disp` 两个开关。

## 一、NeRF 能做什么：新视角合成 [00:00 - 02:45]

![手绘示意图 NeRF View Synthesis：蓝色物体、多个实拍相机与虚拟相机](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0002_00-01-00.jpg)

- 任务叫 **view synthesis（新视角合成）**：围绕一个物体从有限几个真实相机位置拍照，模型学出这个物体的表示，之后可以在任意**虚拟相机**位置渲染出对应画面。
- 把一圈虚拟相机排成 360°，就能用少量实拍照片合成一整段环绕视频——这正是作者上一支视频展示的效果。
- 作者明确说这支视频是**使用教程**，原理细节让读者去看论文或 Two Minute Papers 的讲解视频（链接在视频简介）。

## 二、工具链与我为什么用 Colab [02:45 - 04:13]

![nerf_pl 仓库 README：Features、Installation、Hardware、Software](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0003_00-03-21.jpg)

- 仓库：`github.com/kwea123/nerf_pl`，后缀 **PL = PyTorch Lightning**；README 里列出 `Official implementation: nerf`、`Reference pytorch implementation: nerf-pytorch`。
- README 的 Features 三条：多 GPU 训练（合成数据 8 卡 1 小时内跑完）、提供 **Colab notebooks** 方便上手、**Reconstruct colored mesh**（对应第 2 集）。
- 原生硬件要求：Ubuntu 18.04、NVIDIA GPU + CUDA ≥ 10.1（作者用 1 张 RTX 2080Ti 测试）、Python ≥ 3.6；本地安装命令是 `git clone --recursive https://github.com/kwea123/nerf_pl`，建议 `conda create -n nerf_pl python=3.6`。
- 用 Colab 的意义：计算跑在 Google Cloud，Windows 机器、没有 GPU 也能跑；代价是首次连接 runtime 要等一会儿，且运行未授权 notebook 时要选「仍要运行」。

## 三、复现官方结果：LLFF `fern` [04:13 - 13:37]

### 3.1 装环境、备数据

![Colab 安装单元格输出：克隆仓库与子模块、pip install、下载 torch==1.4.0](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0006_00-05-22.jpg)

- 在 `nerf_colab.ipynb` 里依次执行安装单元格，画面输出可见 `!pip install -r requirements.txt`、`!pip install .`、克隆 `nerf_pl` 与 `torchsearchsorted` 子模块、拉取 `torch==1.4.0`。
- 数据取自原作者 Google Drive 的 `nerf_llff_data` 文件夹。**不要下载再上传**：在共享文件夹上右键 → `Add shortcut to Drive`，把它作为快捷方式加进自己的 Drive。

![Colab Mount Drive 与授权码步骤](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0008_00-07-23.jpg)

- 执行 Mount Drive 单元格，首次会要求粘贴授权码；挂载后 Drive 内容出现在 `/content/drive/My Drive/...` 下。
- 场景目录里能看到 `images/`、`images_4/`、`images_8/`、`sparse/`、`database.db`、`poses_bounds.npy` 等——这些正是 LLFF 数据的标准结构。

### 3.2 训练：只改一个路径

![训练配置与 train.py 命令行](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0010_00-08-43.jpg)

「Forward facing scene」单元格里的配置与命令（按画面逐字整理）：

```python
import os
os.environ['ROOT_DIR']   = "/content/drive/My Drive/colab-nerf/nerf_llff_data/fern"  # 数据目录，唯一必改项
os.environ['IMG_W']      = "504"   # 图像宽，不要设太大
os.environ['IMG_H']      = "378"   # 图像高，不要设太大
os.environ['NUM_EPOCHS'] = "30"    # 训练轮数（注释：20~30 通常够用）
os.environ['EXP']        = "fern"  # 实验名，任意

!python train.py \
  --dataset_name llff \
  --root_dir $ROOT_DIR \
  --N_importance 64 --img_wh $IMG_W $IMG_H \
  --num_epochs $NUM_EPOCHS --batch_size 1024 \
  --optimizer adam --lr 5e-4 \
  --lr_scheduler cosine \
  --exp_name $EXP
```

![训练过程输出与 loss 下降](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0011_00-09-24.jpg)

- 启动后控制台会打印 `Trainer.pytorch.gpu available: True, used: True`、`VISIBLE GPUS: 0`、以及校验到的训练图路径（如 `.../fern/images/IMG_4038.JPG`），随后 loss 开始下降。
- 口述耗时：默认 30 epoch 在这个 notebook 上约 **5~8 小时**；训练中可以随时按停止按钮中断，checkpoint 会留在 `ckpts/` 下。

### 3.3 测试：生成 120 张虚拟视角 + GIF

![Testing 单元格：eval.py 生成 120 张虚拟视角](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0012_00-10-24.jpg)

「Testing! (takes about 20~30 minutes)」单元格：

```python
os.environ['SCENE']     = 'fern'
os.environ['CKPT_PATH'] = '/content/epoch=40.ckpt'   # 改成自己的 checkpoint；也可用作者 release 里下载的预训练模型

!python eval.py \
  --root_dir "$ROOT_DIR" --scene_name $SCENE \
  --dataset_name llff --img_wh $IMG_W $IMG_H \
  --N_importance 64 --ckpt_path $CKPT_PATH
```

- 结果写到 `results/llff/$SCENE`；画面里的进度条显示 `120/120`，约 `10.41 s/it`、合计 20 多分钟，先逐张生成虚拟视角，最后合成一个 GIF。
- 作者也提供了 fern 的预训练 checkpoint（GitHub Releases），不想等训练可以直接下载、上传到 Drive、把 `CKPT_PATH` 指过去。

![results/llff/fern 下生成的 120 张图与 GIF 文件](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0015_00-13-05.jpg)

## 四、自拍数据：拍摄方式决定结果上限 [13:37 - 17:41]

![手绘俯视图：桌上摆件、32 张稀疏环绕相机与杂乱背景（失败案例）](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0017_00-15-26.jpg)

- **失败案例**：把摆件放在书桌上，绕 360° 只拍 **32 张**稀疏照片。问题是每个角度都会带进不同的随机背景（椅子、杂物等），训练结果出现大量 glitch、小块噪点。
- 作者强调「**背景不一致**」是病根：NeRF 要为每张图的每个像素找到一致的 3D 解释，随机出现的背景无法被一致解释。

![手绘示意图：把物体放在大面积单一地面上拍摄（成功做法）](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0018_00-16-46.jpg)

- **成功做法**：把物体挪到面积大得多的床面上再拍。这样任意相机位置拍到的都只有「物体 +  uniform 地面」，没有随机东西闯入画面，最终 360° 结果干净。
- 结论一句话：**只拍物体和单一地面**，作者认为这一步对训练质量是决定性的。

## 五、COLMAP：求相机相对位姿 [17:41 - 21:47]

![手绘：环绕相机之间的相对位姿（旋转与平移）](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0020_00-19-27.jpg)

- 为什么必须做：用自己的照片训练前，得先知道各相机之间的**旋转 R 与平移 t**（从俯视图看就是一圈相机彼此的相对位姿）。这个信息由 `colmap_colab.ipynb` 计算。
- 目录约定不能错：在 Drive 里建 `<场景名>/images/`，所有照片放进 `images/`，**不要**直接放在场景根目录。作者的示例场景叫 `silica`。
- 安装单元格耗时长（口述接近 1 小时）；真正要改的只有运行 COLMAP 那格的数据目录。

![Run COLMAP! 单元格与运行输出](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0021_00-21-08.jpg)

「Run COLMAP! (depending on number of images, this takes 10~20 minutes)」单元格：

```python
%cd /content/LLFF
# change the path below to your data folder (the folder containing the 'images' folder)
!python img2poses.py "/content/drive/My Drive/colab-nerf/my/silica/"
```

画面里的成功输出：`Features extracted → Features matched → Sparse map created → Post-colmap`，统计为 `Cameras: 5`、`Images: 65`、`Points (3181, 3) Visibility (3181, 65)`、`Depth stats 1.9466 / 62.5236 / 4.7616`。notebook 明写：跑完会在数据目录下得到 **`poses_bounds.npy`**，拿到它就可以开始训练了（同时多出 `sparse/`、`database.db`、日志 `colmap_output.txt`）。

## 六、360° inward-facing 场景的训练开关 [21:47 - 22:55]

![360 degree inward facing 训练单元格](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0022_00-22-28.jpg)

- 关掉 COLMAP notebook，回到 `nerf_colab.ipynb`，这次**不要**用前面的 Forward facing 单元格，改用「360 degree inward facing scene」。
- 与第 3 节相比，训练命令多了两个关键开关：`--spheric`（球面 / 环绕位姿）与 `--use_disp`（使用视差参数化）：

```bash
!python train.py \
  --dataset_name llff \
  --root_dir "$ROOT_DIR" \
  --N_importance 64 --img_wh $IMG_W $IMG_H \
  --spheric --use_disp \
  --num_epochs $NUM_EPOCHS --batch_size 1024 \
  --optimizer adam --lr 5e-4 \
  --lr_scheduler cosine \
  --exp_name $EXP
```

- 画面里 `ROOT_DIR` 留空待填，需要自己设成数据目录；`IMG_W` / `IMG_H` 按自己照片的分辨率设（示例仍是 504 / 378）；`NUM_EPOCHS=30`、`EXP=exp`。其余按默认值即可（口述「预设值就可」）。
- 训练结束后，测试步骤与 fern 完全一致，同样会得到一个 360° GIF。

## 七、延伸：从新视角到 3D mesh [22:55 - 24:09]

![官方项目页展示的无颜色 3D mesh](/coursenotes/nerf-hands-on/part1-ray-coordinates-and-training/kf_0023_00-23-09.jpg)

- NeRF 不只合成新视角，还学到了物体的 3D 表示；官方项目页展示了从模型里抽出的 3D mesh，可以拖动旋转，但**没有颜色**。
- 很多人在 issue 里问怎么上色，作者给出了自己的解法，并预告**下一集**讲：如何重建 mesh、如何给它加颜色，以及配套的 Colab notebook。

## 要点回顾

1. 本集是操作教程：`nerf_pl`（PyTorch Lightning）+ Colab，绕过本地 GPU / Linux 门槛。
2. 复现官方 `fern`：Drive 快捷方式加数据 → Mount Drive → 训练格只改 `ROOT_DIR` → 测试格改 `CKPT_PATH`。
3. 关键超参：`IMG_W/H = 504/378`、`NUM_EPOCHS = 30`、`--N_importance 64`、`--batch_size 1024`、`--optimizer adam --lr 5e-4`、`--lr_scheduler cosine`。
4. 测试走 `eval.py`，产出 `results/llff/$SCENE` 下 120 张图 + GIF，约 20~30 分钟。
5. 自拍数据两条铁律：画面只有物体和单一地面；先用 `img2poses.py` 求位姿，照片必须放在 `<场景>/images/`。
6. 环绕场景训练加 `--spheric --use_disp`，这是与 forward-facing 的核心区别。
7. 本集不含光线方程 / 坐标系推导；3D mesh 上色是下一集的内容。

## 字幕勘误（自动字幕把术语听错了）

| 字幕里 | 实际 |
|---|---|
| nerve / North / node | NeRF |
| nerf PL / Sophie L | `nerf_pl` / PyTorch Lightning |
| fancy / firm / fur / C | `fern` / scene |
| LL FF / OLF f4 | LLFF |
| code map / Cole map | COLMAP |
| check seek apts / track point | checkpoints / ckpt path |
| gift file | GIF 文件 |
| B miles | bmild（原论文作者之一 Ben Mildenhall） |
| post this bounce | `poses_bounds.npy` |

## 视频来源

- Part 1：https://www.youtube.com/watch?v=TQj-KUQophI
- 仓库：https://github.com/kwea123/nerf_pl
- 同合集第 2 集：`../Part2_体渲染与训练闭环/note.md`
