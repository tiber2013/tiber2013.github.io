---
title: "第 6 讲 · Princeton Intro to Robotics 第六讲：带动力学的轨迹优化"
description: "Princeton 机器人学导论（Fall 2026） 中文图文笔记"
---

# Princeton Intro to Robotics 第六讲：带动力学的轨迹优化

> **Princeton 机器人学导论（Fall 2026） · L06** ｜ 72 分钟 ｜ [原视频](https://www.youtube.com/watch?v=ETOwJ-aPWe8)

## 核心结论

本讲解决的核心问题是：**当机器人动力学不可忽略、且系统未必微分平坦时，如何规划出一条物理可执行的轨迹**。讲者先回顾微分平坦性的两个局限（无法控制非平坦输出、系统未必平坦），再给出把动力学纳入快速探索随机树（RRT）的两种改法，指出第一种（状态空间随机控制）虽概率完备但实践中无效，第二种则把「扩展」操作转化为**边值问题**，也就是轨迹优化。随后以平面四旋翼为例，完整演示如何用一阶泰勒展开把非线性动力学线性化为 $\dot{\bar x}=A(\bar x-\bar x_0)+B(\bar u-\bar u_0)$，并逐项算出 $6\times6$ 的 $A$ 与 $6\times2$ 的 $B$。在线性动力学 + 二次目标 + 线性约束下，轨迹优化化为一个**凸二次规划（QP）**，可用现成求解器毫秒级求解；非线性系统则用**序列二次规划（SQP）**迭代逼近。最后以 Acrobot 与固定翼飞机的穿障飞行展示这套方法的实际效果。

---

## 一、微分平坦性的两个局限 [00:00 - 05:17]

上一讲介绍了**微分平坦性（differential flatness）**：存在一组平坦输出 $\bar z$（状态与输入的某个函数），只要给定平坦输出空间的轨迹，就能反解出使系统跟随该轨迹的控制输入，并恢复完整状态。对平面四旋翼，平坦输出就是质心位置 $\bar z=[x,y]$；对三维四旋翼，则是 $[x,y,z,\text{yaw}]$。讲者提到，固定翼飞机（可垂直起降并转平飞）与三维四旋翼都已知是平坦的，作业中还会出现更多例子。

![微分平坦性概念回顾幻灯片，展示无人机模型与平坦输出定义及轨迹规划算法说明](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0001_00-01-23.jpg)
图注：微分平坦性回顾幻灯片，平坦输出记为 $\bar z=[x,y]$，算法在平坦输出空间规划轨迹、再用完整 6 自由度模型验证可行性。

但平坦性有两个问题：

1. **无法控制非平坦输出**。平面四旋翼的 $\theta$ 不在平坦输出中。若无人机必须穿过一条窄缝，姿态必须落在特定范围，平坦性给不了这个权限。三维情形同理：想约束 roll/pitch 就做不到。由此推论，用平坦性做避障时，只能把机体近似成一个**球**，因为 roll/pitch 可能在做完全任意的动作。
2. **系统未必平坦**。设计一台新机器人时，既不知道它是否平坦，也存在大量非平凡定义下确实不平坦的系统。

因此需要一套更通用的、能在规划中处理动力学的技术。

---

## 二、把动力学纳入 RRT：两种思路 [05:17 - 17:30]

### 思路一：在状态空间构建 RRT，随机采样控制输入

设动力学为 $\dot{\bar x}=f(\bar x,\bar u)$。做法是：树的顶点不再是构型，而是**完整状态**；用起点状态初始化树；每次迭代时：

1. 从**已有树中**采样一个状态 $\bar x_{\text{rand}}$（注意这与原始 RRT 从整个构型空间采样不同）；
2. 随机选一个控制输入 $\bar u_{\text{rand}}$；
3. 以其作用一小段时间 $\Delta T$ 并积分动力学，得到扩展状态
$$\bar x_s=\bar x_{\text{rand}}+\int_0^{\Delta T} f(\bar x(t),u_{\text{rand}})\,dt;$$
4. 对 $\bar x_s$ 做碰撞检查，无碰撞则加入树，接近目标则终止。

![RRT with dynamics: Idea I 完整算法步骤，在状态空间构建RRT的迭代流程](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0003_00-07-01.jpg)
图注：思路一的算法流程：在状态空间建树，每步从已有树中采样状态、随机采样控制输入，积分动力学后得到新状态。

理论上可以证明该算法**概率完备**：迭代次数趋于无穷时，只要存在可行路径，找到解的概率趋于 1。但实践中它「完全没用」——因为状态永远从已有树中采样，只是在原有的点团里打转、再产生新的点团，**没有任何探索**。课堂上学生也预判到了这一点，讲者用一张来自 Russ Tedrake《Underactuated Robotics》的图展示了树挤在起点附近、根本到不了目标的结果。

![RRT with dynamics 算法的可视化结果，搜索树聚集在原点附近无法到达目标点](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0004_00-09-35.jpg)
图注：思路一的实际运行结果，搜索树淤积在起点附近，无法向目标（Goal）方向扩展。

### 思路二：保留 RRT 结构，改掉「扩展」操作

原始 RRT 用**直线段**连接最近点与新采样点，问题在于直线段完全不管动力学是否允许。改进办法是：对「从树中最近状态 $\bar x_{\text{near}}$ 到新状态 $\bar x_s$」求解一个**边值问题（boundary value problem）**——找一串控制输入，使系统真正从 $\bar x_{\text{near}}$ 运动到 $\bar x_s$。这个边值问题在文献中就叫**轨迹优化（trajectory optimization）**，可用非线性优化方法求解。

讲者强调：如果直线段本身物理可行，解出来的曲线就退化为直线段；但对四旋翼，水平平移无法直接实现；对汽车（俯视图）更不能横向平移，只能「先往前再倒车」或「先退再前进」等多种方式绕过去。

![RRT with dynamics: Idea I 幻灯片，展示动力学方程 ẋ = f(x̄, ū)](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0002_00-05-59.jpg)
图注：思路二对应的幻灯片标题页，动力学仍写作 $\dot{\bar x}=f(\bar x,\bar u)$，但扩展操作改为求解边值问题。

本讲先讲一个计算上特别容易的特殊情形——**线性动力学下的轨迹优化**，再简要说明一般非线性版本。

---

## 三、平面四旋翼动力学的线性化 [17:30 - 30:00]

### 非线性动力学与标称点

平面四旋翼的状态为 $\bar x=[x,y,\theta,\dot x,\dot y,\dot\theta]^T\in\mathbb{R}^6$，控制为 $\bar u=[u_1,u_2]^T\in\mathbb{R}^2$，其中 $u_1\triangleq F_1+F_2$ 是总推力，$u_2\triangleq(F_2-F_1)L$ 是总力矩（$L$ 为力臂）。一阶形式为

$$
\dot{\bar x}=\frac{d}{dt}\begin{bmatrix}x\\y\\\theta\\\dot x\\\dot y\\\dot\theta\end{bmatrix}
=f(\bar x,\bar u)=
\begin{bmatrix}
\dot x\\ \dot y\\ \dot\theta\\
-\dfrac{u_1}{m}\sin\theta\\[4pt]
\dfrac{u_1}{m}\cos\theta-g\\[4pt]
\dfrac{u_2}{I}
\end{bmatrix}.
$$

由于含三角函数，$f$ 对状态与输入都是非线性的。要线性化，先选**标称（nominal）/参考点**。讲者选

$$
\bar x_0=\begin{bmatrix}x_0\\y_0\\0\\0\\0\\0\end{bmatrix},\qquad
\bar u_0=\begin{bmatrix}mg\\0\end{bmatrix},
$$

即无人机位于原点、姿态水平、速度为零，控制输入恰好抵消重力且不产生力矩。可以验证 $f(\bar x_0,\bar u_0)=\bar 0$：$\theta=0$ 时 $\sin\theta=0$、$\cos\theta=1$，于是 $u_1/m-g=mg/m-g=0$，$u_2/I=0$。直观含义是：完美悬停的无人机，若正好抵消重力，就会一直停在那里。

![平面四轮车（Planar quadrotor）的线性动力学模型推导](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0007_00-25-10.jpg)
图注：黑板上写出的平面四旋翼一阶动力学，以及控制量定义 $u_1=F_1+F_2$、$u_2=(F_2-F_1)L$。

![黑板上展示的非线性系统状态方程及标称状态和标称控制量的定义](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0008_00-29-57.jpg)
图注：非线性系统 $\dot{\bar x}=f(\bar x,\bar u)$（$\bar x\in\mathbb{R}^n$、$\bar u\in\mathbb{R}^m$）与标称状态 $\bar x_0$、标称控制 $\bar u_0=[mg,0]^T$ 的定义。

### 一阶泰勒展开

由多元泰勒定理，在标称点附近作一阶展开：

$$
\dot{\bar x}=f(\bar x,\bar u)\approx
\underbrace{f(\bar x_0,\bar u_0)}_{=\,\bar 0}
+\underbrace{\left.\frac{\partial f}{\partial\bar x}\right|_{\bar x_0,\bar u_0}}_{:=A}(\bar x-\bar x_0)
+\underbrace{\left.\frac{\partial f}{\partial\bar u}\right|_{\bar x_0,\bar u_0}}_{:=B}(\bar u-\bar u_0).
$$

$A$ 为 $n\times n=6\times6$，$B$ 为 $n\times m=6\times2$，维度由矩阵乘法自动匹配。这里讲者特意停顿说明：**「线性化能让轨迹优化变简单」此刻还只是一个断言**，要等 $A$、$B$ 算完、优化问题写出来后才能兑现。

---

## 四、逐项计算雅可比矩阵 $A$ 与 $B$ [30:00 - 45:00]

### $A=\partial f/\partial\bar x$

$A$ 的每一行对应 $f$ 的一个分量，每一列对应一个状态分量。前三行来自 $\dot x=v_x$、$\dot y=v_y$、$\dot\theta=\omega$：它们只对各自对应的速度分量有偏导 1，其余全为 0。第四、五行来自加速度项，第六行来自角加速度。

对第四行 $-\frac{u_1}{m}\sin\theta$，唯一非零偏导是对 $\theta$：

$$
\frac{\partial}{\partial\theta}\left(-\frac{u_1}{m}\sin\theta\right)
=-\frac{u_1}{m}\cos\theta
\;\xrightarrow[\theta=0,\;u_1=mg]{}\;-g .
$$

第五行 $\frac{u_1}{m}\cos\theta-g$ 对 $\theta$ 的偏导含 $\sin\theta$，在 $\theta=0$ 处为零；对 $u_1$ 的偏导则进入 $B$。第六行 $\frac{u_2}{I}$ 对状态无依赖。于是

$$
A=\begin{bmatrix}
0&0&0&1&0&0\\
0&0&0&0&1&0\\
0&0&0&0&0&1\\
0&0&-g&0&0&0\\
0&0&0&0&0&0\\
0&0&0&0&0&0
\end{bmatrix}_{6\times6}.
$$

![黑板上书写的雅可比矩阵A，展示了速度分量对位置、角度和角速度的偏导数](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0009_00-32-21.jpg)
图注：黑板上按「固定 $f$ 的分量、对各个状态求偏导」的方式写出的 $A$ 矩阵结构，只有少数元素非零。

### $B=\partial f/\partial\bar u$

$B$ 前四行全零（$\dot x,\dot y,\dot\theta$ 与 $-\frac{u_1}{m}\sin\theta$ 都不显含 $u$）。非零项只有两个：第五行对 $u_1$ 的偏导

$$
\frac{\partial}{\partial u_1}\left(\frac{u_1}{m}\cos\theta-g\right)=\frac{\cos\theta}{m}\;\xrightarrow[\theta=0]{}\;\frac{1}{m},
$$

以及第六行对 $u_2$ 的偏导 $\frac{1}{I}$。故

$$
B=\begin{bmatrix}
0&0\\0&0\\0&0\\0&0\\
\dfrac{1}{m}&0\\[4pt]
0&\dfrac{1}{I}
\end{bmatrix}_{6\times2}.
$$

![黑板上展示的6x2矩阵B的偏导数结构及其稀疏性特征](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0012_00-43-08.jpg)
图注：$6\times2$ 的 $B$ 矩阵，前四行全零，仅剩 $1/m$ 与 $1/I$ 两个非零元。

讲者借此说明：手算这些偏导「很繁琐」，理解过程、亲手算一两次即可；下一次作业会用 Python 自动完成一阶泰勒近似，对三维四旋翼这类更复杂的系统尤其必要。最终得到**线性化动力学**

$$
\dot{\bar x}=A(\bar x-\bar x_0)+B(\bar u-\bar u_0),
$$

它只在标称点附近是好的近似。

---

## 五、线性动力学下的轨迹优化：离散化与 QP [45:00 - 57:40]

### 时间离散化

连续时间微分方程先做**欧拉离散化**：

$$
\bar x[t+\Delta t]\approx\bar x[t]+\Delta t\left[A(\bar x[t]-\bar x_0)+B(\bar u[t]-\bar u_0)\right],
$$

即「下一时刻状态 = 当前状态 + 当前导数 × 步长」。

![黑板上展示的线性化动力学方程及其离散化近似公式](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0013_00-47-56.jpg)
图注：线性化动力学及其欧拉离散化公式，是后面优化问题中动力学约束的来源。

### 优化问题的完整形式

给定起点 $\bar x_A$、终点 $\bar x_B$ 与时间上限 $T$，在离散时刻 $t=0,\Delta t,\dots,T$ 上求状态与控制：

$$
\begin{aligned}
\text{Find: } & \bar x[t],\ \bar u[t],\quad t=0,\Delta t,2\Delta t,\dots,T\\
\text{Minimize: } & \sum_{t=0}^{T}\|\bar u[t]\|_2^2\\
\text{Subject to: } & \bar x[t+\Delta t]=\bar x[t]+\Delta t\left[A(\bar x[t]-\bar x_0)+B(\bar u[t]-\bar u_0)\right]\\
& \bar x[0]=\bar x_{\text{start}},\qquad \bar x[T]=\bar x_{\text{goal}}\\
& C\bar x[t]\le \bar d,\quad t=0,\dots,T
\end{aligned}
$$

逐条解释：目标函数是控制能量的平方和，即「尽量偷懒」，用最小的推力与力矩完成任务；第一条约束要求状态与输入服从线性化后的离散动力学；第二、三条固定起点与终点；最后一条把状态限制在一个**多面体（polytope）**区域内，每一行 $C$ 对应一张超平面，用来近似无障碍的自由空间。

![轨迹优化的完整约束条件：包含线性动力学方程和状态不等式约束](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0015_00-52-43.jpg)
图注：轨迹优化问题的完整约束：起止状态、离散化动力学、以及 $C\bar x[t]\le\bar d$ 的多面体状态约束。

关于维度：板书中写 $C\in\mathbb{R}^{k\times n}$、$\bar d\in\mathbb{R}^{k\times1}$，$k$ 是约束条数、$n$ 是状态维数。官方讲义把约束条数也记作 $n$，因而写成 $C$ 为 $n\times n$、$\bar d$ 为 $n\times1$；两者只是记号习惯不同，含义一致。

讲者也指出这套形式并不完全通用：若障碍分布使得自由空间无法用一组线性不等式干净地刻画（例如状态必须绕出复杂曲线），多面体约束就力不从心。

### 为什么能高效求解

关键在于：目标函数是决策变量的**凸二次函数**（像一个碗），所有约束对状态与输入都是**线性**的。这构成一个**凸二次规划（Quadratic Program, QP）**，存在极其高效的求解方法，数千个变量也只需毫秒级；讲义点名 Mosek、Gurobi 等求解器，课堂还提到 CPLEX，并可用简单的 Python 接口调用。对平面四旋翼，若实现足够快，甚至可到微秒量级。讲者反复声明不会展开求解算法本身，感兴趣可修 ORF 363 这类专门课程。

学生追问目标函数含义时，讲者解释：对四旋翼就是每个时刻把总推力与总力矩平方后求和，让整条轨迹上的控制输入总量最小。

---

## 六、凸二次规划的几何直观 [57:40 - 60:35]

在二维里画图便于理解（真实问题在高维）。先看无约束情形：最小化某个二次函数，用等值线（一簇同心椭圆）表示，最优点就在椭圆中心；这类问题几乎 trivial，梯度下降即可。

加入线性约束后才有意思。例如约束 $2x_2-x_1\le4$ 与 $x_1+x_2\le4$，各自把可行点限制在一条直线的一侧，两者同时满足的区域是图中绿色多边形。于是问题变成：在这个多边形内，找使二次目标最小的点。

![黑板手绘示意图：左侧为带箭头的线性约束边界示意，右侧为曲线轨迹示意图](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0016_00-55-07.jpg)
图注：黑板上的二维示意：直线代表线性约束边界，曲线代表待优化的轨迹，可行域是这些半平面的交集。

讲者再次强调，这类「凸二次目标 + 线性约束」的问题求解极其高效，这正是选择「线性化动力学 + 二次控制代价 + 线性约束」这套组合的原因。

---

## 七、非线性系统：序列二次规划 [60:35 - 65:20]

真实系统从不是精确线性的，障碍约束也往往非线性。通用做法是**序列二次规划（Sequential Quadratic Programming, SQP）**：反复用 QP 做局部近似。流程如下：

1. 先猜一条初始轨迹（例如从起点到终点的直线），它通常穿障、不可行；
2. 沿这条轨迹对动力学做线性化，得到局部线性的动力学模型；
3. 对障碍约束也做线性化，或先放松、暂不严格施加；
4. 求解一个 QP，得到新轨迹；
5. 增大违反障碍约束的惩罚，围绕新轨迹重新线性化，再解 QP，如此迭代，希望收敛到可行（不碰撞）的解。

![黑板上关于轨迹优化（Trajectory optimization）的数学公式推导，包含目标函数和约束条件](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0017_00-57-31.jpg)
图注：黑板上完整的轨迹优化问题形式，SQP 每一轮迭代都在当前轨迹附近把它重新写成这样的 QP。

讲者明确提醒：SQP **没有保证**一定找到无碰撞轨迹；障碍越多、环境几何越复杂，成功率越低。这也解释了为什么要把它嵌进 RRT——RRT 的每次扩展只覆盖很短的时间区间，短时域上的轨迹优化容易求解且成功率高。整体算法就是：建 RRT，每次扩展解一个小轨迹优化，最终得到动力学可行的 A→B 路径。

关于目标函数的选择，讲者补充：除控制能量外还可加路径长度、时间等。若单纯最小化时间，最优解是所谓的**bang-bang 控制**（控制量在两个极值间来回切换），在真实系统上很不友好，所以实践中通常把时间、控制量、路径长度等多项加权组合。

---

## 八、应用实例 [65:20 - 71:53]

**Acrobot（欠驱动双摆）**。两个自由度（肩、肘），却只有肘部一个电机，是典型的欠驱动、混沌系统。它模拟的是体操运动员挂在单杠上——手腕扭矩很小、髋部扭矩很大；也可类比为画图圆规式的步行模型：一端固定在地面，另一端是摆动腿，踝关节扭矩有限而髋部扭矩充足。任务是让系统从下垂状态摆到直立并保持平衡，轨迹由 SQP 求得。视频中由于摩擦，机器人到顶后仍在来回摆动，无法完全稳定——讲者说明这正是下一讲要处理的跟踪误差问题。

![Acrobot欠驱动双摆实验装置幻灯片，说明仅在肘部驱动并通过轨迹优化求解轨迹](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0018_01-05-21.jpg)
图注：Acrobot 欠驱动双摆幻灯片，仅在「肘」部驱动，轨迹由轨迹优化技术求得。

**固定翼飞机穿障**。飞机由弹射器发射，需要穿过间距小于一个翼展的 PVC 管障碍，做出 knife-edge（刀锋）机动，房间很小，最后撞进保护网。这里除了非平凡的空气动力学建模，还要处理障碍约束，同样用 SQP 求解轨迹。

![自主飞行器快速精确刀刃机动研究幻灯片，展示MIT/CSAIL机器人运动学组的论文标题页](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0019_01-07-33.jpg)
图注：MIT/CSAIL 的固定翼飞机刀锋机动工作，讲者用作 SQP 轨迹优化的第二个实例。

**实时规划与 funnel**。若机器人飞得很快，可能来不及在运行时求解轨迹优化。解决办法是离线预计算一族「funnel」——保证系统在扰动下仍留在其中的不变集，每个 funnel 对应一条轨迹与控制律；运行时只需在库中做碰撞检查，挑一个不撞障碍的 funnel 即可。视频中还展示了动作捕捉场地里飞机模型的实验场景。

![动作捕捉实验室中飞机模型实验场景，模型放置在木架上，周围布置多个摄像头和三脚架](/coursenotes/princeton-robotics-2026/l06-trajectory-optimization/kf_0020_01-09-37.jpg)
图注：动作捕捉实验室中的飞机实验场景，对应 funnel 库离线预计算、在线碰撞检查的实时规划思路。

讲者在结尾指出：以上所有视频都只讲了**规划**，真正执行时动力学不完美、有未建模气动、有阵风，轨迹必然偏离。下一讲的主题就是如何施加反馈控制把系统拉回轨迹。

---

## 要点回顾

- **微分平坦性的局限**：只能任意控制平坦输出（平面四旋翼为 $x,y$，三维为 $x,y,z,\text{yaw}$），无法约束 $\theta$ 或 roll/pitch；且系统未必平坦。
- **RRT + 动力学，思路一**：在状态空间建树、从树中采样状态、随机采样控制并积分。概率完备，但无探索、实践中无效。
- **RRT + 动力学，思路二**：保持 RRT 结构，把「直线段扩展」替换为求解边值问题，即轨迹优化。
- **线性化**：选标称点 $\bar x_0=[x_0,y_0,0,0,0,0]^T$、$\bar u_0=[mg,0]^T$，有 $f(\bar x_0,\bar u_0)=\bar 0$；一阶泰勒展开得 $\dot{\bar x}=A(\bar x-\bar x_0)+B(\bar u-\bar u_0)$。
- **$A$、$B$ 结果**：$A\in\mathbb{R}^{6\times6}$，仅 $\partial\dot x/\partial\dot x=\partial\dot y/\partial\dot y=\partial\dot\theta/\partial\dot\theta=1$ 与 $\partial\ddot x/\partial\theta=-g$ 非零；$B\in\mathbb{R}^{6\times2}$，仅 $\partial\ddot x/\partial u_1=1/m$、$\partial\ddot\theta/\partial u_2=1/I$ 非零。
- **离散化**：欧拉积分 $\bar x[t+\Delta t]\approx\bar x[t]+\Delta t[A(\bar x[t]-\bar x_0)+B(\bar u[t]-\bar u_0)]$。
- **QP 形式**：最小化 $\sum_t\|\bar u[t]\|_2^2$，约束为离散动力学、起止状态、多面体约束 $C\bar x[t]\le\bar d$；凸二次目标 + 线性约束 ⇒ 可毫秒级求解。
- **非线性系统**：SQP 迭代「线性化动力学与障碍约束 → 解 QP → 提高惩罚 → 重新线性化」；无收敛保证，故与 RRT 的短时域扩展配合使用。
- **实例**：Acrobot 摆起、固定翼飞机刀锋穿障均由 SQP 求得轨迹；实时性靠离线预计算 funnel 库 + 在线碰撞检查。
- **遗留问题**：规划出的轨迹在真实系统上会因模型误差与扰动而偏离，下一讲转入反馈控制。

---

## 视频来源

https://www.youtube.com/watch?v=ETOwJ-aPWe8
