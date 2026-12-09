---
title: "第 1 讲 · 生成算法数学基础（凸函数，Jensen不等式，KL散度）"
description: "RethinkFun 生成算法系列 中文图文笔记"
---

# RethinkFun-生成算法 L01：生成算法数学基础（凸函数，Jensen不等式，KL散度）

> **RethinkFun 生成算法系列 · L01** ｜ 11 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1gexMzpEc7)

## 核心结论

本讲为后续生成模型的推导梳理了三个核心数学基础：下凸函数、Jensen 不等式与 KL 散度。下凸函数的核心几何特征是曲线上任意两点的割线位于函数图形上方，由此结合线性插值与平行线等比例关系，可导出两点形式的基本不等式 $f(\lambda x_1 + (1-\lambda)x_2) \le \lambda f(x_1) + (1-\lambda)f(x_2)$。利用数学归纳法将其推广到带有非负归一化权重（$\lambda_i \ge 0,\ \sum \lambda_i = 1$）的任意点集，即得到 Jensen 不等式及其概率期望形式 $f(\mathbb{E}_x[x]) \le \mathbb{E}_x[f(x)]$。基于 $-\log(x)$ 为下凸函数的性质与 Jensen 不等式，可以直接证明衡量概率分布差异的指标——KL 散度 $D_{KL}(P\|Q)$ 满足非负性（$D_{KL}(P\|Q) \ge 0$），且在两分布完全一致时取零。

## 下凸函数的定义与几何证明 [00:00 - 03:43]

不同教材对“凸函数”的凹凸方向定义可能不同。为避免混淆，本讲统一讨论**下凸函数**（即函数曲线向下突出）。其最直观的几何性质是：**函数图像上任意两点的割线位于函数图形的上方**。

![下凸函数的割线几何示意图：函数曲线上两点x1、x2的割线位于曲线上方](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0001_00-00-22.jpg)

*图注：下凸函数的割线几何示意图——连接 $x_1$ 与 $x_2$ 对应函数点的黑色割线整体位于蓝色函数曲线上方。*

在数学上，对于下凸函数 $f(x)$ 与任意参数 $\lambda \in (0, 1)$，任取两点 $x_1, x_2$，先对自变量以 $\lambda$ 和 $1-\lambda$ 加权求和再代入 $f$，得到的函数值小于等于先分别计算 $f(x_1)$ 与 $f(x_2)$ 再按相同权重加权求和的结果：

$$
f(\lambda x_1 + (1-\lambda)x_2) \le \lambda f(x_1) + (1-\lambda)f(x_2)
$$

当取特殊情形 $\lambda = 0.5$ 时，$1-\lambda$ 也为 $0.5$，此时不等式退化为便于直观理解的算术平均形式：

$$
f\left(\frac{x_1 + x_2}{2}\right) \le \frac{f(x_1) + f(x_2)}{2}
$$

![下凸函数性质的算术平均形式表达](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0003_00-01-38.jpg)

*图注：$\lambda = 0.5$ 时，中点处函数值 $f\left(\frac{x_1+x_2}{2}\right)$ 明显低于割线中点纵坐标 $\frac{f(x_1)+f(x_2)}{2}$。*

为了在几何上严格说明一般情况 $\lambda \in (0,1)$ 的成立过程，可以在 $x_1$ 与 $x_2$ 之间任取一点 $x$：

1. **坐标表示**：将 $x_1$ 到 $x_2$ 的区间长度视为单位 $1$，设 $x$ 到 $x_2$ 的距离为 $\lambda \in (0, 1)$，则 $x_1$ 到 $x$ 的距离为 $1 - \lambda$。由此可得点 $x$ 的坐标：

$$
x = x_2 - \lambda(x_2 - x_1) = x_2 - \lambda x_2 + \lambda x_1 = \lambda x_1 + (1 - \lambda)x_2
$$

![凸函数割线插值示意图及参数λ的坐标公式推导](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0004_00-01-49.jpg)

*图注：$x_1$ 与 $x_2$ 之间任意一点 $x$ 的线性插值坐标推导。*

2. **纵坐标比例推导**：过点 $(x_1, f(x_1))$ 作平行于 $x$ 轴的水平线，并与过 $x$ 和 $x_2$ 的垂线相交。根据平行线切割线段成等比例的关系，割线上对应 $x$ 的点在 $y$ 轴方向上的分割比例同样满足 $1-\lambda$ 与 $\lambda$，因此该割线点的纵坐标为 $\lambda f(x_1) + (1-\lambda)f(x_2)$。由于割线位于下凸函数图形上方，图像上直观有：

$$
f(\lambda x_1 + (1-\lambda)x_2) \le \lambda f(x_1) + (1-\lambda)f(x_2)
$$

![下凸函数定义图解，标注了割线纵坐标与函数值的比较](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0007_00-03-26.jpg)

*图注：利用平行线等比例关系定位割线纵坐标 $\lambda f(x_1) + (1-\lambda)f(x_2)$，与曲线上的函数值 $f(\lambda x_1 + (1-\lambda)x_2)$ 形成上下对照。*

概括来说，下凸函数满足：**先对参数加权求和再代入下凸函数，小于等于先经过下凸函数再对函数值加权求和**。

## Jensen 不等式及其归纳法证明 [03:43 - 08:34]

### 1. 离散形式定义

将两点下凸性质推广到任意有限个点集 $\{x_i\}_{i=1}^M$，即可得到 **Jensen 不等式**（音译亦作詹森不等式）：对于下凸函数 $f(x)$ 与任意点集 $\{x_i\}$，若一组权重参数满足 $\lambda_i \ge 0$ 且 $\sum_{i=1}^M \lambda_i = 1$，则有：

$$
f\left(\sum_{i=1}^M \lambda_i x_i\right) \le \sum_{i=1}^M \lambda_i f(x_i)
$$

![下凸函数Jensen不等式的数学定义公式](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0008_00-04-10.jpg)

*图注：下凸函数 Jensen 不等式的一般离散形式定义。*

### 2. 数学归纳法证明

下面使用数学归纳法验证当点数 $M \ge 1$ 时该不等式恒成立：

- **基础情形（$M=1$ 与 $M=2$）**：
  - 当 $M=1$ 时，$\lambda_1 = 1$，不等式化为 $f(x_1) \le f(x_1)$，显然成立。
  - 当 $M=2$ 时，$\lambda_2 = 1 - \lambda_1$，不等式即变为下凸函数的两点定义 $f(\lambda_1 x_1 + (1-\lambda_1)x_2) \le \lambda_1 f(x_1) + (1-\lambda_1)f(x_2)$，成立。

![Jensen不等式在M=1和M=2时的具体展开形式](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0009_00-04-53.jpg)

*图注：Jensen 不等式在 $M=1$ 和 $M=2$ 时的基础情形展开。*

- **归纳假设与递推（$M \to M+1$）**：
  假设当点集规模为 $M$ 时不等式成立，下面证明当规模为 $M+1$（且 $\sum_{i=1}^{M+1} \lambda_i = 1$）时也成立。

  首先将第 $M+1$ 项从求和中单独拆出，并引入归一化权重 $\eta_i = \frac{\lambda_i}{1 - \lambda_{M+1}}$（$i=1,\dots,M$），把前 $M$ 项的加权和看作一个整体：

$$
\begin{aligned}
f\left(\sum_{i=1}^{M+1} \lambda_i x_i\right) &= f\left(\lambda_{M+1} x_{M+1} + \sum_{i=1}^M \lambda_i x_i\right) \\
&= f\left(\lambda_{M+1} x_{M+1} + (1 - \lambda_{M+1}) \sum_{i=1}^M \eta_i x_i\right)
\end{aligned}
$$

  注意到 $\lambda_{M+1}$ 与 $1 - \lambda_{M+1}$ 之和为 $1$，直接套用两点下凸函数的性质，可得：

$$
f\left(\sum_{i=1}^{M+1} \lambda_i x_i\right) \le \lambda_{M+1} f(x_{M+1}) + (1 - \lambda_{M+1}) f\left(\sum_{i=1}^M \eta_i x_i\right)
$$

![下凸函数Jensen不等式数学归纳法证明步骤](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0011_00-05-37.jpg)

*图注：从 $M$ 递推到 $M+1$ 时，提取 $\lambda_{M+1} x_{M+1}$ 并通过 $\eta_i$ 构造两点下凸形式。*

  接着验证新权重 $\eta_i$ 是否满足 Jensen 不等式的条件。由于 $\sum_{i=1}^{M+1} \lambda_i = 1$，有 $\sum_{i=1}^M \lambda_i = 1 - \lambda_{M+1}$，因此：

$$
\sum_{i=1}^M \eta_i = \frac{\sum_{i=1}^M \lambda_i}{1 - \lambda_{M+1}} = \frac{1 - \lambda_{M+1}}{1 - \lambda_{M+1}} = 1
$$

  （且各 $\eta_i \ge 0$）。由此可以对 $f\left(\sum_{i=1}^M \eta_i x_i\right)$ 应用 $M$ 时的归纳假设：

$$
f\left(\sum_{i=1}^M \eta_i x_i\right) \le \sum_{i=1}^M \eta_i f(x_i)
$$

  代回原不等式，将系数 $1 - \lambda_{M+1}$ 分配进求和项以还原 $\lambda_i = (1-\lambda_{M+1})\eta_i$，再把第 $M+1$ 项合并进求和符号中：

$$
\begin{aligned}
f\left(\sum_{i=1}^{M+1} \lambda_i x_i\right) &\le \lambda_{M+1} f(x_{M+1}) + (1 - \lambda_{M+1}) \sum_{i=1}^M \eta_i f(x_i) \\
&= \lambda_{M+1} f(x_{M+1}) + \sum_{i=1}^M \lambda_i f(x_i) \\
&= \sum_{i=1}^{M+1} \lambda_i f(x_i)
\end{aligned}
$$

  至此，$M+1$ 的情形得证，由数学归纳法完成 Jensen 不等式的证明。

![凸函数不等式推导的最终结论，得到Jensen不等式形式](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0015_00-08-09.jpg)

*图注：利用 $\sum_{i=1}^M \eta_i = 1$ 套用归纳假设并还原权重，得到 $M+1$ 项的最终结论。*

### 3. 概率期望形式

由于离散概率分布中的各个概率值天然满足非负（$\ge 0$）且加和为 $1$ 的条件，与权重 $\lambda_i$ 的要求完全一致，因此 Jensen 不等式在概率论中常写成如下期望形式：

$$
f(\mathbb{E}_x[x]) \le \mathbb{E}_x[f(x)]
$$

即：**随机变量先求期望再经过下凸函数 $f$，小于等于先经过 $f$ 再求期望**。

## KL 散度及其非负性证明 [08:34 - 10:51]

### 1. 定义与核心性质

**KL 散度**是用于衡量两个概率分布之间差异的指标。对于两个离散概率分布 $P(x)$ 与 $Q(x)$，$P$ 对 $Q$ 的 KL 散度定义为：

$$
D_{KL}(P\|Q) = \sum_{x} P(x) \log\frac{P(x)}{Q(x)}
$$

![KL散度的柱状图示例及定义公式，展示P(x)与Q(x)两个概率分布的差异](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0016_00-08-41.jpg)

*图注：两个离散分布 $P(x)$（蓝色）与 $Q(x)$（红色）在类别 $A, B, C$ 上的柱状图对比及 KL 散度定义公式。*

KL 散度具有以下关键性质：

- **非负性与零值条件**：$D_{KL}(P\|Q) \ge 0$。分布差异越大，KL 散度越大；当且仅当两个分布完全一致（对每个 $x$ 均有 $P(x) = Q(x)$）时，$\frac{P(x)}{Q(x)} = 1$，$\log 1 = 0$，此时 $D_{KL}(P\|Q) = 0$。
- **不对称性**：$D_{KL}(P\|Q) \neq D_{KL}(Q\|P)$，即 $P$ 对 $Q$ 的 KL 散度一般不等于 $Q$ 对 $P$ 的 KL 散度。
- **连续随机变量的推广**：对于连续型随机变量，KL 散度同样满足上述性质，定义式中的累加 $\sum_x$ 相应变为积分形式：

$$
D_{KL}(P\|Q) = \int P(x) \log\frac{P(x)}{Q(x)}\,\mathrm{d}x
$$

### 2. 利用 Jensen 不等式证明 KL 散度非负性

结合下凸函数与 Jensen 不等式，可以简洁地证明 $D_{KL}(P\|Q) \ge 0$：

1. **等价变形**：将对数内的分子与分母互换位置，并在 $\log$ 前添加负号以保持等式不变：

$$
D_{KL}(P\|Q) = \sum_{x} P(x)\left(-\log\frac{Q(x)}{P(x)}\right)
$$

2. **验证 Jensen 不等式条件**：由于 $P(x)$ 是概率质量函数，满足 $P(x) \ge 0$ 且 $\sum_x P(x) = 1$；同时 $-\log(x)$ 是一个**下凸函数**。
3. **应用 Jensen 不等式推导**：将 $P(x)$ 视为权重、$\frac{Q(x)}{P(x)}$ 视为自变量代入 $-\log(\cdot)$，先代入函数再加权求和的结果大于等于先加权求和再代入函数的结果：

$$
\begin{aligned}
\sum_{x} P(x)\left(-\log\frac{Q(x)}{P(x)}\right) &\ge -\log\left(\sum_{x} \frac{P(x)Q(x)}{P(x)}\right) \\
&= -\log \sum_{x} Q(x) \\
&= -\log 1 = 0
\end{aligned}
$$

其中最后两步利用了分子分母约去 $P(x)$ 以及概率质量函数 $Q(x)$ 累加为 $1$ 的性质，最终证得 $D_{KL}(P\|Q) \ge 0$。

![KL散度非负性的Jensen不等式推导过程](/coursenotes/rethinkfun-generative-models/l01-math-foundations/kf_0020_00-10-30.jpg)

*图注：借助 $\sum_x P(x)=1$、$-\log(x)$ 的下凸性以及 Jensen 不等式，完成 KL 散度非负性的完整推导。*

## 要点回顾

- **下凸函数**：任意两点割线位于曲线上方；对 $\lambda \in (0,1)$ 恒有 $f(\lambda x_1 + (1-\lambda)x_2) \le \lambda f(x_1) + (1-\lambda)f(x_2)$。
- **Jensen 不等式**：通过数学归纳法可将两点不等式推广到 $\lambda_i \ge 0$ 且 $\sum \lambda_i = 1$ 的任意点集，写作 $f\left(\sum_{i=1}^M \lambda_i x_i\right) \le \sum_{i=1}^M \lambda_i f(x_i)$；在概率期望下等价于 $f(\mathbb{E}_x[x]) \le \mathbb{E}_x[f(x)]$。
- **KL 散度**：离散形式为 $D_{KL}(P\|Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)}$（连续形式为积分），用于度量两分布差异，具有**非对称性**与**非负性**（$D_{KL}(P\|Q) \ge 0$，两分布一致时为 $0$）。
- **核心串联**：利用 $-\log(x)$ 为下凸函数及 $\sum_x P(x)=1$ 的性质，直接应用 Jensen 不等式即可证明 KL 散度非负性。

## 视频来源

https://www.bilibili.com/video/BV1gexMzpEc7
