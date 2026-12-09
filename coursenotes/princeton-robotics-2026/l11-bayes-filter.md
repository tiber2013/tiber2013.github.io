---
title: "第 11 讲 · 普林斯顿机器人学导论第 11 讲：贝叶斯滤波器"
description: "Princeton 机器人学导论（Fall 2026） 中文图文笔记"
---

# 普林斯顿机器人学导论第 11 讲：贝叶斯滤波器

> **Princeton 机器人学导论（Fall 2026） · L11** ｜ 77 分钟 ｜ [原视频](https://www.youtube.com/watch?v=mno8-hG7tJc)

**核心结论**：这一讲把上一讲提出的非确定性滤波器升级为概率版本——**贝叶斯滤波器**。它不再维护一个状态集合，而是维护状态上的概率分布 $bel(x_t)$；每个时间步依次做「动力学更新」（用 $p(x_t|x_{t-1},u_{t-1})$ 把上一时刻的信念向前传播）和「测量更新」（用贝叶斯法则把传感器模型 $p(z_t|x_t)$ 「翻转」成 $p(x_t|z_t)$）。贝叶斯法则在这里扮演的角色，正好对应非确定性滤波器中的原像运算：两者都是把「给定状态预测观测」的模型倒过来用。门开/关的例子演示了从 $0.5$ 的先验、经过一次测量到 $0.75$、再经过一次 push 动作与测量到 $0.983$ 的完整流程。贝叶斯滤波器在一般连续状态空间下不可精确计算，后续的卡尔曼滤波器和粒子滤波器是两条绕过这一困难的路线。

## 一、从非确定性滤波器到贝叶斯滤波器 [00:00 - 03:55]

上一讲讨论的状态估计方法是**非确定性滤波器**（non-deterministic filter）。它维护的是一个集合 $\hat{X}_t$，表示机器人可能处于的状态的集合。每个时间步分三步：

1. 用动力学把上一个集合向前传播：$f(\hat{X}_{t-1})$；
2. 计算测量值 $\bar{z}_t$ 的**原像**（pre-image）$h^{-1}(\bar{z}_t)$，即所有可能产生该观测的状态构成的集合；
3. 取两者交集：$\hat{X}_t = f(\hat{X}_{t-1}) \cap h^{-1}(\bar{z}_t)$。

这个流程概念清晰，但工程上问题很多：集合怎么表示、原像怎么算、怎么把集合通过动力学传播，都很难在真实问题里做。官方讲义把它归纳为三点：计算上难实现、结论往往过于保守、最后拿到的是一个集合，而控制器（例如 LQR 的 $\bar{u} = K\bar{x}$）需要的却是一个具体状态值——从集合里挑哪个代表元素并没有自然答案。

因此今天转向**概率方法**：不再维护集合，而是维护状态上的**信念**（belief）$bel(\bar{x}_t)$，即状态在时刻 $t$ 的概率分布。贝叶斯滤波器就是非确定性滤波器的概率类比。

![黑板板书展示贝叶斯滤波器主题及状态估计更新公式](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0001_00-03-50.jpg)
图注：黑板右上角列出非确定性滤波器的三步（动力学传播、计算 $h^{-1}(z_t)$、取交集），下方标出本讲主题 “Today: Bayes' filter”，说明贝叶斯滤波器是对这套流程的概率化改写。

## 二、概率论基础回顾 [03:59 - 18:55]

本节内容是复习，同时统一本课程后面要用的记号。主要参考 *Probabilistic Robotics* 第 2.2 节。

### 2.1 随机变量与概率

大写 $X$ 表示随机变量，小写 $x$ 表示它取到的具体结果。$p(X=x)$ 是随机变量取值为 $x$ 的概率，例如抛一枚有偏硬币时 $p(X=\text{heads}) = 0.7$、$p(X=\text{tails}) = 0.3$。为书写方便，课程中普遍把 $p(X=x)$ 简写成 $p(x)$，但需要记住这只是紧凑记号，完整含义仍是「随机变量取某结果的概率」。

概率归一化：

$$\sum_x p(x) = 1 \quad (\text{离散}), \qquad \int_{\mathcal{X}} p(x)\,dx = 1 \quad (\text{连续}).$$

![概率基础详细板书，包含随机变量定义及抛硬币概率示例](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0002_00-06-23.jpg)
图注：板书给出随机变量与结果的记号 $p(X=x)$，并用有偏硬币的例子写出 $p(X=\text{heads})=0.7$、$p(X=\text{tails})=0.3$，同时说明 $p(x)$ 是 $p(X=x)$ 的简写。

### 2.2 联合分布与独立性

两个随机变量的**联合分布**记为 $p(x,y)$，即 $p(X=x \text{ 且 } Y=y)$。若 $X$ 与 $Y$ **独立**，联合分布分解为边缘分布之积：

$$p(x,y) = p(x)\,p(y).$$

直观理解：先后独立地抛两枚硬币时，同时得到两个结果的概率就是各自概率相乘。变量不独立时，这个等式一般不成立。

![黑板上展示联合分布公式p(X=x and Y=y)及独立变量条件p(x,y)=p(x)p(y)](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0003_00-10-13.jpg)
图注：板书把联合分布写成 $p(x,y)=p(X=x \text{ and } Y=y)$，并单独列出独立条件下的分解式 $p(x,y)=p(x)p(y)$。

### 2.3 条件分布

**条件分布** $p(x|y)$ 表示在已知 $Y=y$ 的条件下 $X=x$ 的概率。课程直接把它定义为

$$p(x|y) \triangleq \frac{p(x,y)}{p(y)}, \qquad p(y) > 0.$$

一个自洽性检验：若 $X$ 与 $Y$ 独立，则

$$p(x|y) = \frac{p(x,y)}{p(y)} = \frac{p(x)p(y)}{p(y)} = p(x),$$

这与「知道 $Y$ 不会给 $X$ 提供额外信息」的直觉一致。

![黑板上展示的条件分布计算公式及独立性检验说明](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0004_00-12-46.jpg)
图注：板书给出条件分布的定义 $p(x|y) \triangleq p(x,y)/p(y)$，并紧接着做独立性检验，说明独立时条件分布退化为边缘分布 $p(x)$。

### 2.4 全概率定理

**全概率定理**（theorem of total probability）把联合分布沿某个变量求和（或积分）得到边缘分布，这一操作称为**边缘化**（marginalization）：

$$p(x) = \sum_y p(x,y) = \sum_y p(x|y)\,p(y) \quad (\text{离散}),$$

$$p(x) = \int p(x,y)\,dy = \int p(x|y)\,p(y)\,dy \quad (\text{连续}).$$

![黑板上展示全概率定理的离散与连续形式推导](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0005_00-15-19.jpg)
图注：板书同时写出全概率定理的离散形式（对 $y$ 求和）与连续形式（对 $y$ 积分），并注明通过 $p(x,y)=p(x|y)p(y)$ 把联合分布改写为条件概率乘边缘概率。

### 2.5 贝叶斯法则

**贝叶斯法则**（Bayes' rule）是整堂课最重要的工具，它让我们可以「反转」条件概率：

$$p(x|y) = \frac{p(y|x)\,p(x)}{p(y)} = \frac{p(y|x)\,p(x)}{\sum_{x'} p(y|x')\,p(x')}.$$

推导只有两步。由条件概率定义 $p(x|y) = p(x,y)/p(y)$，而联合分布又可写成 $p(x,y) = p(y|x)p(x)$，于是

$$p(x|y)\,p(y) = p(x,y) = p(y|x)\,p(x) \;\Longrightarrow\; p(x|y) = \frac{p(y|x)\,p(x)}{p(y)}.$$

第二个等号是把分母 $p(y)$ 再用一次全概率定理展开。贝叶斯法则的意义在于：我们通常只知道「给定状态时观测的分布」$p(y|x)$，而机器人真正需要的是「给定观测时状态的分布」$p(x|y)$，贝叶斯法则完成的正是这个方向的翻转。

![黑板上的贝叶斯定理推导与概率分布定义](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0006_00-19-09.jpg)
图注：板书列出贝叶斯法则 $p(y|x) = p(x|y)p(y)/p(x)$ 及其两行证明，从条件概率定义出发把 $p(x,y)$ 改写成 $p(y|x)p(x)$ 后整理即得。

## 三、门状态估计示例：传感器模型与一次测量更新 [18:55 - 46:45]

为把贝叶斯滤波器讲具体，课程用一个简化例子贯穿本节（改编自 *Probabilistic Robotics* 第 2.4.2 节）：一个机器人面对一扇门，需要判断门是「开」还是「关」。状态是二值的，$X_t \in \{\text{is open}, \text{is closed}\}$，机器人带有一个不完美的传感器，$Z_t$ 是传感器读数对应的随机变量。

![带有不完美传感器和门的机器人定位模型](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0007_00-21-42.jpg)
图注：板书左上角标出例子出处与机器人/门的定位模型，右下角注明 $p(Z_t)$ 为传感器随机变量，说明这是一个用不完美传感器估计门开/关状态的简化场景。

### 3.1 传感器模型

传感器模型由四个条件概率给定：

$$
\begin{aligned}
p(Z_t = \text{sense open} \mid X_t = \text{is open}) &= 0.6,\\
p(Z_t = \text{sense closed} \mid X_t = \text{is open}) &= 0.4,\\
p(Z_t = \text{sense open} \mid X_t = \text{is closed}) &= 0.2,\\
p(Z_t = \text{sense closed} \mid X_t = \text{is closed}) &= 0.8.
\end{aligned}
$$

注意这不是一个「对称」的传感器：门关着时传感器更可靠（出错概率 $0.2$），门开着时更不可靠（出错概率 $0.4$）。这和上一讲的确定性传感器模型 $h(x) = z$ 是同一个角色的概率版本——上一讲假设「给定状态就能唯一确定观测」，这里允许观测出错。

演讲者特别指出，这四个数在贝叶斯滤波器中是**作为输入假定已知**的；实际中需要通过实验标定（把传感器放在大量已知开/关状态的门前做经验统计），或者直接采用传感器厂商给出的误差率。

![不完美传感器条件概率公式的完整板书，包含独立变量（Independent variables）的定义](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0008_00-24-15.jpg)
图注：板书完整写出不完美传感器的四个条件概率：门开时正确报开 $0.6$、误报关 $0.4$；门关时正确报关 $0.8$、误报开 $0.2$。右侧另写有独立变量的定义作为记号提醒。

### 3.2 先验信念与 t=1 的测量更新

在收到任何测量之前，假设机器人对门的状态没有偏好：

$$p(X_1 = \text{is open}) = p(X_1 = \text{is closed}) = 0.5.$$

设在 $t=1$ 时传感器报告门是开的，即 $Z_1 = \text{sense open}$。我们要算的是**后验信念**

$$bel(X_1 = \text{is open}) \triangleq p(X_1 = \text{is open} \mid Z_1 = \text{sense open}).$$

按贝叶斯法则展开：

$$bel(X_1 = \text{is open}) = \frac{p(Z_1 = \text{sense open} \mid X_1 = \text{is open})\,p(X_1 = \text{is open})}{p(Z_1 = \text{sense open})}.$$

分子是「传感器模型 × 先验」：

$$0.6 \times 0.5 = 0.3.$$

分母用全概率定理：

$$
\begin{aligned}
p(Z_1 = \text{sense open}) &= p(Z_1 = \text{sense open} \mid X_1 = \text{is open})\,p(X_1 = \text{is open})\\
&\quad + p(Z_1 = \text{sense open} \mid X_1 = \text{is closed})\,p(X_1 = \text{is closed})\\
&= 0.6 \times 0.5 + 0.2 \times 0.5 = 0.4.
\end{aligned}
$$

于是

$$bel(X_1 = \text{is open}) = \frac{0.3}{0.4} = 0.75.$$

由于门只有开、关两种状态，信念在状态上必须归一化，所以

$$bel(X_1 = \text{is closed}) = 1 - 0.75 = 0.25.$$

直觉上，机器人原来对门开只有 $0.5$ 的信心，收到一次「开」的观测后提升到 $0.75$——但远没有到确信，因为传感器本身有 $0.4$ 的误报率。

![黑板上展示 t=1 时刻贝叶斯规则在状态估计中的应用公式](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0010_00-31-55.jpg)
图注：板书把 $t=1$ 时刻的信念定义为 $bel(X_1=\text{is-open}) \triangleq p(X_1=\text{is-open} \mid Z_1=\text{is-open})$，并注明这一时刻收到传感器读数 “open”，这是贝叶斯法则应用的起点。

![黑板上展示全概率公式计算和更新后的信念值，得出门状态的后验概率](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0014_00-44-41.jpg)
图注：黑板下方写出分母用全概率定理展开为 $0.6\times 0.5 + 0.2\times 0.5$，并给出更新后的信念 $p(X_1=\text{open}|Z_1=\text{open})=0.75$、$p(X_1=\text{closed}|Z_1=\text{open})=0.25$。

课堂上讨论了两个值得记住的点：

- **退化先验**：如果先验被设成绝对确定（概率 $1$），贝叶斯更新不会改变它——「你已经有信仰了，再多证据也说服不了你」。实际中不应把先验设成 $0$ 或 $1$，否则滤波器失去修正能力。
- **信念归一化**：所有可能状态的信念之和为 $1$。本例只有两个状态，所以由 $0.75$ 直接得到 $0.25$；若门有「半开」「微开」等多个状态，则要对所有状态分别归一化。

### 3.3 与非确定性滤波器的对照

演讲者强调，贝叶斯法则在这里的角色，恰好对应非确定性滤波器中的**原像**运算：

- 非确定性滤波器里，传感器模型是 $h: x \mapsto z$，已知状态能预测观测，但运行时机器人拿到的是观测 $z$，需要反过来求「哪些状态能产生这个观测」，这就是 $h^{-1}(\bar{z}_t)$。
- 贝叶斯滤波器里，传感器模型是 $p(z|x)$，已知状态能给出观测的分布，但运行时机器人拿到的是观测 $z$，需要的是 $p(x|z)$。贝叶斯法则正是把这个条件概率「翻过来」。

因此，两者的结构完全平行：一个是集合层面的取原像，一个是概率层面的条件翻转。

## 四、引入动力学：动作后的预测 [46:50 - 62:15]

前面的例子只有测量、没有动作。现在给机器人一个动作：$U_{t-1} = \text{push}$，即推门。这是它唯一可用的动作。相应的**动力学模型**同样由条件概率给出：

$$
\begin{aligned}
p(X_t = \text{is open} \mid X_{t-1} = \text{is open}, U_{t-1} = \text{push}) &= 1,\\
p(X_t = \text{is closed} \mid X_{t-1} = \text{is open}, U_{t-1} = \text{push}) &= 0,\\
p(X_t = \text{is open} \mid X_{t-1} = \text{is closed}, U_{t-1} = \text{push}) &= 0.8,\\
p(X_t = \text{is closed} \mid X_{t-1} = \text{is closed}, U_{t-1} = \text{push}) &= 0.2.
\end{aligned}
$$

含义：门本来就开着时推一下，它以概率 $1$ 保持开着；门本来关着时推一下，有 $0.8$ 的概率被推开、$0.2$ 的概率推门失败仍关着。与传感器模型一样，这些概率被假定为已知，实际中要靠大量实验标定。

![黑板上关于门状态动力学的条件概率公式推导](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0016_00-49-47.jpg)
图注：板书给出推门动作下的四行动力学条件概率：门开时推后仍开概率为 $1$，门关时推后变开概率为 $0.8$、仍关概率为 $0.2$。

### 4.1 动力学更新公式

在 $t=2$，即执行 push 之后、收到下一次测量之前，机器人要把上一时刻的后验信念 $bel(x_1)$ 通过动力学向前传播，得到**预测信念** $\overline{bel}(x_2)$。对门开着这一状态，用全概率定理对所有可能的上一时刻状态求和：

$$
\begin{aligned}
\overline{bel}(X_2 = \text{is open}) &= \sum_{x_1} p(X_2 = \text{is open} \mid x_1, U_1 = \text{push})\,bel(x_1)\\
&= p(X_2 = \text{is open} \mid X_1 = \text{is open}, U_1 = \text{push})\,bel(X_1 = \text{is open})\\
&\quad + p(X_2 = \text{is open} \mid X_1 = \text{is closed}, U_1 = \text{push})\,bel(X_1 = \text{is closed}).
\end{aligned}
$$

代入数值（$bel$ 用上一节算出的 $0.75$ 和 $0.25$）：

$$\overline{bel}(X_2 = \text{is open}) = 1 \times 0.75 + 0.8 \times 0.25 = 0.75 + 0.20 = 0.95,$$

$$\overline{bel}(X_2 = \text{is closed}) = 0.05.$$

结果符合直觉：机器人本来就有 $0.75$ 的信心认为门开着，而 push 这个动作「对开门有利」——门开着时推一下必定还开着，门关着时也有 $0.8$ 概率被推开。综合起来信心从 $0.75$ 上升到 $0.95$。

![黑板上讲解马尔可夫定位中执行动作后的更新信念公式及传感器条件概率](/coursenotes/princeton-robotics-2026/l11-bayes-filter/kf_0019_00-57-27.jpg)
图注：板书把动力学更新写成两项求和的形式，即对上一时刻两个可能状态分别用动力学概率加权：$bel(X_2=\text{open}) = p(X_2=\text{open}|X_1=\text{open},U_{t-1}=\text{push}) + p(X_2=\text{open}|X_1=\text{closed},U_{t-1}=\text{push})$。

### 4.2 关于动作下标的注记

官方讲义特别提醒：*Probabilistic Robotics* 教材把动力学模型写成 $p(X_t \mid X_{t-1}, U_t)$，而本课程用 $p(X_t \mid X_{t-1}, U_{t-1})$，即把动作下标对齐到「动作发生在上一时刻、影响当前状态」。两种写法只是约定不同，把教材的 $

## 要点回顾

- 非确定性滤波维护状态集合，计算上难、偏保守，且给控制器的是集合而非单点。
- 概率方法用信念 $bel(x_t)$ 表示状态分布，预测+更新构成贝叶斯滤波递推。
- 马尔可夫假设把历史压缩为 $x_{t-1}$；观测独立假设让 $z_t$ 只依赖当前状态。
- 递推形状：先由 $u_t$ 做预测（全概率公式），再用 $z_t$ 做更新（贝叶斯规则）。

## 视频来源

https://www.youtube.com/watch?v=mno8-hG7tJc
