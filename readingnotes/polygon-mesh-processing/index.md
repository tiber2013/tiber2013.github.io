---
title: Polygon Mesh Processing
description: Botsch 等著《Polygon Mesh Processing》中文读书笔记（含全书 143 幅插图视觉精讲）
---

# Polygon Mesh Processing

<p class="book-sub" style="font-size:15px;color:var(--vp-c-text-3);margin-top:-8px;">Mario Botsch · Leif Kobbelt · Mark Pauly · Pierre Alliez · Bruno Lévy — A K Peters, 2010</p>

<figure class="book-fig">
<img src="/readingnotes/polygon-mesh-processing/figures/cover.jpg" alt="Polygon Mesh Processing 封面" loading="lazy" style="max-height:360px;" />
</figure>

<dl class="book-meta">
  <dt>作者</dt><dd>Mario Botsch、Leif Kobbelt、Mark Pauly、Pierre Alliez、Bruno Lévy</dd>
  <dt>出版</dt><dd>A K Peters, Ltd.（CRC Press / Taylor &amp; Francis），2010</dd>
  <dt>ISBN</dt><dd>978-1-56881-426-1</dd>
  <dt>篇幅</dt><dd>前言 + 9 章正文 + 附录 A（全书共 243 页）</dd>
  <dt>本笔记</dt><dd>11 篇章节精读 · 143 幅全量原书插图 · 本地多模态模型视觉辅助整理</dd>
</dl>

## 这是一本什么书

图形学与数字几何处理（Digital Geometry Processing）领域最具代表性的经典专著之一，由 ETH Zurich、RWTH Aachen 与 INRIA 的五位几何处理学者在多年 SIGGRAPH / Eurographics 课程讲义基础上合著而成。

全书围绕**多边形网格（Polygon Mesh）**这一核心表示，系统串起一条完整的几何处理工程管线：从曲面表示与半边数据结构出发，打下离散微分几何与拉普拉斯–贝尔特拉米算子的数学地基，随后展开网格光顺去噪、参数化、重网格化、简化与形状逼近、模型修复、交互式变形，并在附录 A 给出稀疏线性系统（Cholesky / 共轭梯度 / 多重网格）的实测工程选型指南。

## 本笔记的定位与做法

这里发布的是按章整理的**中文读书笔记精读**（非原书逐字翻译），每章结构统一为：

- **本章定位** —— 明确本章在几何处理管线中的角色、前置数学依赖与下游应用。
- **本章要点** —— 提炼最核心的定理、复杂度结论与工程权衡。
- **核心内容与图文精讲** —— 完整保留本章全部原书插图，结合视觉读图给出中文图注与「图解重点」。
- **本章小结 & 复习自检清单** —— 浓缩公式选型对比，配合可勾选的复习自检项。

## 引用

```bibtex
@book{botsch2010polygon,
  title     = {Polygon Mesh Processing},
  author    = {Botsch, Mario and Kobbelt, Leif and Pauly, Mark and Alliez, Pierre and L\'evy, Bruno},
  year      = {2010},
  publisher = {A K Peters / CRC Press},
  isbn      = {978-1-56881-426-1}
}
```

## 版权与使用声明

::: warning 请先读这一段
原书《Polygon Mesh Processing》© 2010 A K Peters, Ltd.（All rights reserved）。

1. **本站内容为学习笔记精读与结构化摘要，非原书完整译本**，旨在辅助个人学习与知识梳理。
2. 文中插图版权归原出版方及原论文作者（ACM / Eurographics / IEEE 等）所有，此处仅作非商业个人学习研究引用并注明出处；如需正式引用请查阅并引用原书。
3. 笔记由本地多模态大模型结合原书结构与插图辅助整理，公式推导与实验数据请以原书为准。
4. 若版权方认为本系列笔记内容不妥，请联系删除，会立即处理。
:::

## 全书目录

<div class="part-block">
<h3>前言、正文与附录 <span class="part-en">Preface, Chapters 1–9 &amp; Appendix A</span></h3>
<ul class="ch-list">
  <li><a href="./preface">前言 · 几何处理管线与全书地图</a></li>
  <li><a href="./ch01-surface-representations">第 1 章 · 曲面表示</a></li>
  <li><a href="./ch02-mesh-data-structures">第 2 章 · 网格数据结构</a></li>
  <li><a href="./ch03-differential-geometry">第 3 章 · 微分几何与离散算子</a></li>
  <li><a href="./ch04-smoothing">第 4 章 · 网格光顺与去噪</a></li>
  <li><a href="./ch05-parameterization">第 5 章 · 网格参数化</a></li>
  <li><a href="./ch06-remeshing">第 6 章 · 重网格化</a></li>
  <li><a href="./ch07-simplification-and-approximation">第 7 章 · 网格简化与形状逼近</a></li>
  <li><a href="./ch08-model-repair">第 8 章 · 模型修复</a></li>
  <li><a href="./ch09-deformation">第 9 章 · 网格变形</a></li>
  <li><a href="./appendix-a-numerics">附录 A · 数值计算与稀疏线性系统求解</a></li>
</ul>
</div>

## 建议阅读路径

| 你的目标 | 建议路线 |
|---|---|
| 刚接触三维几何处理 | 顺序读前言 + 第 1–3 章（表示、数据结构、离散微分几何） |
| 做网格平滑、参数化、变形等基于 PDE 的算法 | 重点读第 3、4、5、9 章 + 附录 A（稀疏线性求解器选型） |
| 面向工业仿真 / 3D 打印 / 资产清理 | 重点读第 2、6、7、8 章（半边结构、重网格化、QEM 简化、模型修复） |
