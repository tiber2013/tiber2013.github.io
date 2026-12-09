---
title: "第 2 讲 · 大模型微调看这个视频就够了 SFT NEFTune"
description: "RethinkFun 大模型训练系列 中文图文笔记"
---

# RethinkFun-大模型训练看这个就够了 L02：大模型微调看这个视频就够了 SFT NEFTune

> **RethinkFun 大模型训练系列 · L02** ｜ 13 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1gmWDeLEMZ)

## 核心结论

大语言模型的指令微调（Supervised Fine-Tuning，SFT）位于预训练之后，它与预训练采用完全相同的网络结构和基本一致的损失函数，核心差异在于训练数据形态与微调技巧。为让模型学会遵循指令并高质量作答，SFT 实践中有三项关键技术：**Chat Template** 保证与原厂模型一致的对话格式及特殊 Token 边界，**Completions Only** 通过 `loss_mask` 将交叉熵损失聚焦于模型回答部分，**NEFTune** 通过向词嵌入向量注入经序列总维度平方根归一化的均匀随机噪声实现文本数据增强。在工程落地上，Hugging Face 的 `trl` 库通过 `SFTTrainer`、`SFTConfig` 与 `DataCollatorForCompletionOnlyLM` 对上述机制做了开箱即用的封装，并支持结合 QLoRA 与 `accelerate` 进行高效及分布式训练。

## 指令微调（SFT）的定位与核心原理 [00:00 - 01:26]

神经网络训练最核心的三要素是**网络结构**、**Loss 函数**与**训练数据**。大模型的指令微调（SFT，监督微调）并不是重新学习知识，而是在预训练之后激发模型正确“表达知识”的阶段：

- **预训练阶段**：大模型几乎所有的知识和底层能力都在预训练阶段获得，但预训练基座模型只会根据上文进行自然续写，尚不知道如何直接回答用户提问（例如输入“中国的首都在哪里”，它可能会接着续写“美国的首都在哪里”，而不是给出答案）。
- **指令微调（SFT）阶段**：在预训练模型基础上，通过问答/对话形式的微调，让模型学会用已掌握的知识直接、规范地回答问题。
- **与预训练的本质关系**：SFT 与预训练在**网络结构上完全相同**，**Loss 函数基本相同**，最大的区别在于**训练数据**以及围绕对话数据设计的三项关键微调技术（Chat Template、Completions Only、NEFTune），工程上则可由 `SFTTrainer` 统一实现。

![大模型微调主题页，列出Chat Template、Completions only、NEFTune三个要点及SFTTrainer工具](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0001_00-00-00.jpg)

*图注：本节课程核心脉络——三大微调核心概念与 `SFTTrainer` 工具。*

## Chat Template：对话格式与特殊 Token [01:26 - 04:38]

### 原厂对话模板的一致性原则

开源大模型通常会同时发布预训练版（Base）与指令微调版（Instruct/Chat）。模型在出厂指令微调时已经固定了一套**对话模板（Chat Template）**。当我们在特定业务领域继续做 SFT 时，**必须与原厂模型的 Chat Template 保持严格一致**，才能使模型正确识别提问边界、作答时机与停止时机，从而获得最佳微调效果。

在 Hugging Face 生态中，一段标准对话被表示为由字典组成的列表（`list[dict]`），每个字典包含两个字段：

- `role`（角色）：常见取值包括 `system`（系统设定）、`user`（用户输入）和 `assistant`（模型回答）。
- `content`（内容）：对应角色的具体文本内容。

以 Llama 3.1 的对话模板为例，转换后的文本会插入 `<|begin_of_text|>`、`<|start_header_id|>`、`<|end_header_id|>` 和 `<|eot_id|>` 等特殊 Token，用于标明序列起止、角色切换与轮次结束：

![Chat Template示例：将JSON格式的多轮对话（system/user/assistant）转换为带特殊token的模板格式](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0002_00-02-00.jpg)

*图注：JSON 格式的多轮对话经 Llama 3.1 Chat Template 转换为带特殊 Token 的序列。*

### Tokenizer 配置与模板应用

每个大模型都与自身的 `tokenizer` 及其 `chat_template` 唯一对应，模板定义（通常为 Jinja 模板字符串）直接保存在模型目录的 `tokenizer_config.json` 文件中。视频中以 `tokenizer_config.json`（画面示例为 `Qwen2Tokenizer` 配置，包含 `chat_template`、`additional_special_tokens`、`model_max_length: 32768` 等字段）展示了配置结构，同时特别提醒：**早期版本的 Llama 3.1 在 `tokenizer_config.json` 的 `chat_template` 中存在 Bug**，使用前需要注意检查并修正模板配置。

![Qwen2Tokenizer的tokenizer_config.json配置文件代码](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0003_00-03-21.jpg)

*图注：`tokenizer_config.json` 中的 `chat_template` 与特殊 Token 配置示例。*

在代码中使用 `tokenizer.apply_chat_template(...)` 即可自动完成格式转换：

1. **格式化完整对话（训练准备）**：当 `dialog` 已包含 `assistant` 回答且设 `tokenize=False` 时，方法会返回拼接好特殊 Token 的完整文本字符串。

```python
dialog = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "天空为什么是蓝色的？"},
    {"role": "assistant", "content": "这是由于光的散射引起的。"}
]
msg = tokenizer.apply_chat_template(dialog, tokenize=False)
```

![使用apply_chat_template处理对话的代码示例](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0004_00-03-34.jpg)

2. **推理阶段拼接生成提示（`add_generation_prompt=True`）**：推理时只提供 `system` 和 `user` 内容，并将 `add_generation_prompt` 设为 `True`。模板会在末尾自动追加 `<|start_header_id|>assistant<|end_header_id|>` 引导模型开始作答，模型随后生成答案与结束符 `<|eot_id|>`。

```python
dialog = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "天空为什么是蓝色的？"}
]
msg = tokenizer.apply_chat_template(dialog, tokenize=False, add_generation_prompt=True)
```

![推理时大模型输入输出的格式化文本示例](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0005_00-03-47.jpg)

### 最简微调实现及其局限

基于 `apply_chat_template` 可以写出一个极简的指令微调闭环：加载模型与分词器，构建优化器，将 `dialog` 转为张量输入，把 `labels` 直接设为 `input_ids` 的克隆，前向传播后对 `output.loss` 执行反向传播与参数更新，最后保存模型。

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "./models/Meta-Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(model_path).to("cuda")
optimizer = torch.optim.AdamW(model.parameters())

dialog = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "天空为什么是蓝色的？"},
    {"role": "assistant", "content": "这是由于光的散射引起的。"}
]
input = tokenizer.apply_chat_template(dialog, return_tensors="pt")
input = {k: v.to("cuda") for k, v in input.items()}

# 设置 labels 和 inputs 一致（对整段对话所有 Token 计算 Loss）
input["labels"] = input["input_ids"].clone()
output = model(**input)

loss = output.loss
loss.backward()
optimizer.step()
optimizer.zero_grad()

model.save_pretrained("output_dir")
```

![PyCharm中LLM微调训练脚本代码及终端训练日志输出，包含模型加载、对话模板、loss计算和模型保存](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0006_00-04-14.jpg)

*图注：全序列计算 Loss 的最简微调脚本与 PyCharm 运行环境。*

上述最简实现虽然能跑通，但会把 `system` 与 `user` 等提示词也一并纳入 Loss 计算。系统提示词在每个样本中几乎完全重复，没有必要反复计算 Loss，更重要的是，模型应当把优化注意力集中在“如何回答问题”上。

## Completions Only：仅对回答部分计算 Loss [04:38 - 08:28]

### 核心动机与自回归 Loss Mask 机制

**Completions Only** 指在微调时**只针对模型回答（Assistant Completion）及其结束符部分计算损失**，忽略系统提示和用户提问部分的损失。

![LLM对话模板的token化示例，展示system/user/assistant角色的特殊token结构，标注只对回答部分计算loss](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0007_00-04-54.jpg)

*图注：Completions Only 示意图——仅蓝色标出的回答及 `<|eot_id|>` 部分参与 Loss 计算。*

因果语言模型采用自回归（Next-Token Prediction）方式训练：输入序列第 $t$ 个位置的隐状态输出 $\text{logits}_t$ 用于预测第 $t+1$ 个位置的真实标签 $y_t = \text{input\_ids}_{t+1}$。因此，若序列长度为 $L$：
- 模型输出取 `logits[:, :-1, :]`（舍弃最后一个位置，因为没有下一个标签）；
- 标签取 `input_ids[:, 1:]`（整体左移一位）。

在此基础上引入一个长度为 $L - 1$ 的二值掩码 `loss_mask`（$m_t \in \{0, 1\}$）：不需要计算 Loss 的提示部分标记为 `0`，需要计算 Loss 的回答部分标记为 `1`。先以 `reduction="none"` 计算每个位置的交叉熵损失，再乘以 `loss_mask` 并求均值：

$$\mathcal{L} = \frac{1}{B(L-1)} \sum_{b=1}^{B} \sum_{t=1}^{L-1} m_{b,t} \cdot \text{CrossEntropy}\!\left(\text{logits}_{b,t},\, y_{b,t}\right)$$

具体定位回答起点的方法是：设定标志回答开始的特殊 Token 字符串（Llama 3.1 中为 `<|start_header_id|>assistant<|end_header_id|>\n\n`），将其编码为 `end_ids`。在每个样本的 `input_id` 中从后向前匹配 `end_ids`：
- 找到匹配起始下标 `i` 后，将索引 `i + end_id_len - 1` 之前的所有掩码位置设为 `0`（减 `1` 是因为标签左移了一位），之后保持为 `1`；
- 若遍历到 `i == 0` 仍未匹配到（说明提示过长导致回答部分在截断后完全丢失），则将整条样本的 `loss_mask` 全置为 `0`。

![loss mask机制的完整示意图，上方展示token序列与mask对应关系（0/1标记），下方为构建loss_mask的Python代码实现](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0008_00-05-18.jpg)

*图注：`loss_mask` 与自回归 Token 预测序列的对齐关系及核心掩码构建逻辑。*

### 完整 PyTorch 训练实现

实际训练中，指令微调数据通常以 JSON Lines 格式保存，每条样本包含 `query` 与 `answer` 字段（视频中示例文件 `./data/sft_data.json` 共 10 条数据）。

![SFT训练数据文件data.json的内容与训练完成日志](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0009_00-07-08.jpg)

*图注：包含 `query` 与 `answer` 字段的 SFT 训练数据及运行日志。*

工程实现分为以下三个核心环节：

1. **数据集封装（`SFTDataset`）**：读取 JSON 数据后，在 `__getitem__` 中构造含 `system` / `user` / `assistant` 的 `dialog`，调用 `tokenizer.apply_chat_template(dialog, tokenize=False)` 返回格式化后的文本；随后通过 `BitsAndBytesConfig` 4-bit 量化加载基座模型并注入 LoRA（`LoraConfig`、`get_peft_model`）进行参数高效微调。
2. **批整理与掩码生成（`sft_collate` + `DataLoader`）**：在 `sft_collate` 中对一个 Batch 进行统一分词、Padding 与截断，并按前述逆向匹配算法生成 `loss_mask`，最后用 `functools.partial` 绑定 `tokenizer`、`end_str` 与 `max_length` 传入 `DataLoader`。

```python
def sft_collate(batch, tokenizer, end_str, max_length):
    inputs = tokenizer(batch, max_length=max_length, padding=True, truncation=True)
    input_ids = inputs["input_ids"]
    input_len = len(input_ids[0])
    end_ids = tokenizer(end_str)["input_ids"]
    end_id_len = len(end_ids)
    loss_mask = []
    for input_id in input_ids:
        for i in range(len(input_id) - end_id_len, -1, -1):
            if input_id[i:i + end_id_len] == end_ids:
                mask = [1] * (input_len - 1)
                mask[:i + end_id_len - 1] = [0] * (i + end_id_len - 1)
                loss_mask.append(mask)
                break
        if i == 0:  # 所有回答部分都被截断
            loss_mask.append([0] * (input_len - 1))
    inputs = {k: torch.tensor(v) for k, v in inputs.items()}
    loss_mask = torch.tensor(loss_mask)
    return inputs, loss_mask

collate_fn = functools.partial(
    sft_collate,
    tokenizer=tokenizer,
    end_str="<|start_header_id|>assistant<|end_header_id|>\n\n",
    max_length=50
)
sft_dataset = SFTDataset("./data/sft_data.json", tokenizer)
data_loader = DataLoader(sft_dataset, batch_size=2, collate_fn=collate_fn, shuffle=True)
epoch = 10
```

![SFT训练脚本中loss_mask构建与collate_fn配置代码](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0010_00-07-48.jpg)

3. **训练循环与 Masked Loss 计算**：将 `inputs` 与 `loss_mask` 移至 GPU，对齐 `logits[:, :-1, :]` 和 `inputs["input_ids"][:, 1:]` 并展平，计算逐 Token 交叉熵后与 `loss_mask` 相乘并求均值，再反向传播更新参数。

```python
for i in range(epoch):
    for inputs, loss_mask in data_loader:
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        loss_mask = loss_mask.to("cuda")
        logits = model(**inputs).logits[:, :-1, :]
        labels = inputs["input_ids"][:, 1:]
        logits = logits.reshape(-1, logits.size(-1))
        labels = labels.reshape(-1)
        loss_mask = loss_mask.reshape(-1)

        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        loss = loss * loss_mask
        loss = torch.mean(loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(loss.item())
```

![SFT训练循环中模型前向传播与loss计算代码](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0011_00-08-02.jpg)

*图注：Completions Only 训练循环中 `logits` 与 `labels` 错位对齐及掩码加权 Loss 实现。*

## NEFTune：在 Embedding 空间注入噪声的数据增强 [08:28 - 11:37]

### 从图像数据增强到文本语义空间扰动

在计算机视觉领域，数据增强（旋转、翻转、裁剪、亮度调整等）能够以有限样本生成多样变体，显著提升模型的精度与泛化能力。然而在指令微调中，高质量问答数据往往依赖人工构造与采集，相对于大模型庞大的参数量而言样本规模十分有限，而离散文本又很难像图像那样直接做几何变换。

![图像领域的数据增强示例，展示一只猫的原图及多种变换后的增强效果](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0012_00-08-55.jpg)

*图注：图像领域可通过旋转、裁剪等几何变换扩充样本多样性。*

**NEFTune（Noisy Embeddings Fine-Tuning）** 利用了词嵌入（Word Embedding）的连续语义空间性质：Token 进入大模型的第一步就是映射为 Embedding 向量，而在 Embedding 空间中，语义相近的词（如“跳/蹦”、“漂亮/美丽”、“老师/导师”、“妻子/夫人”）距离彼此非常接近。如果在训练时给每个 Token 的 Embedding 随机注入微小噪声，就相当于让原始词在语义邻域内发生轻微“漂移”，从而在不改变文本语法结构的前提下增加样本丰富度，抑制过拟合并提升模型泛化性与回答质量。

![Word Embedding 二维可视化散点图，展示近义词在向量空间中的聚类关系](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0013_00-09-22.jpg)

*图注：Word Embedding 向量空间中近义词的邻近分布特征。*

### 噪声幅度公式与长度归一化原理

NEFTune 的实现仅需在 Embedding 输出之后插入几行噪声注入代码：

1. 设定超参数噪声强度系数 $\alpha$（如 `neftune_noise_alpha = 10`）；
2. 根据 `input_ids` 计算原始词嵌入张量 $E$，其后两维分别为序列长度 $L$（`size(1)`）和嵌入维度 $d$（`size(2)`），序列总维度为 $L \cdot d$；
3. 计算均匀分布噪声的幅值边界：

$$\text{mag\_norm} = \frac{\alpha}{\sqrt{L \cdot d}}$$

4. 从均匀分布 $\mathcal{U}(-\text{mag\_norm}, +\text{mag\_norm})$ 中采样与 $E$ 同形状的随机噪声 $\epsilon$ 并叠加到原始 Embedding 上：

$$\tilde{E} = E + \epsilon, \qquad \epsilon \sim \mathcal{U}\!\left(-\frac{\alpha}{\sqrt{L \cdot d}},\, \frac{\alpha}{\sqrt{L \cdot d}}\right)$$

**为什么要除以 $\sqrt{L \cdot d}$？** 可以把加噪前后的整个序列视为 $(L \cdot d)$ 维向量空间中的两个点。在这个空间里，两点间的欧氏距离会随维度的平方根 $\sqrt{L \cdot d}$ 增长。用 $\alpha$ 除以 $\sqrt{L \cdot d}$ 进行归一化，可以保证**不同序列长度 $L$ 的文本样本，在加入噪声后与原样本在嵌入空间中的欧氏距离保持同一量级**，避免长序列受到过大的累积扰动。

```python
neftune_noise_alpha = 10
for i in range(epoch):
    for inputs, loss_mask in data_loader:
        input_ids = inputs.pop("input_ids")
        input_embeddings = model.base_model.model.model.embed_tokens(input_ids)
        dims = torch.tensor(input_embeddings.size(1) * input_embeddings.size(2))
        mag_norm = neftune_noise_alpha / torch.sqrt(dims)
        input_embeddings = input_embeddings + torch.zeros_like(input_embeddings).uniform_(-mag_norm, mag_norm)
        inputs["inputs_embeds"] = input_embeddings
```

![NeFTune 噪声注入的代码实现，对 input_embeddings 添加均匀随机噪声](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0014_00-09-50.jpg)

*图注：NEFTune 核心实现——弹出 `input_ids`，经 `embed_tokens` 加噪后通过 `inputs_embeds` 传入模型。*

### 论文效果对比与完整代码集成

根据 NEFTune 原论文在 LLaMA-2-7B 上的 AlpacaEval 胜率评测，注入噪声微调后模型在多个主流指令数据集上的对话生成质量均获得大幅提升（视频口述总结平均提升超 10%）：
- **Alpaca**：29.8% $\rightarrow$ 64.7%（+34.9 个百分点）
- **Evol-Instruct**：70.3% $\rightarrow$ 79.6%（+9.3 个百分点）
- **ShareGPT**：68.7% $\rightarrow$ 76.3%（+7.5 个百分点）
- **OpenPlatypus**：62.0% $\rightarrow$ 70.6%（+8.6 个百分点）
- **Average**：57.7% $\rightarrow$ 72.8%（+15.1 个百分点）

![LLaMA-2-7B模型在不同数据集上使用NEFT微调前后的AlpacaEval胜率对比图](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0015_00-10-52.jpg)

*图注：NEFTune 论文中 LLaMA-2-7B 在不同数据集上的 AlpacaEval 胜率对比。*

在手动训练脚本中，只需将 Completions Only 训练循环里的 `input_ids` 替换为加噪后的 `inputs_embeds`，并保留原 `input_ids[:, 1:]` 作为 `labels`，其余掩码加权与反向传播逻辑完全无需改动：

```python
sft_dataset = SFTDataset("./data/sft_data.json", tokenizer)
data_loader = DataLoader(sft_dataset, batch_size=2, collate_fn=collate_fn, shuffle=True)
epoch = 10
neftune_noise_alpha = 10

for i in range(epoch):
    for inputs, loss_mask in data_loader:
        input_ids = inputs.pop("input_ids")
        input_embeddings = model.base_model.model.model.embed_tokens(input_ids)
        dims = torch.tensor(input_embeddings.size(1) * input_embeddings.size(2))
        mag_norm = neftune_noise_alpha / torch.sqrt(dims)
        input_embeddings = input_embeddings + torch.zeros_like(input_embeddings).uniform_(-mag_norm, mag_norm)
        inputs["inputs_embeds"] = input_embeddings

        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        loss_mask = loss_mask.to("cuda")
        logits = model(**inputs).logits[:, :-1, :]
        labels = input_ids[:, 1:].to("cuda")
        logits = logits.reshape(-1, logits.size(-1))
        labels = labels.reshape(-1)
        loss_mask = loss_mask.reshape(-1)

        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        loss = loss * loss_mask
        loss = torch.mean(loss)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(loss.item())
```

![NEFT训练代码实现及PyCharm运行界面，包含噪声注入逻辑和训练日志](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0016_00-11-03.jpg)

*图注：结合 Completions Only 与 NEFTune 的完整 PyTorch 训练脚本。*

## 工程实践：使用 TRL SFTTrainer 一站式微调 [11:37 - 13:22]

理解上述底层原理后，实际工程开发无需手写 `loss_mask` 与噪声注入循环。Hugging Face 的 `trl` 库已将 **Chat Template 自动应用**、**Completions Only** 与 **NEFTune** 全部集成到 `SFTTrainer` 中，且能直接搭配 `accelerate` 进行分布式训练。

使用 `SFTTrainer` 完成微调的标准流程如下：

1. **构造标准格式数据集**：将原始样本中的 `query` 和 `answer` 映射为 `SFTTrainer` 默认支持的 `{"prompt": ..., "completion": ...}` 字典格式并构建 `Dataset`。训练时 `SFTTrainer` 会自动读取 `tokenizer` 的 `chat_template` 对其格式化。
2. **4-bit 量化加载与 LoRA 配置**：使用 `BitsAndBytesConfig` 以 4-bit `nf4` 量化加载 `Meta-Llama-3.1-8B-Instruct`，并用 `LoraConfig` 与 `get_peft_model` 构建 LoRA 微调模型。
3. **配置 `SFTConfig` 开启 NEFTune**：在 `SFTConfig` 中直接传入 `neftune_noise_alpha=10` 以及训练批大小、最大序列长度和轮数等参数。
4. **配置 `DataCollatorForCompletionOnlyLM`**：传入标志回答起点的 `response_template`（即 `"<|start_header_id|>assistant<|end_header_id|>\n\n"`）与 `tokenizer`，由其自动构造 `loss_mask` 实现仅对回答部分计算损失。
5. **启动训练**：将模型、数据集、`SFTConfig` 与 `collator` 传入 `SFTTrainer` 并调用 `trainer.train()`（视频中 10 条数据训练 10 个 epoch，耗时 `24.5725` 秒，最终 `train_loss` 为 `1.2096`）。

```python
import json
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

items = []
with open("./data/sft_data.json", "r", encoding="utf8") as f:
    for line in f:
        item = json.loads(line)
        items.append({"prompt": item["query"], "completion": item["answer"]})
dataset = Dataset.from_list(items)

model_path = "./models/Meta-Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
tokenizer.padding_side = "right"
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
model = AutoModelForCausalLM.from_pretrained(
    model_path, quantization_config=bnb_config, torch_dtype=torch.float16
)
peft_config = LoraConfig(
    r=8,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "down_proj", "up_proj"
    ],
    task_type=TaskType.CAUSAL_LM,
    lora_alpha=16,
    lora_dropout=0.05
)
model = get_peft_model(model, peft_config)

sft_config = SFTConfig(
    output_dir="/tmp",
    neftune_noise_alpha=10,
    per_device_train_batch_size=1,
    max_seq_length=100,
    num_train_epochs=10,
    logging_steps=10,
    logging_strategy="steps"
)
response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=sft_config,
    data_collator=collator
)
trainer.train()
```

![PyCharm 中展示大模型 LoRA 微调代码及训练完成后的终端日志输出](/coursenotes/rethinkfun-llm-training/l02-sft-and-neftune/kf_0017_00-12-03.jpg)

*图注：使用 `trl` 库 `SFTTrainer`、`SFTConfig` 与 `DataCollatorForCompletionOnlyLM` 的工程化微调脚本及运行日志。*

## 要点回顾

- **SFT 的作用与本质**：SFT 位于预训练之后，沿用相同的网络结构与基本相同的交叉熵损失，通过对话训练数据教导模型将已有知识转化为按指令作答的能力。
- **Chat Template 一致性**：对话数据以 `role`/`content` 字典列表组织，微调与推理（`add_generation_prompt=True`）时需通过 `tokenizer.apply_chat_template` 保持与原厂 `tokenizer_config.json` 一致的特殊 Token 格式。
- **Completions Only（`loss_mask`）**：依据回答前导 Token 序列定位回答起点，将提示部分掩码置 `0`、回答部分置 `1`，配合 `logits[:, :-1, :]` 与 `input_ids[:, 1:]` 错位对齐，使模型专注学习如何生成高质量回答。
- **NEFTune 噪声增强**：对词嵌入矩阵注入范围 $\pm \alpha / \sqrt{L \cdot d}$ 的均匀噪声，经 $\sqrt{L \cdot d}$ 归一化保持不同长度序列在嵌入空间中的欧氏距离一致，等价于连续语义空间的数据增强，显著提升回答质量与泛化能力。
- **`SFTTrainer` 极简落地**：使用 `trl` 库的 `SFTTrainer`，只需准备 `prompt`/`completion` 格式数据，在 `SFTConfig` 中设置 `neftune_noise_alpha`，并配置 `DataCollatorForCompletionOnlyLM` 即可自动完成模板转换、掩码损失与噪声注入，同时支持 QLoRA 与 `accelerate` 分布式训练。

## 视频来源

https://www.bilibili.com/video/BV1gmWDeLEMZ
