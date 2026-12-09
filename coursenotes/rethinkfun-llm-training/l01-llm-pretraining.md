---
title: "第 1 讲 · 大模型预训练看这个视频就够了"
description: "RethinkFun 大模型训练系列 中文图文笔记"
---

# RethinkFun-大模型训练看这个就够了 L01：大模型预训练看这个视频就够了

> **RethinkFun 大模型训练系列 · L01** ｜ 15 分钟 ｜ [原视频](https://www.bilibili.com/video/BV1xhYtewEum)

## 核心结论

本节系统讲解了大语言模型预训练的核心原理与工程落地流程。预训练分为从零初始化训练和在开源模型基础上进行领域增量预训练两种模式，其核心训练目标均为基于前文预测下一个 token（Next Token Prediction），并通过输入与标签左移错位计算交叉熵损失（Cross-Entropy Loss）。在工程实践中，结合 4-bit 量化加载（`BitsAndBytesConfig`）与 LoRA（`peft`）可显著降低显存占用，使单机有限显卡也能跑通 8B 量级模型的预训练。同时，配合 `datasets` 语料拼接与等长切分（`group_texts`）、`Trainer` 与 `CustomArguments` 参数体系，以及 `accelerate` 单机多卡分布式启动，可以高效完成从数据处理到多卡并行训练的完整闭环。

## 预训练模式与极简训练闭环 [00:00 - 01:55]

大语言模型的预训练通常包含两种场景：

1. **从零开始预训练（From-Scratch）**：训练伊始模型的所有参数均为随机初始化，需要海量语料、大规模 GPU 集群与极长训练周期，才能训练出可用的通用基座模型。
2. **领域增量预训练（Continued Pretraining）**：在开源预训练大模型的基础上，针对金融、医疗等特定行业语料加强训练，以提升通用模型在垂直领域的知识覆盖与能力。这是实际业务中更常见的做法。

在 PyTorch 与 Hugging Face `transformers` 框架下，一个完整的预训练最小闭环只需要加载模型与分词器、将数据移入 GPU、构造与 `input_ids` 相同的 `labels`、执行前向传播获取自动计算的 `loss`，再完成反向传播与参数更新即可。

![PyCharm中Llama3模型微调的Python代码界面](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0001_00-00-00.jpg)

*图：PyCharm 中 `simple.py` 展示的大模型最小训练闭环代码（加载 `Meta-Llama-3.1-8B-Instruct`、前向求 `loss`、反向传播及保存模型）*

核心最小训练循环如下（以 `Meta-Llama-3.1-8B-Instruct` 为例）：

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/data04/llama3/Meta-Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    low_cpu_mem_usage=True,
)
model.to("cuda")
optimizer = torch.optim.AdamW(model.parameters())

text = "今天天气不错。"
inputs = tokenizer(text, return_tensors="pt")
inputs = {k: v.to("cuda") for k, v in inputs.items()}
# 设置 labels 与 input_ids 一致，前向传播时由模型内部自动计算 loss
inputs["labels"] = inputs["input_ids"].clone()

output = model(**inputs)
loss = output.loss
loss.backward()
optimizer.step()
optimizer.zero_grad()

model.save_pretrained("output_dir")
```

> [!NOTE]
> `tokenizer(text, return_tensors="pt")` 返回的字典包含 `input_ids` 与 `attention_mask` 等字段；当额外传入 `labels` 参数时，Hugging Face 的 `CausalLM` 模型会在 `forward` 阶段自动完成损失计算并返回 `output.loss`。

## 自回归语言模型内部 Loss 计算原理 [01:55 - 04:26]

在极简训练代码中，我们直接将 `labels` 设为与 `input_ids` 完全一致，无需手动编写损失函数。大模型内部计算 `loss` 的本质是**自回归式 Next Token Prediction（预测下一个 token）**——即对词表中的所有候选 token 做多分类。

以输入文本 `"今天天气不错。"` 切分为 4 个 token `[今天, 天气, 不错, 。]` 为例，模型在每个时间步的预测行为如下：

- **第 1 步**：输入 `[今天]`，模型输出整个词表上的概率分布（例如 `天气: 0.2`、`我: 0.03`、`的: 0.03`、`温度: 0.01`），训练目标是让真实下一个 token `天气` 的概率尽可能大。
- **第 2 步**：输入 `[今天, 天气]`，模型预测下一个 token 分布，期望 `不错` 的概率最高（如图中 `0.3`）。
- **第 3 步**：输入 `[今天, 天气, 不错]`，期望预测出句号 `。`。
- **第 4 步**：输入 `[今天, 天气, 不错, 。]`，模型虽仍会输出下一个 token 的概率分布（如 `而且: 0.32`、`所以: 0.23`），但由于输入序列本身已结束、没有对应的真实标签可供监督，因此在训练阶段**丢弃最后一个位置的输出，不参与 loss 计算**。

![LLM生成下一个token的概率分布表](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0003_00-02-29.jpg)

*图：输入第 1 个 token「今天」时，LLM 输出词表上的下一个 token 概率分布*

![LLM模型预测下一个token的示意图，展示不同候选词的概率分布](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0005_00-03-14.jpg)

*图：输入序列全部 4 个 token 后生成的下一个 token 概率分布（训练时该末尾预测会被丢弃）*

### 错位对齐（Shift）与交叉熵损失

为了实现“用前 $n-1$ 个 token（即下标 $< n$）去预测第 $n$ 个 token”，Llama 模型源码在计算损失前会对 `logits` 和 `labels` 进行错位对齐：

- `logits` 丢弃最后一个时间步（`logits[..., :-1, :]`）；
- `labels` 左移一位、丢弃第一个 token（`labels[..., 1:]`）。

对于长度为 $N$ 的输入序列 $x = (x_1, x_2, \dots, x_N)$，错位后的交叉熵损失可以表示为：

$$\mathcal{L} = -\frac{1}{N-1} \sum_{t=1}^{N-1} \log P(x_{t+1} \mid x_1, \dots, x_t)$$

随后将 `shift_logits` 展平为 `(-1, vocab_size)`、将 `shift_labels` 展平为一维向量并对齐设备（兼容模型并行），直接调用 PyTorch 的 `CrossEntropyLoss()` 完成分类损失计算。

![LLM训练中的Input/Label对齐示意图及交叉熵损失计算的PyTorch代码实现](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0006_00-03-36.jpg)

*图：Input 与 Label 的错位对齐关系（`今天 天气 不错` 分别对应预测 `天气 不错 。`）及 Hugging Face Llama 模型的交叉熵损失源码*

```python
# Shift so that tokens < n predict n
shift_logits = logits[..., :-1, :].contiguous()
shift_labels = labels[..., 1:].contiguous()
# Flatten the tokens
loss_fct = CrossEntropyLoss()
shift_logits = shift_logits.view(-1, self.config.vocab_size)
shift_labels = shift_labels.view(-1)
# Enable model parallelism
shift_labels = shift_labels.to(shift_logits.device)
loss = loss_fct(shift_logits, shift_labels)
```

## 模型初始化方式与显存优化（4-bit 量化 + LoRA） [04:26 - 05:29]

在构建待训练模型时，两种预训练路径对应不同的初始化代码：

1. **从零初始化模型**：通过 `LlamaConfig()` 创建默认配置，按需求修改 Decoder 层数（`num_hidden_layers`）、隐藏层维度（`hidden_size`）、前馈网络维度（`intermediate_size`）及键值注意力头数（`num_key_value_heads`）等结构参数，再用 `LlamaForCausalLM(config)` 随机初始化模型权重。
2. **加载开源模型并降低显存占用**：直接以全精度训练 8B 参数模型往往会触发显存不足（OOM）。视频中采用 **4-bit 量化加载（QLoRA 思路）+ LoRA 微调适配器** 来大幅压缩显存：
   - 使用 `BitsAndBytesConfig` 开启 4-bit NF4 量化与双重量化（`bnb_4bit_use_double_quant=True`），计算精度设为 `torch.bfloat16`；
   - 使用 `peft` 库的 `LoraConfig` 指定秩 `r`、目标线性层（`q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `down_proj`, `up_proj`）、任务类型 `TaskType.CAUSAL_LM`、`lora_alpha=16` 和 `lora_dropout=0.05`，通过 `get_peft_model` 封装得到可训练参数极少的 LoRA 模型。

![PyCharm中Llama3模型加载与4bit量化配置代码](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0007_00-04-59.jpg)

*图：`simple.py` 中的从零初始化配置（注释部分）与 4-bit 量化加载配置代码*

```python
# 1. 从零开始训练大模型（示例配置）
# config = LlamaConfig()
# config.num_hidden_layers = 12
# config.hidden_size = 1024
# config.intermediate_size = 4096
# config.num_key_value_heads = 8
# model = LlamaForCausalLM(config)

# 2. 加载预训练大模型（4-bit 量化 + LoRA）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    low_cpu_mem_usage=True,
    quantization_config=bnb_config,
)

peft_config = LoraConfig(
    r=8,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "down_proj", "up_proj",
    ],
    task_type=TaskType.CAUSAL_LM,
    lora_alpha=16,
    lora_dropout=0.05,
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
```

## 预训练语料格式、分词与样本拼接分组 [05:29 - 09:05]

### 语料边界标记（BOS 与 EOS）

完成原始语料收集与基础清洗后，需要在每条独立文本（例如单个 `.txt` 新闻稿）的首尾显式加入模型对应的特殊标记：

- **BOS（Begin of Sequence）**：序列起始符；
- **EOS（End of Sequence）**：序列结束符。

不同模型的特殊标记名称不同，需通过查看对应模型目录中的 tokenizer 配置文件确认。例如对于 Llama 3.1，每篇新闻文本开头添加 `<|begin_of_text|>`，结尾添加 `<|eot_id|>`，以便模型在长文本拼接训练时明确区分不同文档的语义边界。

![PyCharm中打开的481608.txt文本文件，内容为招商银行iPhone 4分期付款的CNET新闻报道](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0008_00-06-13.jpg)

*图：训练样本 `481658.txt` 示例，首尾分别标注了 Llama 3.1 的 `<|begin_of_text|>` 与 `<|eot_id|>` 特殊 token*

### 数据加载、多进程分词与等长切分（`group_texts`）

实际工程代码 `train.py` 使用 Hugging Face `datasets` 库完成流水线式数据处理：

1. **加载纯文本数据集**：通过 `load_dataset("text", data_dir=..., split="train")` 分别读取训练集和验证集目录下的所有 `.txt` 文件。
2. **主进程优先分词**：定义 `tokenization(example)`，并置于 `training_args.main_process_first` 上下文管理器中调用 `.map(...)` 进行多进程分词（`num_proc=training_args.num_proc`），移除原始 `text` 列。`main_process_first` 可确保在分布式多卡环境下仅由主进程执行一次数据处理并缓存，避免所有进程重复处理数据。
3. **拼接与等长切分（`group_texts`）**：
   - 将一个 batch 内的多条分词序列首尾相连拼接为一条长序列，计算总长度 `total_length`；
   - 按设定的最大序列长度 `max_seq_length` 向下取整切分（`total_length = (total_length // max_seq_length) * max_seq_length`），直接丢弃末尾不足一个窗口长度的余数部分；
   - 复制 `input_ids` 生成 `labels` 列，最后以 `batched=True` 调用 `.map(group_texts, ...)`。

例如，将 `BOS 今天 天气 不错 。 EOS`（6 个 token）与 `BOS 明天 我 要 去 桂林 旅游 。 EOS`（9 个 token）拼接成 15 个 token 的长序列；当 `max_seq_length = 4` 时，会依次切分为 3 组长度为 4 的训练样本（共 12 个 token），末尾多余的 3 个 token 被丢弃。

![两行中文句子的分词示意图，展示BOS/EOS标记和分词结果](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0009_00-08-13.jpg)

*图：两段中文文本在加入 `BOS` / `EOS` 后的分词示意图（长度分别为 6 和 9 个 token）*

![PyCharm中展示模型加载、LoRA配置及数据集加载的Python代码](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0010_00-09-27.jpg)

*图：`train.py` 中的模型/LoRA 配置、数据集加载、`main_process_first` 分词及 `group_texts` 分块逻辑*

核心数据处理代码（`train.py`）如下：

```python
train_dataset = load_dataset("text", data_dir="./train_data", split="train")
eval_dataset = load_dataset("text", data_dir="./eval_data", split="train")

def tokenization(example):
    return tokenizer(example["text"])

with training_args.main_process_first(desc="dataset map tokenization"):
    train_dataset = train_dataset.map(
        tokenization, remove_columns=["text"], num_proc=training_args.num_proc
    )
    eval_dataset = eval_dataset.map(
        tokenization, remove_columns=["text"], num_proc=training_args.num_proc
    )

def group_texts(examples):
    concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    total_length = (
        total_length // training_args.max_seq_length
    ) * training_args.max_seq_length
    result = {
        k: [
            t[i : i + training_args.max_seq_length]
            for i in range(0, total_length, training_args.max_seq_length)
        ]
        for k, t in concatenated_examples.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result

with training_args.main_process_first(desc="dataset map tokenization"):
    train_dataset = train_dataset.map(
        group_texts, num_proc=training_args.num_proc, batched=True
    )
    eval_dataset = eval_dataset.map(
        group_texts, num_proc=training_args.num_proc, batched=True
    )
```

## 基于 Trainer 与 CustomArguments 的工程化配置 [09:05 - 13:11]

### `Trainer` 的核心优势

使用 Hugging Face `Trainer` 类替代手写 PyTorch 训练循环具有三点核心优势：
- 只需要准备好 `model`、数据集和训练参数即可启动训练与验证；
- 通过参数开关即可启用 batch size、epoch、日志记录，以及混合精度（`bf16`/`fp16`）、梯度检查点（`gradient_checkpointing`）、梯度累积（`gradient_accumulation_steps`）等显存与加速特性；
- 原生兼容 Hugging Face `Accelerate`，可直接无缝衔接 DDP 或 DeepSpeed 等分布式训练框架。

### 自定义 `CustomArguments` 与命令行解析

在 `train.py` 中，使用 `@dataclass` 定义继承自 `transformers.TrainingArguments` 的 `CustomArguments` 类：
- **自定义业务参数**：如 `lora_r`（默认 `8`）、`num_proc`（数据处理进程数，默认 `1`）、`max_seq_length`（最大序列长度，默认 `32`）；
- **内置超参数覆盖**：覆盖 `TrainingArguments` 原生支持的字段并设置默认值（例如 `eval_strategy`、`eval_steps`、`optim`、`num_train_epochs`、`per_device_train_batch_size`、`learning_rate`、`warmup_steps`、`lr_scheduler_type`、`gradient_checkpointing`、`bf16`、`gradient_accumulation_steps`、`logging_steps`、`save_strategy`、`save_steps`、`save_total_limit` 等）。**内置参数的变量名必须与 `TrainingArguments` 源码定义保持完全一致**，否则 `Trainer` 无法识别并生效。

![PyCharm中展示TrainingArguments类的参数定义和文档说明代码](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0011_00-11-12.jpg)

*图：Hugging Face `transformers` 库中 `TrainingArguments` 类的源码定义与参数文档参考*

![PyCharm中展示自定义训练参数和BitsAndBytesConfig量化配置的代码](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0012_00-11-42.jpg)

*图：`train.py` 中自定义 `CustomArguments` 字段默认值及 `HfArgumentParser` 命令行参数解析*

随后通过 `HfArgumentParser(CustomArguments)` 解析命令行传入的参数（未传参时回退到默认值），并将 `PartialState().process_index` 传入 `device_map` 以便每个分布式进程把模型加载到对应 GPU，同时把 `training_args.lora_r` 注入 `LoraConfig`：

![PyCharm中展示模型加载、量化配置及LoRA参数设置的Python代码](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0013_00-12-26.jpg)

*图：`train.py` 中结合 `PartialState().process_index` 分配设备并从 `training_args` 读取 `lora_r` 构建 LoRA 模型*

最终构造 `Trainer` 并完成训练与保存：

```python
parser = transformers.HfArgumentParser(CustomArguments)
training_args, = parser.parse_args_into_dataclasses()

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    low_cpu_mem_usage=True,
    quantization_config=bnb_config,
    device_map={"": PartialState().process_index},
)
peft_config = LoraConfig(
    r=training_args.lora_r,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "down_proj", "up_proj",
    ],
    task_type=TaskType.CAUSAL_LM,
    lora_alpha=16,
    lora_dropout=0.05,
)
model = get_peft_model(model, peft_config)

if __name__ == "__main__":
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    trainer.train()
    trainer.save_model("/data04/xuepeng/test_train")
```

## 使用 Accelerate 启动单机多卡分布式训练 [13:11 - 14:55]

在启动分布式训练前，先通过 `nvidia-smi` 检查服务器 GPU 资源占用情况。视频演示服务器配有 4 张 NVIDIA A800 80GB 显卡，其中 0 号与 3 号卡正在运行其他任务，1 号与 2 号卡处于空闲状态。

![FinalShell终端界面显示nvidia-smi结果，列出4张NVIDIA A800 80GB显卡状态](/coursenotes/rethinkfun-llm-training/l01-llm-pretraining/kf_0014_00-13-11.jpg)

*图：终端执行 `nvidia-smi` 查看 4 张 NVIDIA A800 80GB 显卡显存占用状态（1 号与 2 号卡空闲）*

### 交互式配置与启动命令

1. **生成分布式配置**：在终端执行 `accelerate config`，根据交互提问选择：
   - 运行环境：`This machine`
   - 机器类型：`multi-GPU`（单机多卡），机器数：`1`
   - 分布式检查 / `torch dynamo` / `DeepSpeed` / `FSDP` / `Megatron-LM`：均选 `NO`
   - 参与训练的 GPU 数量：`2`
   - 指定 GPU ID：`1,2`
   - NUMA 效率：`NO`
   - 混合精度训练：`fp16`（配置最终保存至 `default_config.yaml`）
2. **启动并行训练**：运行 `accelerate launch` 并传入脚本路径与自定义的命令行参数：

```bash
accelerate config
accelerate launch train.py --output_dir /data04/xuepeng --lora_r 16
```

启动后，两个进程各自在指定的 1 号和 2 号 A800 显卡上加载模型并注入 LoRA（日志显示可训练参数为 `41,943,040`，占总参数 `8,072,204,288` 的约 `0.5196%`），随后完成数据集映射并在双卡上进入并行训练迭代，持续打印 `loss`、`grad_norm`、`learning_rate` 与 `epoch` 等训练状态。

## 要点回顾

- **两种预训练路径**：从零预训练需随机初始化并消耗巨量算力语料；工程中更常用开源基座（如 Llama 3.1）+ 行业语料做领域增量预训练。
- **Loss 本质与错位对齐**：Next Token Prediction 本质是词表维度的多分类；模型内部通过丢弃最后一个 `logits` 并将 `labels` 左移一位（`logits[..., :-1, :]` 对齐 `labels[..., 1:]`）来计算 `CrossEntropyLoss`。
- **低显存训练组合**：利用 `BitsAndBytesConfig` 进行 4-bit（NF4 + 双重量化）加载，再配合 `LoraConfig`（`get_peft_model`），可将 8B 模型的可训练参数量压至约 `0.52%`。
- **数据格式与拼接分组**：文本需在首尾加上模型专用的 `BOS` / `EOS`（Llama 3.1 为 `<|begin_of_text|>` 和 `<|eot_id|>`）；使用 `main_process_first` 在主进程完成分词与 `group_texts` 等长拼接切分（丢弃末尾不足 `max_seq_length` 的余数）。
- **工程化与多卡启动**：通过继承 `TrainingArguments` 的 `CustomArguments` + `HfArgumentParser` 管理内置与自定义超参，用 `Trainer` 驱动训练，并用 `accelerate config` 与 `accelerate launch` 指定空闲 GPU 开展单机多卡并行训练。

## 视频来源

https://www.bilibili.com/video/BV1xhYtewEum
