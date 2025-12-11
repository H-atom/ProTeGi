# ProTeGi: Prompt Optimization with Textual Gradients

ProTeGi 是一个基于文本梯度和 Beam Search 的提示词自动优化框架，通过多轮迭代逐步优化提示词性能。该框架支持多种评估策略，适用于二分类任务。

**论文**: [Automatic Prompt Optimization with "Gradient Descent" and Beam Search](https://arxiv.org/abs/2305.03495) (EMNLP 2023)

## 目录

- [主要功能](#主要功能)
- [安装](#安装)
- [快速开始](#快速开始)
- [使用方法](#使用方法)
- [参数说明](#参数说明)
- [输出文件](#输出文件)
- [核心特性](#核心特性)
- [工作流程](#工作流程)
- [示例](#示例)

## 主要功能

- **文本梯度优化**: 基于错误样本自动生成梯度反馈，指导提示词改进
- **Beam Search**: 每轮保留最优的多个候选提示词，平衡探索与利用
- **多种评估策略**: 支持 UCB、Successive Rejects、Successive Halving、Brute Force 等评估器
- **UCB 跟踪机制**: 跟踪每个 prompt 的 UCB 得分和存活轮数，对原始 prompt 使用特殊得分公式
- **同义词生成**: 通过同义词变体增加提示词多样性
- **可视化分析**: 自动生成性能曲线图，包括最大值、最小值、平均值和丢失 prompt 统计
- **详细记录**: 记录每轮选择的 prompt、梯度信息、是否同义词变体等元数据

## 安装

### 依赖要求

```bash
pip install -r requirements.txt
```

主要依赖：
- `python-liquid>=2.1.0` - 模板引擎
- `tqdm` - 进度条
- `numpy` - 数值计算
- `pandas` - 数据处理
- `scikit-learn` - 机器学习指标
- `datasets` - 数据集加载
- `matplotlib>=3.5.0` - 可视化
- `openpyxl>=3.0.0` - Excel 文件支持

### 数据集准备

对于 Ethos 数据集，可以使用提供的下载脚本：

```bash
cd data/ethos
python download_ethos.py
```

这将下载数据集并保存为 JSONL 格式，按 3:1 比例划分为 `train.jsonl` 和 `test.jsonl`。

## 快速开始

### 基本使用

```bash
python main.py \
    --task ethos \
    --prompts prompts/ethos.md \
    --data_dir data/ethos \
    --out expt7_datasets/treatment.ucb.ethos.out \
    --evaluator ucb \
    --rounds 50
```

### 查看所有参数

```bash
python main.py --help
```

## 使用方法

### 基本命令格式

```bash
python main.py \
    --task <任务名称> \
    --prompts <提示词文件路径> \
    --data_dir <数据目录> \
    --out <输出文件路径> \
    [其他参数...]
```

### 支持的任务

- `ethos`: 仇恨言论检测
- `liar`: 虚假陈述检测
- `jailbreak`: Jailbreak 检测
- `ar_sarcasm`: 阿拉伯语讽刺检测

### 提示词文件格式

提示词文件使用 Markdown 格式，支持 Liquid 模板语法：

```markdown
# Task
任务描述

# Output format
输出格式说明

# Prediction
Text: {{ text }}
Label:
```

## 参数说明

### 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--task` | `ethos` | 任务名称 |
| `--data_dir` | `data/ethos` | 数据目录路径 |
| `--prompts` | `prompts/ethos.md` | 初始提示词文件路径 |
| `--out` | `test_out.txt` | 输出文件路径 |
| `--rounds` | `6` | 优化轮数 |
| `--beam_size` | `4` | 每轮保留的候选提示词数量 |

### 优化参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--n_gradients` | `4` | 每个 prompt 生成的梯度数量 |
| `--errors_per_gradient` | `4` | 每个梯度使用的错误样本数 |
| `--gradients_per_error` | `1` | 每个错误样本生成的梯度反馈数 |
| `--steps_per_gradient` | `1` | 每个梯度反馈生成的新 prompt 数 |
| `--mc_samples_per_step` | `2` | 每个 section 生成的同义词数量 |
| `--max_expansion_factor` | `8` | 单个 prompt 最多生成的新 prompt 数 |
| `--minibatch_size` | `64` | 用于生成错误信号的训练样本数 |
| `--reject_on_errors` | `False` | 是否基于错误样本过滤候选 |

### 评估参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--evaluator` | `bf` | 评估器类型：`ucb`, `ucb-e`, `sr`, `s-sr`, `sh`, `bf` |
| `--scorer` | `01` | 评分器类型：`01` (0/1准确率), `ll` (对数似然) |
| `--eval_rounds` | `8` | 评估轮数（UCB等） |
| `--eval_prompts_per_round` | `8` | 每轮评估的 prompt 数量 |
| `--samples_per_eval` | `32` | 每次评估使用的样本数 |
| `--c` | `1.0` | UCB 探索参数（越大越探索） |

### 测试参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--n_test_exs` | `400` | 测试集评估使用的样本数 |
| `--test_num_metric` | `3` | 每个 prompt 在测试集上测试的次数（取平均值） |

### 其他参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max_threads` | `64` | 最大线程数 |
| `--temperature` | `0.0` | LLM 生成温度 |
| `--engine` | `chatgpt` | 使用的 LLM 引擎 |

## 输出文件

程序会在输出目录下自动创建 `result{N}` 文件夹（N 为递增数字），包含以下文件：

### 1. 输出日志文件 (`*.out`)

包含每轮的详细信息：
- 配置参数
- 每轮的候选 prompt 和得分
- 每轮的真实 metrics（F1 分数）
- 运行时间

### 2. Prompt 历史文件 (`*_prompt_history.xlsx`)

Excel 表格，包含以下列：
- `round`: 轮次
- `pick_prompt`: 选中的 prompt
- `ori_prompt`: 原始 prompt（用于生成梯度的 prompt）
- `gradient`: 梯度反馈（如果是通过梯度生成的）
- `is_mc`: 是否为同义词变体（是/否）
- `metric`: 测试集上的 F1 分数

### 3. 丢失 Prompt 信息 (`loss.xlsx`)

记录每轮丢失的原始 prompt 信息：
- `round`: 轮次
- `prompt`: 丢失的 prompt
- `score`: 该轮更新后的 UCB 得分
- `n`: 该轮更新后的存活轮数

### 4. 性能曲线图 (`*_metrics_plot_round{N}.png`)

包含 4 个子图：
1. **Maximum Metric per Round**: 每轮最大 metric
2. **Average Metric per Round (with Max and Min)**: 每轮平均 metric，同时显示最大值和最小值
3. **Count of Metrics Above/Below Average per Round**: 每轮超过/低于平均值的 prompt 数量
4. **Number of Lost Original Prompts per Round**: 每轮丢失的原始 prompt 数量

图表每 10 轮保存一次，最后一轮也会保存。

## 核心特性

### 1. UCB 跟踪机制

框架维护一个字典，跟踪每个 prompt 的：
- `score`: UCB 得分
- `n`: 存活轮数

**初始化规则**：
- Round 0: `score=0.0`, `n=0`
- 其他 round: `n=1`, `score=本轮UCB得分`

**特殊得分公式**：
对于原始 prompt（用于生成梯度的 prompt），在选择候选时使用特殊公式：
```
final_score = A + (a - A) / (n + 1)
```
其中：
- `A`: 字典中该 prompt 的 score
- `a`: 本轮 UCB 得分
- `n`: 字典中该 prompt 的 n 值

其他 prompt 直接使用 UCB 得分。

**更新规则**：
- 被选中的原始 prompt: `n += 1`, `score = 本轮UCB得分`
- 未选中的原始 prompt: 从字典中删除

### 2. 梯度生成流程

1. **采样错误样本**: 从 minibatch 中采样 `errors_per_gradient` 个错误样本
2. **生成梯度反馈**: 让 LLM 分析错误，生成 `gradients_per_error` 个梯度反馈
3. **应用梯度**: 根据梯度反馈生成 `steps_per_gradient` 个新 prompt
4. **生成同义词**: 对生成的 section 和原始 section 生成 `mc_samples_per_step` 个同义词变体

### 3. 同义词继承梯度

如果同义词是基于已应用梯度的 section 生成的，它会自动继承梯度信息，确保梯度信息不会丢失。

## 工作流程

### Round 0: 初始评估

1. 加载初始 prompt
2. 使用评估器在训练集上评分
3. 选择 top `beam_size` 个候选
4. 在测试集上计算真实 metrics

### Round 1-N: 优化迭代

对每个 round：

1. **扩展候选** (`expand_candidates`)
   - 对每个候选 prompt 生成梯度变体和同义词变体
   - 如果超过 `max_expansion_factor`，进行过滤

2. **评分候选** (`score_candidates`)
   - 使用评估器（如 UCB）在训练集上评估所有候选
   - 返回 UCB 得分

3. **计算最终得分**
   - 原始 prompt: 使用特殊公式 `A + (a - A) / (n + 1)`
   - 其他 prompt: 使用 UCB 得分

4. **选择候选**
   - 按最终得分排序
   - 选择 top `beam_size` 个

5. **更新跟踪字典**
   - 更新被选中 prompt 的 score 和 n
   - 删除未选中的原始 prompt

6. **计算真实 metrics**
   - 在测试集上评估每个选中的 prompt
   - 记录到 prompt_history

7. **生成可视化**
   - 更新性能曲线图
   - 每 10 轮保存一次

## 示例

### 示例 1: 使用 UCB 评估器优化 Ethos 任务

```bash
python main.py \
    --task ethos \
    --prompts prompts/ethos.md \
    --data_dir data/ethos \
    --out expt7_datasets/treatment.ucb.ethos.out \
    --evaluator ucb \
    --rounds 50 \
    --beam_size 4 \
    --reject_on_errors
```

### 示例 2: 使用 Successive Rejects 评估器

```bash
python main.py \
    --task liar \
    --prompts prompts/liar.md \
    --data_dir data/liar \
    --out expt7_datasets/treatment.sr.liar.out \
    --evaluator sr \
    --rounds 20 \
    --beam_size 8
```

### 示例 3: 自定义梯度生成参数

```bash
python main.py \
    --task ethos \
    --prompts prompts/ethos.md \
    --data_dir data/ethos \
    --out expt7_datasets/custom.ethos.out \
    --evaluator ucb \
    --rounds 30 \
    --n_gradients 8 \
    --errors_per_gradient 8 \
    --gradients_per_error 2 \
    --mc_samples_per_step 3 \
    --max_expansion_factor 16
```

## 注意事项

1. **数据集格式**: 确保数据集文件为 JSONL 格式，包含 `text` 和 `label` 字段
2. **提示词格式**: 提示词文件必须包含 `{{ text }}` 占位符
3. **API 配置**: 确保已正确配置 LLM API（如 ChatGPT API）
4. **内存使用**: 大量候选 prompt 可能占用较多内存，建议适当调整 `max_expansion_factor`
5. **运行时间**: 每轮优化需要多次 LLM 调用，运行时间取决于候选数量和评估预算

## 文件结构

```
ProTeGi/
├── main.py              # 主程序入口
├── optimizers.py        # 优化器实现（梯度生成、同义词生成）
├── evaluators.py        # 评估器实现（UCB、SR、SH、BF）
├── tasks.py             # 任务定义
├── predictors.py        # 预测器实现
├── scorers.py           # 评分器实现
├── utils.py             # 工具函数
├── prompts/             # 提示词模板
│   ├── ethos.md
│   ├── liar.md
│   └── ...
├── data/                # 数据目录
│   ├── ethos/
│   └── ...
└── requirements.txt     # 依赖列表
```

## 引用

如果使用本代码，请引用：

```bibtex
@article{protegi2023,
  title={Automatic Prompt Optimization with "Gradient Descent" and Beam Search},
  author={...},
  journal={EMNLP},
  year={2023}
}
```

## 许可证

[添加许可证信息]

## 联系方式

[添加联系方式]
