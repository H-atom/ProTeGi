# ProTeGi 框架执行流程详细说明

## 一、整体架构

框架采用 **Beam Search + 文本梯度优化** 的策略，通过多轮迭代逐步优化提示词。

## 二、完整执行流程

### 阶段 0: 初始化

1. **加载初始提示词**
   - 从 `--prompts` 参数指定的文件读取初始提示词
   - 初始提示词数量：通常为 1 个（从文件读取）

2. **准备数据集**
   - 训练集：`train_exs` - 用于生成错误信号和评估
   - 测试集：`test_exs` - 用于最终性能评估（计算 metrics）

### 阶段 1: Round 0（初始评估）

**输入：** 初始提示词（1 个）

**执行步骤：**

1. **评分候选** (`score_candidates`)
   - 使用评估器（如 UCB）在训练数据上评估
   - 返回估计分数（scores）

2. **选择候选**
   - 按 scores 降序排序
   - 选择 top `beam_size` 个（默认 4 个）
   - **输出：** `beam_size` 个候选提示词

3. **计算真实 metrics**
   - 在测试集上评估每个候选（`n_test_exs` 个样本，默认 400）
   - 计算 F1 分数作为真实性能指标

**Round 0 结果：**
- 候选数量：`beam_size` 个（默认 4 个）
- 这些候选进入下一轮

---

### 阶段 2: Round 1 到 Round N（优化迭代）

对于每个 Round (r > 0)：

#### 步骤 1: 扩展候选 (`expand_candidates`)

**输入：** 上一轮选出的 `beam_size` 个提示词

**对每个提示词执行以下操作：**

##### 1.1 采样 minibatch（用于生成错误信号）

```python
minibatch = random.sample(train_exs, k=minibatch_size)  # 默认 64 个样本
```

**重要：** 
- **每个提示词使用不同的随机采样 minibatch**
- 每次调用 `expand_candidates` 都会重新采样
- 这意味着**不同提示词使用的数据集不同**

##### 1.2 评估提示词在 minibatch 上的表现

```python
_, texts, labels, preds = task.evaluate(gpt4, prompt, minibatch)
```

- 在 minibatch 上运行提示词
- 得到预测结果 `preds` 和真实标签 `labels`
- 识别错误样本（`labels != preds`）

##### 1.3 生成梯度反馈（如果 `n_gradients > 0`）

对每个提示词，生成 `n_gradients` 个梯度（默认 4 个）：

```python
for _ in range(n_gradients):  # 默认 4 次
    # 从错误样本中采样 errors_per_gradient 个（默认 4 个）
    error_string = _sample_error_str(texts, labels, preds, n=errors_per_gradient)
    
    # 调用 LLM 生成梯度反馈（gradients_per_error 个，默认 1 个）
    gradients = _get_gradients(task_section, error_string, n=gradients_per_error)
```

**生成数量：**
- 每个梯度反馈：`gradients_per_error` 个反馈（默认 1 个）
- 总梯度反馈数：`n_gradients * gradients_per_error` = 4 × 1 = 4 个

##### 1.4 应用梯度生成新提示词

对每个梯度反馈：

```python
for feedback, error_string in gradients:
    # 调用 LLM 生成 steps_per_gradient 个新提示词（默认 1 个）
    new_prompts = apply_gradient(task_section, error_string, feedback, steps_per_gradient)
```

**生成数量：**
- 每个梯度反馈：`steps_per_gradient` 个新提示词（默认 1 个）
- 总新提示词数：`n_gradients * gradients_per_error * steps_per_gradient` = 4 × 1 × 1 = 4 个

##### 1.5 生成同义词变体（如果 `mc_samples_per_step > 0`）

```python
for sect in new_task_sections + [task_section]:
    # 为每个 section 生成 mc_samples_per_step 个同义词（默认 2 个）
    mc_sects = generate_synonyms(sect, n=mc_samples_per_step)
```

**生成数量：**
- 输入 sections：`new_task_sections`（4 个）+ `task_section`（1 个）= 5 个
- 每个 section：`mc_samples_per_step` 个同义词（默认 2 个）
- 总同义词数：5 × 2 = 10 个

##### 1.6 合并和去重

```python
new_sections = new_task_sections + mc_sampled_task_sections  # 4 + 10 = 14 个
new_sections = list(set(new_sections))  # 去重
tmp_new_prompts = [prompt.replace(task_section, tmp) for tmp in new_sections]
```

**生成数量（单个提示词）：**
- 梯度生成：4 个新 section
- 同义词生成：10 个新 section
- 去重后：最多 14 个新 section
- 新提示词数：最多 14 个

##### 1.7 过滤（如果超过 `max_expansion_factor`）

如果新提示词数量 > `max_expansion_factor`（默认 8）：

- **如果 `reject_on_errors=True`：**
  - 使用错误样本评估所有新提示词
  - 选择得分最高的 `max_expansion_factor` 个

- **否则：**
  - 随机采样 `max_expansion_factor` 个

**最终数量（单个提示词）：**
- 最多 `max_expansion_factor` 个新提示词（默认 8 个）

##### 1.8 汇总所有提示词

```python
new_prompts += tmp_new_prompts  # 每个原始提示词生成的新提示词
new_prompts += prompts  # 添加原始提示词
new_prompts = list(set(new_prompts))  # 去重
```

**Round r 扩展后的总候选数：**
- 假设 `beam_size = 4`，每个生成 8 个新提示词
- 新提示词：4 × 8 = 32 个
- 加上原始 4 个
- 去重后：最多 36 个候选提示词

---

#### 步骤 2: 评分候选 (`score_candidates`)

**输入：** 扩展后的所有候选提示词（例如 36 个）

**使用评估器评分：**

##### 2.1 UCB 评估器（默认）

```python
evaluator_fn(
    prompts,           # 所有候选提示词（例如 36 个）
    train_exs,         # 训练数据集
    task, gpt4,
    scorer=self.scorer,
    rounds=eval_rounds,                    # 默认 8 轮
    num_prompts_per_round=eval_prompts_per_round,  # 默认 8 个/轮
    samples_per_eval=samples_per_eval      # 默认 32 个样本/评估
)
```

**UCB 评估流程：**

1. **初始化 UCB Bandit**
   - 为每个提示词维护分数和访问次数

2. **多轮评估**（`eval_rounds` 轮，默认 8 轮）
   - 每轮选择 `eval_prompts_per_round` 个提示词（默认 8 个）
   - 每轮采样 `samples_per_eval` 个训练样本（默认 32 个）
   - 评估选中的提示词，更新 UCB 分数

3. **返回最终分数**
   - 返回所有提示词的 UCB 分数列表

**评估预算：**
- 总评估次数：`eval_rounds × eval_prompts_per_round × samples_per_eval`
- 默认：8 × 8 × 32 = 2048 次 API 调用

##### 2.2 BruteForce 评估器

```python
sample_size = min(len(exs), int(eval_budget / len(prompts)))
eval_exs = random.sample(exs, sample_size)
scores = scorer(predictor, prompts, eval_exs)
```

- 为每个提示词分配相同的评估预算
- 在所有提示词上使用相同的采样数据集

---

#### 步骤 3: 选择候选

```python
[scores, candidates] = list(zip(*sorted(list(zip(scores, candidates)), reverse=True)))
candidates = candidates[:beam_size]  # 选择 top beam_size 个
```

**选择逻辑：**
- 按估计分数（scores）降序排序
- 选择前 `beam_size` 个（默认 4 个）
- 这些提示词进入下一轮

---

#### 步骤 4: 计算真实 metrics

```python
for candidate, score in zip(candidates, scores):
    f1, texts, labels, preds = task.evaluate(gpt4, candidate, test_exs, n=n_test_exs)
    metrics.append(f1)
```

- 在测试集上评估每个选中的候选
- 使用 `n_test_exs` 个测试样本（默认 400 个）
- 计算 F1 分数作为真实性能指标

---

## 三、关键参数说明

### 3.1 提示词数量控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `beam_size` | 4 | 每轮保留的提示词数量 |
| `minibatch_size` | 64 | 用于生成错误信号的训练样本数 |
| `n_gradients` | 4 | 每个提示词生成的梯度数量 |
| `errors_per_gradient` | 4 | 每个梯度使用的错误样本数 |
| `gradients_per_error` | 1 | 每个错误样本生成的梯度反馈数 |
| `steps_per_gradient` | 1 | 每个梯度反馈生成的新提示词数 |
| `mc_samples_per_step` | 2 | 每个 section 的同义词数量 |
| `max_expansion_factor` | 8 | 单个提示词最多生成的新提示词数 |

### 3.2 评估参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `eval_rounds` | 8 | UCB 评估轮数 |
| `eval_prompts_per_round` | 8 | 每轮评估的提示词数 |
| `samples_per_eval` | 32 | 每次评估使用的样本数 |
| `eval_budget` | 2048 | 总评估预算（自动计算） |
| `n_test_exs` | 400 | 测试集评估样本数 |

---

## 四、数量计算示例

假设使用默认参数：

### Round 0
- **输入：** 1 个初始提示词
- **输出：** 1 个候选（因为没有扩展）

### Round 1

**扩展阶段：**
- 输入：1 个提示词
- 对每个提示词：
  - 梯度生成：4 个新 section
  - 同义词生成：(4 + 1) × 2 = 10 个新 section
  - 去重后：最多 14 个新 section
  - 过滤后：最多 8 个新提示词
- 加上原始 1 个
- **扩展后总数：** 最多 9 个候选

**评分阶段：**
- 输入：9 个候选
- UCB 评估：8 轮 × 8 个/轮 × 32 样本 = 2048 次评估

**选择阶段：**
- 选择 top 4 个进入下一轮

### Round 2

**扩展阶段：**
- 输入：4 个提示词
- 对每个提示词生成最多 8 个新提示词
- **扩展后总数：** 4 × 8 + 4 = 36 个候选（去重后可能更少）

**后续流程同 Round 1**

---

## 五、数据集使用情况

### 5.1 生成错误信号时使用的数据集

**关键发现：**

在 `expand_candidates` 函数中：

```python
def expand_candidates(self, prompts, task, gpt4, train_exs):
    minibatch = random.sample(train_exs, k=self.opt['minibatch_size'])
    
    for prompt in prompts:
        # 对每个 prompt 使用相同的 minibatch
        _, texts, labels, preds = task.evaluate(gpt4, prompt, minibatch)
```

**答案：**
- **同一轮次中，所有提示词使用相同的 minibatch**
- **不同轮次之间，minibatch 会重新采样（不同）**
- minibatch 大小：`minibatch_size`（默认 64 个样本）

### 5.2 评估时使用的数据集

**评分阶段（`score_candidates`）：**
- 使用 `train_exs`（完整训练集）
- UCB 评估器：每轮随机采样 `samples_per_eval` 个样本
- 不同轮次的采样不同

**Metrics 计算阶段：**
- 使用 `test_exs`（完整测试集）
- 固定使用 `n_test_exs` 个样本（默认 400 个）

---

## 六、完整流程图

```
初始化
  ↓
Round 0: 评估初始提示词
  ├─ 评分（在训练集上）
  ├─ 选择 top beam_size 个
  └─ 计算 metrics（在测试集上）
  ↓
Round 1:
  ├─ 扩展候选
  │   ├─ 对每个提示词：
  │   │   ├─ 采样 minibatch（64 个样本）
  │   │   ├─ 评估并识别错误
  │   │   ├─ 生成梯度反馈（4 个）
  │   │   ├─ 应用梯度生成新提示词（4 个）
  │   │   ├─ 生成同义词变体（10 个）
  │   │   └─ 过滤到最多 8 个
  │   └─ 合并所有新提示词
  ├─ 评分候选（UCB，在训练集上）
  ├─ 选择 top beam_size 个
  └─ 计算 metrics（在测试集上）
  ↓
Round 2-N: 重复 Round 1 的流程
  ↓
结束：输出最终优化后的提示词
```

---

## 七、关键要点总结

1. **每轮输入数量：** `beam_size` 个提示词（默认 4 个）

2. **每轮扩展后数量：** 
   - 理论最大：`beam_size × max_expansion_factor + beam_size`
   - 实际：去重后可能更少

3. **每轮进入下一轮的数量：** `beam_size` 个（默认 4 个）

4. **错误信号数据集：**
   - **同一轮次内：所有提示词使用相同的 minibatch**
   - **不同轮次间：minibatch 会重新采样（不同）**

5. **评估数据集：**
   - 评分：使用训练集（随机采样）
   - Metrics：使用测试集（固定样本数）

