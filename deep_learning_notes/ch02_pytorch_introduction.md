# Chapter 2: PyTorch 入门 — 学习笔记

> 整理自 Datawhale [`deep-learning-notes` 中文版第二章](https://github.com/datawhalechina/deep-learning-notes/tree/main/zh/ch2-pytorch-introduction)，覆盖 2.1–2.8 全部小节的核心机制、API 对比、工程模板与高频易错点。

```mermaid
flowchart LR
    A["2.3 数据管道<br/>Dataset & DataLoader"] --> B["2.4 模型与状态<br/>nn.Module (Param / Buffer)"]
    B --> C["2.1 & 2.2 动态图与梯度模式<br/>Autograd / no_grad / inference_mode"]
    C --> D["2.5 优化器<br/>zero_grad → backward → step"]
    D --> E["2.6 标准训练循环<br/>Seed / Accelerator / TorchMetrics"]
    E --> F["2.7 Checkpoint 断点续训<br/>epoch + model + optimizer state"]
```

---

## 2.1 PyTorch 中的自动微分：从前向计算到反向传播

原文：[ch2.1-automatic-differentiation.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.1-automatic-differentiation.qmd)

### 动态计算图：前向顺手记账，反向按账回溯
PyTorch 不做全局符号公式展开，而是**在运行时动态生成计算图**：
- **触发追踪**：只要输入张量中任一变量声明了 `requires_grad=True`，其计算结果自动继承 `requires_grad=True`，并通过 `grad_fn`（如 `SinBackward0`、`DotBackward0`）记录生成算子及上游依赖（`grad_fn.next_functions`）。
- **叶子张量（Leaf Tensor）**：用户直接创建的张量（如模型权重或手动初始化的 `x`），其 `grad_fn` 为 `None`。反向传播终点通过 `AccumulateGrad` 节点将梯度写回叶子张量的 `.grad` 属性。
- **可求导 $\neq$ 已有梯度**：在显式调用 `backward()` 之前，叶子张量的 `.grad` 为 `None`（而非 `0`）。

### 非标量为什么不能直接 `backward()`？
- **标量输出** $z$ 默认以 $\frac{\partial z}{\partial z} = 1$ 作为起点反传，`z.backward()` 无歧义。
- **非标量输出** $Z$（向量/矩阵）若直接调用 `Z.backward()` 会抛出 `RuntimeError`，因为未指明对各输出分量如何加权。必须显式传入同形状的上游梯度：`Z.backward(gradient=torch.ones_like(Z))`（等价于 `Z.sum().backward()`）。这也是深度学习中损失函数通常规约为**标量**的原因。

### 高阶导数：`torch.autograd.grad` 与 `create_graph=True`
常规 `loss.backward()` 设计用于一阶参数更新（将梯度累加至 `.grad` 并默认销毁图）。求二阶/高阶导数（如 Hessian 或梯度惩罚正则项）时，需要让“求导过程本身”也建立计算图并返回梯度张量：

```python
x = torch.tensor(2.0, requires_grad=True)
z = (x * 4.0).sin()
(dzdx,) = torch.autograd.grad(z, x, create_graph=True)   # 保留求导计算图，dzdx 带 grad_fn
(d2zdx2,) = torch.autograd.grad(dzdx, x)                 # 对一阶导继续求二阶导
```

### VJP 与 JVP：自动微分算的不是完整 Jacobian
设映射 $f: \mathbb{R}^n \to \mathbb{R}^m$，完整雅可比矩阵 $J = \frac{\partial f}{\partial x} \in \mathbb{R}^{m \times n}$ 在高维下显式构造代价极高，自动微分实际计算的是矩阵-向量乘积：

| 模式 | 全称与数学形式 | 物理含义 | 适用维度特征与典型场景 |
| :--- | :--- | :--- | :--- |
| **反向模式（VJP）** | 向量-雅可比积 $v^\top J \in \mathbb{R}^n$ | 给定输出端上游梯度 $v$，一次反传求出对所有输入的梯度 | **输入维度 $n$ 大、输出维度 $m$ 小**（如神经网络标量 Loss 对海量参数求导，`AF.vjp`） |
| **正向模式（JVP）** | 雅可比-向量积 $J u \in \mathbb{R}^m$ | 输入沿方向 $u$ 微小扰动时，输出端随之产生的变化率 | **输入维度 $n$ 小、输出维度 $m$ 大**（如科学计算、微分方程敏感性分析，`AF.jvp`） |

> [!WARNING]
> **PyTorch 反向传播四大高频陷阱**
> 1. **重复 `backward()` 报错**：默认一次反传后即释放前向缓存的中间结果以省显存；确需在同一次前向图上多次反传，前几次须传 `retain_graph=True`。
> 2. **梯度默认累加（Accumulation）**：多次 `backward()` 会把新梯度**加到**已有 `.grad` 上，常规每步更新前必须先清空梯度。
> 3. **中间节点默认不存 `.grad`**：非叶子张量反传后梯度即释放，访问 `.grad` 返回 `None` 并触发 `UserWarning`；调试时需在前向后显式调用 `q.retain_grad()`。
> 4. **原地操作（In-place）破坏反传**：带下划线的方法（如 `relu_()`、`add_()`）直接改写底层内存，若覆盖了反传所需的中间激活或需要梯度的叶子张量，会直接引发 `RuntimeError`。

---

## 2.2 PyTorch 中的梯度模式：控制计算图的记录

原文：[ch2.2-autograd-contexts.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.2-autograd-contexts.qmd)

### 张量属性 vs 上下文开关
- **`requires_grad`（张量属性）**：决定张量是否有“资格”被 Autograd 追踪（`nn.Module` 的参数默认为 `True`，因此即便输入 `x` 未设 `requires_grad`，输出 `model(x)` 默认也会进入计算图）。
- **梯度上下文（代码块状态）**：决定当前代码段**是否记录计算图**。上下文以**栈结构**工作，支持多层嵌套（如外层 `torch.no_grad()` 内嵌套 `torch.enable_grad()`），退出 `with` 块后自动恢复上一层状态，且**不会修改已有张量自身的 `requires_grad` 属性**。
- **统一分支写法**：`with torch.set_grad_enabled(is_training):` 可用布尔变量把训练与验证合并到同一套前向代码中（`True` 等价 `enable_grad`，`False` 等价 `no_grad`）。

### 三种运行模式选型对比

| 模式 | 是否记录计算图 | 是否维护版本计数器 / 视图追踪 | 产出的张量能否事后 `requires_grad_()` 重新参导 | 典型适用场景 |
| :--- | :---: | :---: | :---: | :--- |
| **默认模式** | 是 | 是 | 可以 | 模型训练（需要调用 `backward()`） |
| **`torch.no_grad()`** | 否 | 是 | **可以**（仍是普通张量） | 常规验证/评估循环、特征提取、手动参数更新 |
| **`torch.inference_mode()`** | 否 | **否**（彻底剥离 Autograd 开销） | **不可以**（产出 Inference Tensor，强行开启会报错） | 纯推理部署、确定后续绝不参与反向传播的评估 |

---

## 2.3 PyTorch 中的数据加载：Dataset、DataLoader 与批处理

原文：[ch2.3-dataset-and-dataloader.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.3-dataset-and-dataloader.qmd)

### 数据管道的双层解耦
PyTorch 将数据供应拆分为两层：**`Dataset`（`index -> sample`，定义单个样本如何读取与预处理）** 与 **`DataLoader`（`samples -> mini-batch`，负责采样打乱、拼接 Batch、多进程预取与内存加速）**。

### Map-style `Dataset` 与 `IterableDataset` 对比

| 数据集类型 | 必须实现的接口 | 访问模式 | 打乱与多进程注意事项 | 典型场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`Dataset`**（Map-style） | `__len__()`、`__getitem__(idx)` | 按下标随机访问（内置 `TensorDataset`） | 原生支持 `DataLoader(..., shuffle=True)` | 图像分类、固定文本集、内存张量 |
| **`IterableDataset`** | `__iter__()` | 顺序流式迭代（未知总长或不可随机跳读） | 不可用 `shuffle=True`（需内部做 buffer shuffle）；**多 worker 时必须用 `get_worker_info()` 手动数据分片，否则各 worker 会读到重复数据** | 实时日志流、远程数据库流、超大文件顺序扫描、在线动态生成样本 |

### `DataLoader` 核心参数与工程调优
- **`collate_fn`（自定义打包规则）**：默认逻辑要求样本形状一致才能 `stack`。遇到 **NLP 变长序列 Padding**、目标检测每张图不同数量 Bounding Box 或多模态复杂字典时，需传入自定义 `collate_fn(batch: list) -> ...`。
- **`num_workers`（多进程并行加载）**：
  - `num_workers=0`：主进程串行“读一步、算一步”，最省内存、最易定位报错（**调试排错及 Jupyter Notebook 环境首选 `0`**）。
  - `num_workers > 0`：启动多个 CPU 子进程提前准备 Batch 放入队列，使 CPU 数据预处理与 GPU 计算重叠。但每个 worker 会复制一份 Dataset 对象增加内存开销；且跨平台机制不同——Linux 默认 `fork`（Python 3.14+ 为 `forkserver`），**Windows 采用 `spawn`**（重新启动解释器并导入脚本，要求对象可序列化，且训练入口必须包裹在 `if __name__ == '__main__':` 中，否则会递归创建进程崩溃）。
- **`persistent_workers=True`**：仅在 `num_workers > 0` 时有效。令 worker 进程在单个 epoch 结束后不销毁，跨 epoch 复用，显著降低多轮训练（尤其 Windows `spawn` 模式或重型初始化）的进程重启开销，但会常驻占用内存并保留 Dataset 内部状态。
- **`pin_memory=True`**：将 CPU 端 Batch 放入**锁页内存（Page-locked Memory，不被 OS 换页）**，配合 `X.to('cuda', non_blocking=True)` 加速并异步化 CUDA 训练中的 Host-to-Device 数据拷贝（纯 CPU 训练无需开启）。

---

## 2.4 PyTorch 中的 nn.Module：组织模型、参数与状态

原文：[ch2.4-nn-module.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.4-nn-module.qmd)

### `nn.Module` 的定位与 `nn.functional` 的关系
`nn.Module` 是组织**前向计算、可学习参数、非参数状态（Buffer）及嵌套子模块**的核心容器：
- **调用规范**：前向计算应调用 **`model(x)`** 而非 `model.forward(x)`，因为 `__call__` 除了执行 `forward()`，还负责调度前后置 Hooks 与内部检查。
- **`nn.Module` vs `nn.functional`（`F.*`）**：`nn.Module` 是**有状态的层/容器**（自动持有权重如 `nn.Linear`，或随训练/评估切换行为如 `nn.Dropout`）；`nn.functional` 是**无状态纯函数**（参数须由外部显式传入，如 `F.linear(x, weight, bias)`、`F.relu(x)`）。实际建模常混用：有参数或有模式状态用 `nn.Module`，无状态激活函数可直接用 `F.*`。

### 模型内部三种张量的身份对比

| 张量身份 | 定义方式 | 属于模型状态？ | 被优化器更新（进 `parameters()`）？ | 写入 `state_dict()`？ | 跟随 `model.to(device)` 迁移？ | 典型例子 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **普通 Tensor 属性** | `self.t = torch.randn(..., requires_grad=True)` | 否 | **否（极易踩坑！）** | 否 | 否 | 临时外部变量（错误的参数写法） |
| **`nn.Parameter`** | `self.w = nn.Parameter(...)` 或 `register_parameter` | 是 | **是** | 是 | 是 | 线性层 `weight`/`bias`、卷积核、Embedding |
| **Persistent Buffer** | `self.register_buffer('m', t, persistent=True)`（默认） | 是 | 否 | **是** | 是 | BatchNorm 的 `running_mean/var`、固定归一化均值方差 |
| **Non-persistent Buffer** | `self.register_buffer('mask', t, persistent=False)` | 是 | 否 | **否** | 是 | 可随时按规则重建的 `causal_mask` 缓存 |

### 子模块嵌套、结构遍历与 `state_dict`
- **子模块容器陷阱**：把子模块放进普通 Python `list` 或 `dict`（如 `self.layers = [nn.Linear(3, 3)]`）**不会被自动注册**，`model.parameters()` 找不到其中的参数，`.to(device)` 也不会迁移它们！必须使用 **`nn.ModuleList`**、**`nn.ModuleDict`** 或顺序执行容器 **`nn.Sequential`**。
- **遍历方法**：`children()` / `named_children()` 仅返回**直接子模块**；`modules()` / `named_modules()` **递归**返回模型自身（名字为空字符串 `''`）及所有层级的子模块。
- **`state_dict` 哲学**：**模型结构由 Python 代码定义，模型状态（所有 `Parameter` + `persistent=True` 的 `Buffer`）由 `state_dict()` 字典保存**。加载时须先实例化同结构模型再 `model.load_state_dict(torch.load('model.pt'))`，键名或形状不匹配时会报 `missing_keys` / `unexpected_keys`。
- **Lazy Module（延迟初始化）**：如 `nn.LazyLinear(out_features)`、`nn.LazyConv2d(out_channels, kernel_size)`，创建时参数为 `UninitializedParameter`，推迟到**第一次 `forward(x)`** 时根据输入自动推断 `in_features` / `in_channels`（省去手算 CNN 展平维度）。注意：首次前向传播前不可访问参数形状，保存 `state_dict` 前应先用真实或 dummy 输入跑一次前向传播。

> [!IMPORTANT]
> **必须彻底分清：`model.eval()` 与 `torch.no_grad()` 正交且互不替代！**
> - **`model.train()` / `model.eval()`**：递归切换模块的**前向计算行为**（如 `Dropout` 训练时随机丢弃、评估时恒等输出；`BatchNorm` 训练时用当前 Batch 统计量并更新滑动平均、评估时固定使用已保存的滑动统计量），**完全不会关闭 Autograd 计算图记录**。
> - **`torch.no_grad()` / `torch.inference_mode()`**：控制 Autograd **不记录计算图**以省显存提速，**完全不会改变 Dropout / BatchNorm 的训练态行为**。
> - 因此验证与推理阶段**必须同时写两者**：`model.eval()` 搭配 `with torch.no_grad():`（或 `torch.inference_mode()`）。

---

## 2.5 PyTorch 中的优化器：从手动更新到参数组与状态管理

原文：[ch2.5-optimizer.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.5-optimizer.qmd)

### 标准更新三步曲与梯度累积
1. **`optimizer.zero_grad(set_to_none=True)`**：清空旧梯度。默认 `set_to_none=True` 将 `.grad` 设为 `None`（比 `set_to_none=False` 填 `0` 张量更省内存且减少写零开销）。
2. **`loss.backward()`**：反向传播求梯度，累加写入各参数的 `.grad`。*(利用默认累加机制，连续 $K$ 个小 Batch 对 `loss / K` 调用 `backward()` 而不清零，最后统一 `step()` 一次，即可在显存受限时实现**梯度累积 Gradient Accumulation**。)*
3. **`optimizer.step()`**：根据 `.grad` 与优化器内部历史状态真正修改参数（默认在无梯度记录上下文中执行，即 `differentiable=False`；仅元学习等需对更新步骤本身继续求导的场景才设 `differentiable=True`）。

### 参数组（Parameter Groups）与差异化超参数
优化器可接收字典列表，为不同模块配置独立学习率或权重衰减（常见于预训练微调中“小学习率 Backbone + 大学习率 Head”，以及对 `bias` 和 Normalization 层关闭 `weight_decay`）：

```python
optimizer = optim.AdamW(
    [
        {'params': decay_params, 'weight_decay': 1e-2},
        {'params': no_decay_params, 'weight_decay': 0.0},  # bias 与 Norm 层通常不做权重衰减
    ],
    lr=1e-3,
)
```

### 优化器状态与三种底层执行方式
- **优化器也有状态**：`optimizer.state_dict()` 包含 `param_groups`（超参配置）和 `state`（每个参数的历史统计量，如 Momentum 的动量缓冲 $v_t = \mu v_{t-1} + g_t$，AdamW 的 `step`、一阶矩 `exp_avg`、二阶矩 `exp_avg_sq`；首次 `step()` 前 `state` 为空）。
- **三种执行实现（数学等价，效率不同）**：
  - `for-loop`：逐参数张量循环更新，最朴素、兼容性最好，但碎小 Kernel 多；
  - `foreach=True`：多张量打包批量更新，通常比 `for-loop` 更快，但需维护中间张量列表，峰值显存可能略高；
  - `fused=True`：将一步更新中的多个算子融合进极少 CUDA Kernel 执行，速度往往最快，但对硬件设备与数据类型支持要求更严。

---

## 2.6 PyTorch 中的训练循环：把数据、模型和优化器连接起来

原文：[ch2.6-training-loop.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.6-training-loop.qmd)

一套可复用的标准单机监督学习训练模板包含以下四个工程支柱：

1. **统一随机种子（尽量可复现）**：同步设置 `random.seed`、`np.random.seed`、`torch.manual_seed`，并按需配置 `torch.use_deterministic_algorithms` 与 `cudnn.deterministic/benchmark`。对 `random_split` 建议传入独立 `torch.Generator().manual_seed(42)`，避免数据集划分受前置随机调用次数影响。
2. **现代跨平台设备检测（PyTorch 2.6+）**：使用 `torch.accelerator.current_accelerator(check_available=True)` 统一识别 CUDA / MPS / XPU / MTIA（无加速器时回退 `cpu`）。牢记核心铁律：**模型在哪里，输入数据和 Metric 就必须在同一个 `device` 上**。
3. **有状态评估指标（`TorchMetrics`）**：跨 Batch 准确累积统计量（并支持分布式同步），遵循固定生命周期：`metric.reset()`（Epoch 开始清空）$\to$ `metric.update(logits, y)`（每步累积）$\to$ `metric.compute()`（Epoch 结束汇总）；训练与验证应分别实例化独立 Metric 对象。
4. **训练与验证核心循环模板**：

```python
def train_one_epoch(model, dataloader, loss_fn, optimizer, metric, device):
    model.train()
    metric.reset()
    total_loss = 0.0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = loss_fn(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        metric.update(logits.detach(), y)
    return total_loss / len(dataloader), metric.compute().item()
```

*(注：`total_loss / len(dataloader)` 按 Batch 等权平均，若末尾 Batch 样本数不足会有微小偏差；严格精确统计可按 `loss.item() * X.size(0)` 累加后除以总样本数，或设 `drop_last=True`。验证函数 `evaluate` 则改为 `model.eval()` + `with torch.inference_mode():`，去掉反传与更新三行。)*

---

## 2.7 PyTorch 中的 Checkpoint：中断训练后如何继续

原文：[ch2.7-checkpoint-resuming.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.7-checkpoint-resuming.qmd)

### 仅保存推理权重 vs 保存完整训练现场
- **仅用于推理或开启新微调任务**：保存 `model.state_dict()` 即可，推理不依赖优化器状态。
- **中断后接着原进度续训（Resume Training）**：**只加载模型权重是不够的！** 对于 Adam / AdamW / Momentum SGD，若丢掉优化器状态，历史一阶矩/二阶矩/动量全部归零，恢复后的优化轨迹将偏离原训练过程。最小断点续训 Checkpoint 应包含：

```python
# 1. 保存训练现场
checkpoint = {
    'epoch': epoch,
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'history': history,
}
torch.save(checkpoint, 'checkpoint.pt')

# 2. 崩溃后重建同结构实例并安全恢复
ckpt = torch.load('checkpoint.pt', map_location=device, weights_only=True)
model.load_state_dict(ckpt['model'])
optimizer.load_state_dict(ckpt['optimizer'])
start_epoch = ckpt['epoch'] + 1  # 从下一轮继续训练
```

### 加载时的两个关键安全与兼容参数
- **`map_location=device`**：自动将保存时的张量重映射到当前可用设备（例如在 GPU 机器保存、在无 GPU 的 CPU 机器恢复加载，避免设备不匹配报错）。
- **`weights_only=True`**：限制 `torch.load` 仅反序列化张量与基础 Python 数据结构，规避 `pickle` 反序列化任意对象的安全隐患（这也是推荐保存 `state_dict` 字典而非直接 `torch.save(model)` 整个类实例的重要原因）。
- **大型工程扩展项**：完整项目还常在 Checkpoint 中一并保存 LR Scheduler 状态、混合精度 `GradScaler` 状态、`global_step`、当前最优验证指标、实验超参配置、RNG 随机状态乃至 `StatefulDataLoader` 进度。

---

## 2.8 练习题核心考点回顾

原文：[ch2.8-exercises.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch2-pytorch-introduction/ch2.8-exercises.qmd)

本节 5 道练习题集中检验本章最易混淆的 5 个工程基本功：
1. **数据管道接口**：Map-style `Dataset` 必写 `__len__()` 与 `__getitem__()`；`DataLoader` 将多条样本组装为 `mini-batch`。
2. **评估双开关职责**：`model.eval()` 控制 Dropout / BatchNorm 等模块的评估态前向行为；`torch.no_grad()` 控制 Autograd 不记录计算图，验证时须配合使用。
3. **参数更新标准顺序**：`optimizer.zero_grad()` $\to$ `loss.backward()` $\to$ `optimizer.step()`。
4. **Adam 断点续训保存项**：必须同时保存 `model.state_dict()`、`optimizer.state_dict()` 与当前进度（如 `epoch`），以完整恢复一阶/二阶矩历史状态。
5. **`nn.Parameter` 自动注册机制**：在 `nn.Module.__init__` 中，`self.tensor = torch.randn(2, 2, requires_grad=True)` 只是普通张量属性，**不会**出现在 `model.named_parameters()` 中；只有包装为 `self.param = nn.Parameter(...)` 才会被自动注册并交由优化器更新（输出仅为 `['param']`）。

---

## 本章小结

1. **自动微分与梯度控制**：PyTorch 在前向传播时动态构建计算图，通过反向模式自动微分（VJP）将标量损失梯度写回叶子张量 `.grad`；利用 `no_grad()` 与 `inference_mode()` 可在验证与推理时按需剥离构图开销。
2. **数据供应管道**：`Dataset`（随机下标型）与 `IterableDataset`（顺序流式型）统一了样本读取；`DataLoader` 通过 `collate_fn`、`num_workers`、`persistent_workers` 和 `pin_memory` 解决异构样本打包与高吞吐 GPU 供数。
3. **模型容器体系**：`nn.Module` 统一管理可学习参数（`nn.Parameter`）、非学习状态（`Buffer`）及嵌套子模块（`ModuleList` / `ModuleDict` / `Sequential`），通过 `state_dict` 实现“代码定义结构、字典持久化状态”，通过 `train()` / `eval()` 切换模块前向行为。
4. **优化器与断点续训闭环**：`Optimizer` 不仅执行参数更新公式，还支持分组差异化超参数并维护动量/自适应矩状态；配合标准化训练循环模板与同时保存 `model + optimizer + epoch` 的 Checkpoint 机制，即构成了稳健、可复现、可恢复的 PyTorch 完整训练工程底座。
