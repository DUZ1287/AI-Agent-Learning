# 第四章：优化算法与学习率调度（Optimization Algorithms）详细学习笔记

> 来源：[Datawhale deep-learning-notes — Part 1：深度学习基础（Chapter 4）](https://datawhalechina.github.io/deep-learning-notes/zh/index-parts/part01.html)
> 覆盖小节：4.1 – 4.10（全章节）

---

## 本章全景导读

训练神经网络本质上是在求解优化问题 $\min_\theta L(\theta)$。自动微分给出了局部梯度 $\nabla_\theta L(\theta)$，而**优化器**决定“沿着什么方向、每个参数走多远”，**学习率调度器**决定“训练到当前阶段，全局学习率应该是多少”。

```mermaid
flowchart TD
    GD["4.1 梯度下降 / Mini-batch SGD"] -->|"痛点：方向抖动、狭长山谷震荡"| Mom["4.2 Momentum & Nesterov（方向惯性）"]
    GD -->|"痛点：所有参数共享同一学习率"| Ada["4.3 Adagrad（历史平方梯度累加）"]
    Ada -->|"痛点：历史记忆过长，有效 LR 趋近于 0"| RMS["4.4 RMSprop & Adadelta（EMA 滑动平均）"]
    Mom -->|"一阶矩 m_t：平滑方向"| Adam["4.5 Adam（一阶矩 + 二阶矩 + 偏差修正）"]
    RMS -->|"二阶矩 v_t：自适应步长"| Adam
    Adam -->|"痛点：L2 正则混入一/二阶矩被缩放"| AdamW["4.6 AdamW（解耦权重衰减）"]
    Mom -->|"痛点：仅逐元素缩放，忽视矩阵几何结构"| Muon["4.7 Muon（矩阵动量 + Newton-Schulz 正交化）"]
    AdamW --> Map["4.8 优化器选型地图 & 4.9 学习率调度器"]
    Muon --> Map
```

---

## 4.1 从梯度下降到 SGD

### 4.1.1 梯度下降与学习率直觉
梯度 $\nabla_\theta L(\theta_t)$ 指向损失**上升最快**的方向，因此沿着**负梯度方向**更新参数：
$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)
$$
- **学习率 $\eta$** 可理解为模型对当前梯度的信任程度：
  - $\eta$ 太小：步子过保守，收敛极慢；
  - $\eta$ 太大：步子跨过最低点，在损失曲面上剧烈震荡甚至发散。
- 即使学习率固定，实际更新步长也会随梯度大小自然变化（远离最优点梯度大、走得快；接近最优点梯度小、走得慢）。

### 4.1.2 Batch GD vs 单样本 SGD vs Mini-batch SGD

| 方式 | 每步使用数据 | 优点 | 缺点 |
| :--- | :--- | :--- | :--- |
| **Batch GD（批量梯度下降）** | 整个训练集（$N$ 条） | 梯度方向准确稳定、无采样噪声 | 大数据集每步计算成本极高、更新极慢 |
| **单样本 SGD** | 随机 1 条样本 | 单步极便宜；适度噪声有时有助跳出狭窄区域 | 方向极度杂乱，单步可能令整体损失上升，训练不稳定 |
| **Mini-batch SGD（现代默认）** | 随机一小批样本 $\mathcal{B}$ | 在计算效率与梯度估计质量之间取得最佳折中 | 仍存在噪声和超参数（batch size, lr）调节问题 |

- **为什么训练集必须 `shuffle=True`？** 若不打乱（例如前半全是猫、后半全是狗），每个 mini-batch 带有强烈类别偏差，梯度方向会剧烈摆动。打乱后每个 batch 才像全集的随机缩影。验证/测试集不更新参数，无需 `shuffle`。

### 4.1.3 SGD 中的 Weight Decay（权重衰减）与 L2 正则化
在损失函数中加入 L2 正则项以约束模型复杂度、提升泛化能力：
$$
L_{\text{reg}}(\theta) = L(\theta) + \frac{\lambda}{2}\|\theta\|_2^2
$$
求梯度得 $g_t + \lambda \theta_t$，代入 SGD：
$$
\theta_{t+1} = \theta_t - \eta(g_t + \lambda\theta_t) = (1 - \eta\lambda)\theta_t - \eta g_t
$$
- **重要结论**：在基础 SGD 中，**L2 正则化与 Weight Decay 完全等价**。每步除了沿负梯度更新外，参数本身按比例 $(1 - \eta\lambda)$ 向 0 收缩（参数越大衰减越多）。加入正则后，新最优点会落在原最优点与 0 之间。
- **实践注意**：通常不对 `bias` 和 Normalization（LayerNorm/BatchNorm）参数做 weight decay。

### 4.1.4 基础 SGD 的三大局限
1. Mini-batch 梯度带噪声，更新方向容易抖动；
2. 缺乏历史记忆，在狭长山谷中会沿着陡峭两侧来回震荡、沿平坦谷底前进极慢；
3. 所有参数共享同一个全局学习率 $\eta$，无法适应不同参数梯度尺度的差异。

---

## 4.2 Momentum 与 Nesterov Momentum

### 4.2.1 Momentum（动量法）
针对狭长山谷（如 $L(x, y) = 0.1(x-2)^2 + 2.0(y+1)^2$，$y$ 陡 $x$ 平）中 SGD 来回摆动的问题，Momentum 引入**速度/动量变量** $v_t$，让更新具有惯性（PyTorch 形式）：
$$
\begin{aligned}
v_t &= \beta v_{t-1} + g_t \quad (\text{常见 } \beta = 0.9) \\
\theta_{t+1} &= \theta_t - \eta v_t
\end{aligned}
$$
**指数加权展开与加速效应**：
$$
v_t = g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \beta^3 g_{t-3} + \cdots
$$
- **一致方向加速**：若连续多步梯度近似恒为 $g$，几何级数求和得 $v_t \approx \frac{1}{1-\beta} g$。当 $\beta=0.9$ 时加速因子高达 **10 倍**，因此启用 momentum 后通常需要把学习率调小一个数量级（如从 0.4 降到 0.04）。
- **震荡方向平滑**：正负交替的梯度在累计中相互抵消。
- **两种写法等价性**：教材中另一种写法 $v_t = \beta v_{t-1} + \eta g_t,\; \theta_{t+1} = \theta_t - v_t$ 在学习率恒定且 $v_0=0$ 时与 PyTorch 写法仅差常数缩放，完全等价。

> [!IMPORTANT]
> **优化器开始“有状态”**：普通 SGD 是无状态的，而 Momentum 维护了 `momentum_buffer`。因此保存训练断点（checkpoint）时**必须同时保存 `optimizer.state_dict()`**，否则恢复训练时动量丢失，轨迹会发生突变。

### 4.2.2 Nesterov Momentum（NAG）
- **痛点**：普通 Momentum 惯性过大时可能冲过最低点，等冲过头才感知坡度反转。
- **核心思想**：先沿着当前惯性方向“往前看一步”（lookahead），在前方位置 $\tilde{\theta}_t$ 估计梯度以提前修正方向。
- **理论显式写法**：
  $$
  \tilde{\theta}_t = \theta_t - \eta\beta v_{t-1}, \quad g_t = \nabla_\theta L(\tilde{\theta}_t), \quad v_t = \beta v_{t-1} + g_t, \quad \theta_{t+1} = \theta_t - \eta v_t
  $$
- **PyTorch 实际实现**：深度学习框架在调用 `optimizer.step()` 时 `p.grad` 已经在当前 $\theta_t$ 处算好了，不便再做一次 forward/backward，因此采用等价的修正方向写法：
  $$
  \begin{aligned}
  v_t &= \beta v_{t-1} + g_t \\
  \theta_{t+1} &= \theta_t - \eta(\beta v_t + g_t)
  \end{aligned}
  $$
  PyTorch 调用：`optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)`（要求 `momentum > 0` 且 `dampening = 0`）。

- **遗留问题**：Momentum 和 Nesterov 解决了方向问题，但**所有参数仍然共享同一个全局学习率**。

---

## 4.3 Adagrad：自适应学习率的起点

### 4.3.1 动机与核心公式
当不同参数的梯度尺度差异极大，或存在**稀疏特征**（如 NLP 中常见词 embedding 频繁更新、罕见词偶尔才获得非零梯度）时，全局学习率顾此失彼。

**Adagrad（Adaptive Gradient Algorithm）** 为每个参数维护历史梯度平方的累加和 $s_t$（逐元素平方）：
$$
\begin{aligned}
s_t &= s_{t-1} + g_t^2 = \sum_{i=1}^t g_i^2 \\
\theta_{t+1} &= \theta_t - \frac{\eta}{\sqrt{s_t} + \epsilon} g_t
\end{aligned}
$$
每个参数拥有独立的**有效学习率** $\eta_t = \frac{\eta}{\sqrt{s_t} + \epsilon}$。

### 4.3.2 特性、优势与缺陷
- **优势**：频繁收到大梯度的参数 $s_t$ 迅速增大、有效学习率变小（走得更谨慎）；罕见出现的稀疏参数 $s_t$ 很小，一旦出现仍保留较大的更新步长。
- **致命缺陷**：由于 $g_i^2 \ge 0$，$s_t$ **只增不减**（记忆无限长，永不遗忘早期大梯度），导致有效学习率 $\eta_t$ 单调递减，训练后期分母过大、参数几乎停止更新。

### 4.3.3 与 Momentum 的关系
- **Momentum** 解决的是**更新方向的平滑与加速**；
- **Adagrad** 解决的是**不同参数的步长缩放**。
两条路线相互正交，后续将在 Adam 中汇合。

---

## 4.4 RMSprop 与 Adadelta：修正学习率衰减

### 4.4.1 RMSprop：用指数滑动平均（EMA）替代全历史累加
为了让优化器“遗忘”太久以前的梯度、只估计**最近一段时间**的梯度尺度，RMSprop 将 $s_t$ 改为平方梯度的指数滑动平均：
$$
\begin{aligned}
v_t &= \rho v_{t-1} + (1 - \rho) g_t^2 \quad (\text{常见 } \rho = 0.9 \text{ 或 } 0.99) \\
\theta_{t+1} &= \theta_t - \frac{\eta}{\sqrt{v_t} + \epsilon} g_t
\end{aligned}
$$
展开式 $v_t = (1-\rho)g_t^2 + \rho(1-\rho)g_{t-1}^2 + \rho^2(1-\rho)g_{t-2}^2 + \cdots$ 显示旧梯度权重随时间指数衰减，非常适合神经网络非平稳的优化过程。

> **实现提醒**：`optimizer.zero_grad()` 清空的是当前 batch 的 `p.grad`，绝不能清空 RMSprop 跨 step 保留的内部状态 `v`。

### 4.4.2 Adadelta：引入历史更新量尺度，减少对 `lr` 的依赖
Adadelta 在 RMSprop 基础上，额外维护**历史参数更新量平方的 EMA** $E[\Delta\theta^2]_t$，用过去更新量的均方根（RMS）来校准当前步长：
$$
\begin{aligned}
E[g^2]_t &= \rho E[g^2]_{t-1} + (1 - \rho) g_t^2 \\
\Delta\theta_t &= -\frac{\sqrt{E[\Delta\theta^2]_{t-1} + \epsilon}}{\sqrt{E[g^2]_t + \epsilon}} g_t \\
E[\Delta\theta^2]_t &= \rho E[\Delta\theta^2]_{t-1} + (1 - \rho) (\Delta\theta_t)^2 \\
\theta_{t+1} &= \theta_t + \Delta\theta_t
\end{aligned}
$$
原始论文无需全局学习率，PyTorch 实现中保留 `lr=1.0` 作为额外缩放系数。

### 4.4.3 三者演进定位
- **Adagrad**：全历史累加平方梯度（易衰减停滞）；
- **RMSprop**：改为 EMA（核心桥梁，直接通向 Adam 的二阶矩）；
- **Adadelta**：额外引入更新量 EMA（历史与教学意义大于现代实战意义）。

---

## 4.5 Adam：Momentum 与 RMSprop 的结合

### 4.5.1 核心思想
**Adam（Adaptive Moment Estimation）** 同时维护两个状态，回答两个问题：
- **一阶矩 $m_t$（类似 Momentum）**：最近一段时间梯度大致指向哪？（默认 $\beta_1 = 0.9$，方向需灵敏适应）；
- **二阶矩 $v_t$（类似 RMSprop）**：最近一段时间每个参数的梯度尺度大概多大？（默认 $\beta_2 = 0.999$，尺度估计希望更长记忆、更稳定）。

直观概括：$\text{Adam} \approx \frac{\text{Momentum}}{\text{RMSprop scaling}}$。

### 4.5.2 为什么必须做偏差修正（Bias Correction）？
因为 $m_0 = 0,\; v_0 = 0$，训练初期的滑动平均会严重偏向 0：
- 第 1 步：$m_1 = \beta_1 \cdot 0 + (1-\beta_1)g_1 = (1-\beta_1)g_1$（若 $\beta_1=0.9$，被缩小为 $0.1 g_1$）；
- 第 2 步：若 $g_1 \approx g_2 \approx g$，则 $m_2 \approx (1-\beta_1)(1+\beta_1)g = (1-\beta_1^2)g$；
- 一般地，第 $t$ 步存在缩放偏差 $1 - \beta^t$。

因此 Adam 除以 $(1 - \beta_1^t)$ 和 $(1 - \beta_2^t)$ 进行无偏修正，完整 6 步更新公式为：
$$
\begin{aligned}
g_t &= \nabla_\theta L_{\mathcal{B}_t}(\theta_t) \\
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
\theta_{t+1} &= \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{aligned}
$$

### 4.5.3 实践优缺点
- **优点**：对学习率相对不敏感、易启动；自适应处理跨层梯度尺度差异；动量平滑噪声。
- **缺点**：需为每个参数额外维护 $m_t, v_t$ 两份状态（额外约 **$2P$** 显存开销）；部分视觉任务上泛化可能不如精调的 SGD + Momentum；**与 L2 正则结合存在耦合缺陷**（引出 AdamW）。

---

## 4.6 AdamW：解耦权重衰减（Decoupled Weight Decay）

### 4.6.1 为什么 Adam + L2 正则 $\ne$ Weight Decay？
- **L2 正则化**是 loss-level 的：在目标函数加 $\frac{\lambda}{2}\|\theta\|_2^2$，使梯度变为 $g_t^{\text{reg}} = g_t + \lambda\theta_{t-1}$；
- **Weight Decay** 是 optimizer-level 的：直接在更新规则中把参数乘上 $(1 - \eta\lambda)$。

在普通 SGD 中两者恰好等价。但在 Adam 中，若把 $\lambda\theta_{t-1}$ 混入梯度 $g_t^{\text{reg}}$，该正则项也会进入 $m_t$ 和 $v_t$，最终被分母 $\sqrt{\hat{v}_t} + \epsilon$ 缩放：
- 历史梯度大（$v_t$ 大）的参数，正则衰减被**削弱**；
- 历史梯度小（$v_t$ 小）的参数，正则衰减被**放大**。
结果导致 weight decay 失去了“统一收缩参数”的干净语义，与自适应学习率纠缠在一起。

### 4.6.2 AdamW 的解耦公式与代码差异
AdamW 将两者彻底拆开：$m_t, v_t$ **只由原始梯度 $g_t$ 更新**，weight decay **直接作用在参数 $\theta$ 上**：
$$
\theta_t = (1 - \eta\lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$
核心代码区别（仅在 `step()` 开头对参数直接衰减，不修改 `grad`）：
```python
# AdamW 核心：直接收缩参数，不把 weight_decay * p 加进 grad
if self.weight_decay > 0:
    p.mul_(1 - self.lr * self.weight_decay)

# 后续 m, v 仅使用原始 grad 更新
m.mul_(self.beta1).add_(grad, alpha=1 - self.beta1)
v.mul_(self.beta2).addcmul_(grad, grad, value=1 - self.beta2)
...
p.addcdiv_(m_hat, v_hat.sqrt() + self.eps, value=-self.lr)
```

### 4.6.3 参数分组（Parameter Groups）最佳实践
在 Transformer / ViT / LLM 中，通常只对权重矩阵做 weight decay，而对 `bias` 和 Normalization 层（LayerNorm / BatchNorm）关闭 weight decay：
```python
decay_params, no_decay_params = [], []
for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if name.endswith('bias') or 'norm' in name.lower():
        no_decay_params.append(param)
    else:
        decay_params.append(param)

optimizer = optim.AdamW([
    {'params': decay_params, 'weight_decay': 1e-2},
    {'params': no_decay_params, 'weight_decay': 0.0},
], lr=1e-3)
```

---

## 4.7 Muon：矩阵参数的正交化更新

> 全称：**MomentUm Orthogonalized by Newton-Schulz**

### 4.7.1 动机：从“逐元素缩放”走向“矩阵几何方向”
AdamW 仍然把权重矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 视为一堆独立标量逐元素缩放。但线性层权重本质是线性变换矩阵，其梯度/动量矩阵 $B_t$ 的奇异值往往极度不均衡，导致更新过度集中在少数主导方向上。

### 4.7.2 核心机制：Momentum + 正交化
$$
\text{Muon} = \text{Momentum} + \text{Orthogonalization}
$$
1. 维护矩阵动量（默认带 Nesterov 修正）：
   $$
   B_t = \mu B_{t-1} + G_t, \qquad D_t = G_t + \mu B_t
   $$
2. **理想正交化（SVD 视角）**：若对矩阵做奇异值分解 $B = U\Sigma V^\top$，去掉差异悬殊的奇异值 $\Sigma$，保留均衡方向结构：
   $$
   O = U V^\top
   $$
3. **高效近似（Newton-Schulz 迭代）**：每步对所有大矩阵做精确 SVD 代价太高。Muon 采用适合 GPU 高速矩阵乘法的 **5 阶多项式 Newton-Schulz 迭代**（由经典 3 阶形式 $X_{k+1} = \frac{3}{2}X_k - \frac{1}{2}X_k X_k^\top X_k$ 改进而来）：
   $$
   X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k
   $$
   论文通过实验调优的系数为：$a = 3.4445,\; b = -4.7750,\; c = 2.0315$，默认仅迭代 `ns_steps = 5` 步。
4. 配合解耦 weight decay 更新参数：$W_t = (1 - \eta\lambda)W_{t-1} - \eta O_t$。

### 4.7.3 Newton-Schulz 核心实现技巧
```python
def newton_schulz_5(X: Tensor, ns_steps: int = 5,
                    ns_coefficients=(3.4445, -4.7750, 2.0315), eps: float = 1e-7) -> Tensor:
    if X.ndim != 2:
        raise ValueError('Muon only supports 2D parameters.')
    a, b, c = ns_coefficients
    X = X / (X.norm() + eps)              # Frobenius 范数归一化，保证迭代收敛
    should_transpose = X.size(0) > X.size(1)
    if should_transpose:
        X = X.T                           # 保证行数 <= 列数，减小 X @ X.T 计算量
    for _ in range(ns_steps):
        A = torch.mm(X, X.T)
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a)
    return X.T if should_transpose else X
```

### 4.7.4 Muon 的严格适用边界与对比
- **适用范围**：仅适用于**隐藏层的 2D 权重矩阵**（Transformer / MLP 的 Linear 权重）。
- **不适用参数**：Bias、Embedding、LayerNorm/BatchNorm 参数及所有非 2D 参数。
- **推荐用法**：**混合优化器**——2D 隐藏层权重交给 **Muon**，其余参数交给 **AdamW**。
- **与 AdamW 的本质差异**：AdamW 维护 $M_t, V_t$（$2\times$ 状态），做逐元素缩放；Muon 只维护动量 $B_t$（$1\times$ 状态）+ Newton-Schulz 矩阵乘法，做矩阵级几何方向处理。

---

## 4.8 优化器地图：不同优化算法何时使用

### 4.8.1 PyTorch 常见 17 种优化器全景对照表

| 优化器 | 核心思想 | 额外状态开销 | 适用场景 | 推荐定位 |
| :--- | :--- | :--- | :--- | :--- |
| **SGD** | 直接沿负梯度更新 | 无 | 教学起点、极简 baseline | 实践中需配合 momentum |
| **SGD + Momentum** | 梯度方向指数滑动平均，赋予惯性 | 约 $1\times$ 参数量 | 经典 CNN（ResNet/VGG）、低状态开销训练 | **经典视觉强基线** |
| **Nesterov Momentum** | 惯性方向提前看一步再修正 | 约 $1\times$ 参数量 | 部分视觉 recipe | 可选改进 |
| **Adagrad** | 累加历史平方梯度缩放每个参数 LR | 约 $1\times$ 参数量 | 稀疏特征、推荐系统、在线学习 | 特定稀疏场景有价值 |
| **RMSprop** | 平方梯度 EMA 替代全历史累加 | 约 $1\times$ 参数量 | 旧版 RNN、强化学习 | 理解 Adam 的铺垫，非首选 |
| **Adadelta** | RMSprop + 历史更新量平方 EMA | 约 $2\times$ 参数量 | 早期减少手调 LR 的尝试 | 历史意义强，不优先尝试 |
| **Adam** | 一阶动量 + 二阶矩缩放 + 偏差修正 | 约 $2\times$ 参数量 | 通用训练、老代码基线 | 现代训练优先用 AdamW |
| **AdamW** | Adam + 解耦权重衰减 | 约 $2\times$ 参数量 | Transformer、ViT、LLM、微调 | **现代默认首选起点** |
| **Adamax** | 基于无穷范数的 Adam 变体 | 约 $2\times$ 参数量 | 原论文变体、少量实验对比 | 了解即可 |
| **NAdam** | Adam + Nesterov 动量 | 约 $2\times$ 参数量 | 尝试 Adam 的 Nesterov 变体 | 了解即可 |
| **RAdam** | 修正 Adam 早期自适应 LR 方差过大 | 约 $2\times$ 参数量 | 不方便精细调 warmup 时可试 | 了解即可 |
| **SparseAdam** | 仅为稀疏梯度位置维护 Adam 状态 | 仅稀疏更新部分 | Sparse Embedding、稀疏张量梯度 | 特定稀疏梯度工具 |
| **Adafactor** | 对二阶矩做行列分解降低显存 | $< 1\times$（亚线性） | 超大 Transformer、显存紧张 | 大模型省显存工具 |
| **LBFGS** | 拟牛顿法，近似利用二阶曲率 | 多组历史向量 | 小模型、全 batch、风格迁移、PINN | 特殊精细优化（需 `closure()`） |
| **Rprop** | 仅用梯度符号调整步长 | 约 $1\times$ 参数量 | 早期全 batch 训练 | 现代 mini-batch 少用 |
| **ASGD** | 对 SGD 参数轨迹做平均 | 较低 | 传统随机优化、凸优化 | 深度学习主线较弱 |
| **Muon** | 矩阵动量 + Newton-Schulz 正交化 | 约 $1\times$ + 矩阵乘 | 隐藏层 2D 权重矩阵（配 AdamW 混用） | 现代前沿矩阵优化方向 |

### 4.8.2 一句话选型决策树
- **不知道选什么**：先上 **`AdamW`**（配合 `warmup + cosine decay`），把精力放在调 LR、weight decay 和 scheduler 上；
- **经典 CNN 视觉任务**：`SGD + momentum=0.9 + weight_decay=1e-4 + Step/Cosine LR` 依然极强；
- **稀疏特征 / 稀疏梯度**：考虑 `Adagrad` / `SparseAdam`；
- **超大模型显存受限**：考虑 `Adafactor`；
- **小规模全 batch 平滑精细优化**：考虑 `LBFGS`；
- **探索现代大矩阵优化**：在保留 AdamW baseline 的前提下尝试 `Muon（2D 权重）+ AdamW（其他参数）`。

---

## 4.9 学习率调度器（Learning Rate Schedulers）

### 4.9.1 核心直觉与分工
- **优化器**回答：给定当前学习率和梯度，参数怎么更新？
- **学习率调度器**回答：训练到这一步时，学习率应该是多少？
- **常见动力学**：训练初期用 **Warmup**（从极小值线性升温，防止参数和 Adam 一/二阶矩初期不稳定引发震荡）→ 中期用较大 LR 快速探索 → 后期逐渐衰减 LR 精细收敛。

### 4.9.2 常见 PyTorch Scheduler 速查表

| Scheduler | 变化规律 | 适合场景 | 预期调用频率 |
| :--- | :--- | :--- | :--- |
| **StepLR** | 每隔 `step_size` 乘以 `gamma` | 简单 baseline、经典 CNN | 每 **epoch** |
| **MultiStepLR** | 在指定 `milestones` 处乘以 `gamma` | 经典视觉 recipe（固定 epoch 降 LR） | 每 **epoch** |
| **ExponentialLR** | 每次调用乘以固定 `gamma`（$\eta_t = \eta_0 \gamma^t$） | 希望平滑持续指数衰减 | 每 **epoch** |
| **CosineAnnealingLR** | 按余弦曲线从初始值平滑降至 `eta_min` | Transformer、ViT、现代微调 | 每 **epoch** 或每 **step**（取决于 `T_max` 单位） |
| **CosineAnnealingWarmRestarts** | 余弦衰减后周期性重启至较大 LR | 希望周期性跳出并重新探索参数空间 | 通常每 **epoch** 或更细粒度 |
| **ReduceLROnPlateau** | 监控指标连续 `patience` 轮无改善时乘 `factor` | 训练轮数不固定、验证波动大 | **每次验证后**（需传指标：`scheduler.step(val_loss)`） |
| **OneCycleLR** | 1cycle policy：先升至 `max_lr` 再大幅下降 | 快速训练、Super-Convergence | **每 batch（step）** |
| **CyclicLR** | 在上下界之间周期性循环 | 周期性探索学习率区间 | **每 batch（step）** |
| **LinearLR** | 线性增大或减小学习率 | Warmup 或简单线性衰减 | 每 **epoch** 或每 **step** |
| **SequentialLR** | 按 `milestones` 串联多个子 scheduler | **Warmup + Cosine Decay** 标准组合 | 与子 scheduler 一致 |
| **LambdaLR** | 按自定义函数 `lr_lambda(step)` 返回比例因子 | 复现论文自定义学习率曲线 | 取决于自定义设计 |

### 4.9.3 三种经典训练循环调用模板

#### 1. Epoch-level（如 `StepLR` / 按 epoch 设 `T_max` 的 `CosineAnnealingLR`）
```python
for epoch in range(num_epochs):
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = compute_loss(model(x), y)
        loss.backward()
        optimizer.step()
    scheduler.step()  # 每个 epoch 结束后调用一次
```

#### 2. Validation-level（`ReduceLROnPlateau`）
```python
for epoch in range(num_epochs):
    train_one_epoch(model, train_loader, optimizer)
    val_loss = evaluate(model, val_loader)
    scheduler.step(val_loss)  # 必须传入监控指标
```

#### 3. Batch-level（`OneCycleLR` 或按总 step 设计的 `Warmup + Cosine`）
```python
total_steps = num_epochs * len(train_loader)
warmup_steps = int(0.1 * total_steps)
warmup = lr.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
cosine = lr.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
scheduler = lr.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

for epoch in range(num_epochs):
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = compute_loss(model(x), y)
        loss.backward()
        optimizer.step()
        scheduler.step()  # 每个 mini-batch 后紧跟 optimizer.step() 调用
```

> [!CAUTION]
> **避坑铁律**：`scheduler` 的参数单位必须与 `scheduler.step()` 的调用频率严格一致！例如 `CosineAnnealingLR(T_max=total_steps)` 或 `OneCycleLR` 若误放到 epoch 循环外调用，实际步数会远远少于预期，学习率几乎不会按曲线变化。

---

## 4.10 本章练习题与核心解析

1. **Momentum 机制**：维护动量 $v_t = \beta v_{t-1} + g_t$，参数更新 $\theta_{t+1} = \theta_t - \eta v_t$；方向一致的梯度不断**累积**（加速），正负反复震荡的梯度相互**抵消**（平滑）。
2. **RMSprop 相比 Adagrad 的最核心改进**：将历史平方梯度的**全量累加**改为**指数滑动平均（EMA）**，使久远梯度影响逐渐减弱，避免有效学习率单调衰减至停滞。
3. **Adam 三要素**：$m_t$ 为**一阶矩**估计（平滑方向），$v_t$ 为**二阶矩**估计（衡量梯度尺度）；因两者从 0 初始化导致初期偏小，必须进行**偏差修正**（$\hat{m}_t = \frac{m_t}{1-\beta_1^t},\; \hat{v}_t = \frac{v_t}{1-\beta_2^t}$）。
4. **AdamW 的核心特点**：将 weight decay 与梯度更新**解耦**，直接对参数衰减（$(1-\eta\lambda)\theta_{t-1}$），而一阶矩与二阶矩仍仅由原始梯度更新。
5. **`OneCycleLR` 代码补全**：在 `optimizer.step()` 之后立即补充 `scheduler.step()`。因为 `OneCycleLR` 是按训练 step（mini-batch）设计的调度器，必须在内层 batch 循环中每步更新，否则实际调度进度会与 `epochs * steps_per_epoch` 严重不符。
