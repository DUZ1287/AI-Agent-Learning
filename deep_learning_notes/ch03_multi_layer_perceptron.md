# 第三章：多层感知机（Multi-Layer Perceptron, MLP）详细学习笔记

> 来源：[Datawhale deep-learning-notes — Part 1：深度学习基础（Chapter 3）](https://datawhalechina.github.io/deep-learning-notes/zh/index-parts/part01.html)
> 覆盖小节：3.1 – 3.9（全章节）

---

## 本章全景导读

本章的核心教学理念是：**先用 NumPy 亲手写出每一层的前向传播（`forward`）与反向传播（`backward`），在真实数据集 MNIST 上跑通训练并用数值梯度检查验证，最后再回到 PyTorch `nn.Module` 看清框架自动封装了什么。**

```mermaid
flowchart LR
    X["输入图像展平 X (B, 784)"] --> L1["Linear1: H = XW1 + b1"]
    L1 --> H["Pre-activation H (B, H)"]
    H --> Act["ReLU: A = max(0, H)"]
    Act --> A["Hidden 表示 A (B, H)"]
    A --> L2["Linear2: Z = AW2 + b2"]
    L2 --> Z["Logits Z (B, 10)"]
    Z --> CE["Softmax + CrossEntropy"]
    CE --> L["标量损失 L"]
    L -.->|"dZ = (Y_hat - Y) / B"| L2
    L2 -.->|"dA = dZ @ W2.T"| Act
    Act -.->|"dH = dA * (H > 0)"| L1
    L1 -.->|"dX = dH @ W1.T"| X
```

---

## 3.1 从线性分类器到 MLP：为什么需要隐藏层

### 3.1.1 MNIST 分类问题与输入展平
- **任务定义**：MNIST 是手写数字 10 分类任务（$y \in \{0, 1, \dots, 9\}$），每张灰度图是 $28 \times 28$ 矩阵 $X_{\text{image}} \in \mathbb{R}^{28 \times 28}$。
- **展平（Flatten）**：全连接层接收一维特征向量，因此需要将每张图片展平为 784 维向量：
  $$
  x \in \mathbb{R}^{28 \times 28} \rightarrow x \in \mathbb{R}^{784}
  $$
  对于批量大小（batch size）为 $B$ 的输入，输入矩阵为 $X \in \mathbb{R}^{B \times 784}$（每行是一张展平后的图片）。
- **代价与局限**：展平会丢失图像的二维空间结构（像素的上下左右邻域关系不再被显式表达），这部分缺陷将在后续 CNN / ViT 中解决。

### 3.1.2 线性分类器与 Logits
最简单的分类模型是用一次线性变换将 784 维输入直接映射到 10 个类别分数：
$$
Z = XW + b
$$
维度对应关系：
- $X \in \mathbb{R}^{B \times 784}$
- $W \in \mathbb{R}^{784 \times 10}$
- $b \in \mathbb{R}^{10}$
- $Z \in \mathbb{R}^{B \times 10}$

**什么是 Logits？**
- $Z$ 称为 **logits**，是模型对每个类别的**未归一化原始打分**（可正可负，和不一定为 1，不是概率）。
- 预测类别可直接取最大分数索引：$\hat{y} = \arg\max_j z_j$。

**线性分类器学到了什么？**
对单个样本的第 $j$ 类，分数为：
$$
z_j = x^\top w_j + b_j
$$
其中 $w_j$ 是 $W$ 的第 $j$ 列。从直觉上看，$w_j$ 可以理解成第 $j$ 个数字的**模板**——输入图像 $x$ 与模板 $w_j$ 内积越大，该类别得分越高。但线性分类器只能学习超平面决策边界（$x^\top w + b = 0$），面对数字的平移、旋转、粗细变化等非线性模式时表达能力明显不足。

### 3.1.3 为什么只堆叠线性层没有用？
假设直接串联两个线性层而不加任何非线性操作：
$$
\begin{aligned}
H &= XW_1 + b_1 \\
Z &= HW_2 + b_2
\end{aligned}
$$
代入展开：
$$
Z = (XW_1 + b_1)W_2 + b_2 = X(W_1W_2) + (b_1W_2 + b_2)
$$
令 $W' = W_1W_2,\; b' = b_1W_2 + b_2$，则 $Z = XW' + b'$。
> **核心结论**：没有非线性激活函数时，任意多层线性层堆叠，本质上依然等价于**一个单层线性模型**，表达能力没有任何提升。

### 3.1.4 引入隐藏层与激活函数（两层 MLP）
在两层线性变换之间插入非线性**激活函数** $\phi$（如 ReLU）：
$$
\begin{aligned}
H &= XW_1 + b_1 && \text{（pre-activation，形状 } B \times D_{\text{hidden}}\text{）} \\
A &= \phi(H) && \text{（post-activation 隐藏表示，形状 } B \times D_{\text{hidden}}\text{）} \\
Z &= AW_2 + b_2 && \text{（输出 logits，形状 } B \times 10\text{）}
\end{aligned}
$$
整体函数形式为 $f(X) = \operatorname{ReLU}(XW_1 + b_1)W_2 + b_2$。隐藏层先从原始像素中提取更高层的特征表示，再由第二层线性变换完成分类；隐藏维度 $D_{\text{hidden}}$（如 256）是控制模型容量的超参数。

---

## 3.2 激活函数：给神经网络加入非线性

### 3.2.1 反向传播的数学本质：雅可比矩阵与 VJP
对于向量到向量的函数 $y = f(x)$（$x \in \mathbb{R}^n,\; y \in \mathbb{R}^m$），其导数不再是标量，而是**雅可比矩阵（Jacobian Matrix）**：
$$
J_f(x) = \frac{\partial y}{\partial x} =
\begin{bmatrix}
\frac{\partial y_1}{\partial x_1} & \frac{\partial y_1}{\partial x_2} & \cdots & \frac{\partial y_1}{\partial x_n} \\
\frac{\partial y_2}{\partial x_1} & \frac{\partial y_2}{\partial x_2} & \cdots & \frac{\partial y_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial y_m}{\partial x_1} & \frac{\partial y_m}{\partial x_2} & \cdots & \frac{\partial y_m}{\partial x_n}
\end{bmatrix} \in \mathbb{R}^{m \times n}
$$
在复合函数 $x \to y = f(x) \to L$ 中，已知上游梯度 $\frac{\partial L}{\partial y}$，由链式法则（行向量约定）：
$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \frac{\partial y}{\partial x} = \frac{\partial L}{\partial y} J_f(x)
$$
> **核心洞见**：每个模块的 `backward` 本质上都在计算 **VJP（Vector-Jacobian Product，向量-雅可比积）**。深度学习框架从不显式构造完整的 $J_f(x)$（例如 1000 维到 1000 维的雅可比矩阵就有 $10^6$ 个元素），而是直接推导并高效计算上游梯度乘以雅可比矩阵的最终结果。

### 3.2.2 为什么逐元素激活函数的 backward 可以写成逐元素乘法？
对于逐元素激活函数 $A_{b,d} = \phi(H_{b,d})$，第 $(b,d)$ 个输出只依赖第 $(b,d)$ 个输入，与其他任何位置无关：
$$
\frac{\partial A_{b,d}}{\partial H_{b',d'}} = 0 \quad \text{当 } (b,d) \ne (b',d')
$$
因此，将其展平后对应的**雅可比矩阵是对角矩阵**，对角线元素就是局部导数 $\phi'(H_{b,d})$。向量乘以对角矩阵等价于逐元素相乘（Hadamard 积 $\odot$）：
$$
\frac{\partial L}{\partial H} = \frac{\partial L}{\partial A} \odot \phi'(H)
$$

> [!IMPORTANT]
> **概念辨析：保持张量形状不变 $\ne$ 逐元素作用！**
> Sigmoid、Tanh、ReLU 之所以能用逐元素乘法算 backward，根本原因是**逐元素作用 $\Rightarrow$ 雅可比矩阵是对角矩阵**。反例：**Softmax** 同样不改变张量形状，但每个输出依赖同一行的所有输入，其雅可比矩阵存在非对角项，因此**不能**写成简单的逐元素乘法。

### 3.2.3 三种经典激活函数深度对比

| 特性 | Sigmoid | Tanh | ReLU |
| :--- | :--- | :--- | :--- |
| **前向公式** | $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$ | $\operatorname{ReLU}(x) = \max(0, x)$ |
| **输出值域** | $(0, 1)$ | $(-1, 1)$ | $[0, +\infty)$ |
| **标量导数** | $y(1 - y)$ | $1 - y^2$ | $x > 0$ 时为 $1$，$x < 0$ 时为 $0$（$x=0$ 实现约定为 $0$） |
| **矩阵 VJP** | $G \odot Y \odot (1 - Y)$ | $G \odot (1 - Y^2)$ | $G \odot \mathbb{1}(X > 0)$ |
| **forward 缓存内容** | 输出 $Y = \sigma(X)$ | 输出 $Y = \tanh(X)$ | **输入 $X$**（或布尔掩码 `X > 0`） |
| **核心优点** | 输出可解释为概率，平滑可导 | **以 0 为中心**（正负对称，比 Sigmoid 更适合隐藏层） | 计算极快；正半轴导数恒为 1，有效缓解梯度消失；诱导**稀疏激活** |
| **核心缺陷** | 非零中心；$|x|$ 较大时饱和，导数 $\approx 0$，引发**梯度消失** | $|x|$ 较大时同样存在**饱和与梯度消失** | 若神经元长期落入负半轴，梯度恒为 0 无法更新（**Dead ReLU**） |

### 3.2.4 NumPy 模块实现范式
```python
class Sigmoid(Module):
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.ctx = 1 / (1 + np.exp(-x))  # 缓存输出 Y
        return self.ctx

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad * self.ctx * (1 - self.ctx)

class Tanh(Module):
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.ctx = np.tanh(x)            # 缓存输出 Y
        return self.ctx

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad * (1 - np.square(self.ctx))

class ReLU(Module):
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.ctx = x > 0                 # 缓存 mask（或直接缓存输入 x）
        return x * self.ctx

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad * self.ctx
```

---

## 3.3 Softmax 与 Cross Entropy：从 Logits 到分类损失

### 3.3.1 Softmax 与数值稳定性
将单样本 logits $z = [z_1, \dots, z_C]$ 转化为概率分布：
$$
\hat{y}_j = \frac{\exp(z_j)}{\sum_{k=1}^{C}\exp(z_k)}
$$
满足 $\hat{y}_j > 0$ 且 $\sum_{j=1}^C \hat{y}_j = 1$。

**数值溢出问题与修正技巧**：
当 logits 数值较大（如 `[1000.0, 1001.0, 1002.0]`）时，`np.exp(z)` 会上溢为 `inf`，导致 `inf / inf = nan`。
利用 Softmax 的平移不变性（分子分母同乘 $\exp(-m)$，其中 $m = \max_k z_k$）：
$$
\frac{\exp(z_j - m)}{\sum_{k=1}^C \exp(z_k - m)} = \frac{\exp(z_j)\exp(-m)}{\sum_{k=1}^C \exp(z_k)\exp(-m)} = \frac{\exp(z_j)}{\sum_{k=1}^C \exp(z_k)}
$$
稳定版实现：
```python
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
```

### 3.3.2 Cross Entropy（交叉熵损失）
- **类别编号形式（代码常用，紧凑）**：对真实类别为 $y$ 的单样本：
  $$
  L = -\log \hat{y}_y
  $$
  直觉：正确类概率 0.9 时损失 $\approx 0.105$；若概率仅 0.01，损失飙升至 $\approx 4.605$。本质是在惩罚模型对正确类别不够自信。
- **二分类特例**：$L = -[y \log \hat{y} + (1 - y)\log(1 - \hat{y})]$，即逻辑回归损失。
- **One-Hot 形式（推导常用）**：设真实标签 one-hot 向量 $Y_j = \mathbb{1}(j=y)$，则：
  $$
  L = -\sum_{j=1}^C Y_j \log \hat{Y}_j
  $$
- **Batch 平均损失**：
  $$
  L = -\frac{1}{B}\sum_{i=1}^B \log \hat{Y}_{i, y_i} = -\frac{1}{B}\sum_{i=1}^B \sum_{j=1}^C Y_{i,j}\log \hat{Y}_{i,j}
  $$
  实现时在 `log` 内加 `eps = 1e-12` 防止 `log(0)`。

### 3.3.3 单独 Softmax 的反向传播推导
因为分母包含所有类别，每个 $z_i$ 会影响所有 $\hat{y}_j$。对 $\hat{y}_j = \frac{\exp(z_j)}{\sum_k \exp(z_k)}$ 求偏导：
$$
\frac{\partial \hat{y}_j}{\partial z_i} =
\begin{cases}
\hat{y}_j(1 - \hat{y}_j), & i = j \\
-\hat{y}_j \hat{y}_i, & i \ne j
\end{cases}
= \hat{y}_j\big(\mathbb{1}(i=j) - \hat{y}_i\big)
$$
设上游梯度 $g = \frac{\partial L}{\partial \hat{y}}$，则 VJP 为：
$$
\frac{\partial L}{\partial z_i} = \sum_{j=1}^C g_j \hat{y}_j\big(\mathbb{1}(i=j) - \hat{y}_i\big) = g_i \hat{y}_i - \hat{y}_i \sum_{j=1}^C g_j \hat{y}_j = \hat{y}_i \left(g_i - \sum_{j=1}^C g_j \hat{y}_j\right)
$$
Batch 版 NumPy 实现（不构造雅可比矩阵）：
```python
def softmax_backward(grad: np.ndarray, probs: np.ndarray) -> np.ndarray:
    dot = np.sum(grad * probs, axis=1, keepdims=True)
    return probs * (grad - dot)
```

### 3.3.4 Softmax + Cross Entropy 联合反向传播推导（必背）
将交叉熵与 Softmax 合并，对单样本 $L = -\sum_{j=1}^C y_j \log \hat{y}_j$ 求关于 $z_i$ 的梯度：
1. 先求 $\frac{\partial L}{\partial \hat{y}_j} = -\frac{y_j}{\hat{y}_j}$；
2. 代入链式法则与 Softmax 导数：
   $$
   \frac{\partial L}{\partial z_i} = \sum_{j=1}^C \left(-\frac{y_j}{\hat{y}_j}\right) \hat{y}_j\big(\mathbb{1}(i=j) - \hat{y}_i\big) = -\sum_{j=1}^C y_j \mathbb{1}(i=j) + \hat{y}_i \sum_{j=1}^C y_j
   $$
3. 利用 one-hot 性质 $\sum_{j=1}^C y_j = 1$ 且第一项仅 $j=i$ 非零，得到极其简洁的结果：
   $$
   \frac{\partial L}{\partial z_i} = \hat{y}_i - y_i \quad \Longrightarrow \quad \text{Batch 平均版本：}\; \frac{\partial L}{\partial Z} = \frac{1}{B}(\hat{Y} - Y)
   $$

**梯度方向的直觉意义**：
- 对**正确类别** $y$：梯度为 $\hat{y}_y - 1 \le 0$，负梯度更新会**推高**正确类别的 logit；
- 对**错误类别** $j \ne y$：梯度为 $\hat{y}_j \ge 0$，负梯度更新会**压低**错误类别的 logit。

### 3.3.5 联合模块实现与 PyTorch 避坑指南
```python
class CrossEntropyLoss(Module):
    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> np.floating:
        probs = softmax(logits)
        self.ctx = (probs, targets)
        batch_size = probs.shape[0]
        correct_probs = probs[np.arange(batch_size), targets]
        return -np.mean(np.log(correct_probs + self.eps))

    def backward(self) -> np.ndarray:
        probs, targets = self.ctx
        batch_size = probs.shape[0]
        grad = probs.copy()
        grad[np.arange(batch_size), targets] -= 1
        return grad / batch_size
```

> [!WARNING]
> **PyTorch 高频坑点**：`nn.CrossEntropyLoss()` 内部已以数值稳定方式融合了 `log_softmax` + `NLLLoss`，**必须直接传入原始 `logits`**。切勿先手动执行 `torch.softmax(logits, dim=1)` 再传给 `CrossEntropyLoss`，否则不仅语义错误，还会导致数值不稳定。

---

## 3.4 线性层的前向传播与反向传播

### 3.4.1 前向传播
给定输入 $X \in \mathbb{R}^{B \times D_{\text{in}}}$，权重 $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$，偏置 $b \in \mathbb{R}^{D_{\text{out}}}$：
$$
Y = XW + b \in \mathbb{R}^{B \times D_{\text{out}}}
$$
其中偏置 $b$ 会沿 batch 维广播，加到每个样本的输出上：$Y_{i,j} = \sum_{k=1}^{D_{\text{in}}} X_{i,k} W_{k,j} + b_j$。

### 3.4.2 反向传播逐项推导
设上游梯度 $G = \frac{\partial L}{\partial Y} \in \mathbb{R}^{B \times D_{\text{out}}}$，线性层需要计算三项梯度：

1. **对输入 $X$ 的梯度（继续传给前一层）**：
   固定 $X_{i,k}$，它参与了第 $i$ 个样本全部 $D_{\text{out}}$ 个输出的计算，且 $\frac{\partial Y_{i,j}}{\partial X_{i,k}} = W_{k,j}$：
   $$
   \frac{\partial L}{\partial X_{i,k}} = \sum_{j=1}^{D_{\text{out}}} G_{i,j} W_{k,j} \quad \Longrightarrow \quad \frac{\partial L}{\partial X} = G W^\top
   $$
   形状校验：$(B, D_{\text{out}}) \times (D_{\text{out}}, D_{\text{in}}) = (B, D_{\text{in}})$，与 $X$ 一致。

2. **对权重 $W$ 的梯度（用于更新 $W$）**：
   固定 $W_{k,j}$，它参与了 batch 中所有 $B$ 个样本第 $j$ 维输出的计算，且 $\frac{\partial Y_{i,j}}{\partial W_{k,j}} = X_{i,k}$：
   $$
   \frac{\partial L}{\partial W_{k,j}} = \sum_{i=1}^{B} X_{i,k} G_{i,j} \quad \Longrightarrow \quad \frac{\partial L}{\partial W} = X^\top G
   $$
   形状校验：$(D_{\text{in}}, B) \times (B, D_{\text{out}}) = (D_{\text{in}}, D_{\text{out}})$，与 $W$ 一致。

3. **对偏置 $b$ 的梯度（用于更新 $b$）**：
   固定 $b_j$，它被广播加到所有 $B$ 个样本的第 $j$ 维输出，偏导均为 1：
   $$
   \frac{\partial L}{\partial b_j} = \sum_{i=1}^{B} G_{i,j} \quad \Longrightarrow \quad \frac{\partial L}{\partial b} = \sum_{i=1}^{B} G_i
   $$
   形状校验：沿 `axis=0` 求和，得到 $(D_{\text{out}},)$，与 $b$ 一致。

### 3.4.3 工程实现细节
- **前向必须保存输入 $X$**：因为计算 $\frac{\partial L}{\partial W} = X^\top G$ 时需要用到前向输入 $X$。
- **He Initialization（凯明初始化）**：配合 ReLU 时，使用 $W \sim \mathcal{N}\left(0, \frac{2}{D_{\text{in}}}\right)$（代码 `rng.standard_normal((in_f, out_f)) * math.sqrt(2.0 / in_f)`），偏置初始化为全 0，防止深层网络信号前向/反向过快放大或缩小。
- **职责解耦原则**：`forward` 算输出、`backward` 算梯度并存到 `param.grad`、`optimizer.step()` 根据梯度更新参数（如 SGD：`p -= lr * p.grad`）。

---

## 3.5 & 3.6 用 NumPy 搭建完整 MLP 并在 MNIST 上训练

### 3.5.1 两层 MLP 完整前向与反向链条
对于模型 `X -> Linear1 -> ReLU -> Linear2 -> CrossEntropyLoss -> L`：
- **前向**：$H = XW_1 + b_1 \;\to\; A = \operatorname{ReLU}(H) \;\to\; Z = AW_2 + b_2 \;\to\; L = \operatorname{CE}(Z, y)$
- **反向**（严格按**相反顺序**调用，因为由链式法则，求前一层梯度必须先有后一层传回的上游梯度）：
  1. $G_Z = \frac{\partial L}{\partial Z} = \frac{1}{B}(\hat{Y} - Y)$
  2. $\operatorname{Linear}_2$：$\frac{\partial L}{\partial W_2} = A^\top G_Z,\; \frac{\partial L}{\partial b_2} = \sum_i (G_Z)_i,\; G_A = G_Z W_2^\top$
  3. $\operatorname{ReLU}$：$G_H = G_A \odot \mathbb{1}(H > 0)$
  4. $\operatorname{Linear}_1$：$\frac{\partial L}{\partial W_1} = X^\top G_H,\; \frac{\partial L}{\partial b_1} = \sum_i (G_H)_i,\; G_X = G_H W_1^\top$

```python
class MLP(mlp.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        self.fc1 = mlp.Linear(input_dim, hidden_dim)
        self.relu = mlp.ReLU()
        self.fc2 = mlp.Linear(hidden_dim, num_classes)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.fc2(self.relu(self.fc1(x)))

    def backward(self, grad: np.ndarray) -> np.ndarray:
        grad = self.fc2.backward(grad)
        grad = self.relu.backward(grad)
        return self.fc1.backward(grad)
```

### 3.6.1 MNIST 实战关键工程点
1. **数据预处理**：
   - 展平：`reshape(-1, 28 * 28)`；
   - 归一化：`astype(np.float32) / 255.0` 将像素值从 $[0, 255]$ 缩放到 $[0, 1]$，避免输入过大导致 logits 过大、训练不稳定。
2. **Mini-batch DataLoader**：
   - 每个 epoch 开始前打乱索引（`shuffle=True`），使每个 mini-batch 接近整体分布的随机采样；测试集无需打乱。
   - Mini-batch 在单步计算开销与梯度估计稳定性间折中，同时带来有益的随机性。
3. **Accuracy 计算**：直接 `np.argmax(logits, axis=1)`，无需经过 Softmax（单调递增函数不改变最大值位置）。
4. **标准训练循环**：`forward -> loss -> backward -> optimizer.step() -> optimizer.zero_grad()`，每轮结束统计 `train_loss / train_acc` 和 `test_loss / test_acc` 并绘制曲线，最后随机抽样可视化预测结果以排查模型错误模式。

---

## 3.7 反向传播检查：用数值梯度验证手写 Backward

### 3.7.1 为什么必须做梯度检查？
手写 `backward` 时，以下 5 类错误往往**不会触发形状报错**，但会悄悄毁掉训练效果：
1. 矩阵乘法转置方向写反；
2. Bias 梯度忘记沿 batch 维度求和；
3. CrossEntropy 忘记除以 `batch_size`；
4. ReLU backward 用错了前向缓存变量；
5. 参数更新时梯度符号写反。

### 3.7.2 中心差分与相对误差
相比单边差分 $\frac{f(x+\epsilon)-f(x)}{\epsilon}$，**中心差分（Central Difference）**更稳定精确：
$$
\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta_i + \epsilon) - L(\theta_i - \epsilon)}{2\epsilon}
$$
用**相对误差**衡量解析梯度 $g_{\text{analytic}}$ 与数值梯度 $g_{\text{numeric}}$ 的一致程度：
$$
\text{relative error} = \frac{\lVert g_{\text{analytic}} - g_{\text{numeric}} \rVert}{\lVert g_{\text{analytic}} \rVert + \lVert g_{\text{numeric}} \rVert + \epsilon}
$$

检查策略：对 `Linear`（构造标量 loss $L = \sum Y_{i,j}^2$，上游梯度 $2Y$，分别查 `dW, db, dX`）、`ReLU`、`CrossEntropyLoss` 以及完整微型 MLP（如 `input_dim=4, hidden_dim=6, num_classes=3`）逐一校验。

### 3.7.3 数值梯度检查的 5 条注意事项
1. **极慢**：$N$ 个参数需约 $2N$ 次前向传播，**只用于小模型、小 batch 调试**，绝不放入正式训练循环。
2. **步长选择**：$\epsilon$ 太大近似误差大，太小浮点舍入误差显著，常用 $\epsilon = 10^{-5}$。
3. **精度要求**：优先使用 `float64`（`torch.double`），`float32` 容易出现精度不足。
4. **避开不可导点**：如 ReLU 在 $x=0$ 处不可导，测试输入应避开 0 附近。
5. **局部性**：通过检查只能说明在当前参数和输入点附近实现大概率正确，而非全局严格证明。

**PyTorch 内置检查工具**：对自定义 `torch.autograd.Function`，可使用 `torch.autograd.gradcheck(func, (x,))`（需 `dtype=torch.double, requires_grad=True`）。

---

## 3.8 用 PyTorch `nn.Module` 重新实现 MLP

### 3.8.1 模型定义与一个极易忽略的形状差异
```python
class MLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=256, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
```

> [!NOTE]
> **NumPy vs PyTorch 权重形状差异**：
> - 本章手写 NumPy 版本：$W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$，前向算 $XW + b$；
> - PyTorch `nn.Linear(in_features, out_features)`：内部权重形状是 **`(out_features, in_features)`**，前向算 $XW^\top + b$。例如 `nn.Linear(784, 256)` 的 `weight.shape` 为 `(256, 784)`。

### 3.8.2 NumPy 手写版与 PyTorch 版全景对照表

| 模块 / 步骤 | NumPy 手写版本 | PyTorch 版本 |
| :--- | :--- | :--- |
| 图像展平 | `x.reshape(B, -1)` | `nn.Flatten()` |
| 线性层 | `Linear(in, out)` | `nn.Linear(in, out)` |
| 激活函数 | `ReLU()` | `nn.ReLU()` |
| 分类损失 | `CrossEntropyLoss()`（输入 logits） | `nn.CrossEntropyLoss()`（输入 logits） |
| 反向传播 | 逐层手写 `backward()` | `loss.backward()`（Autograd 自动沿计算图反传） |
| 参数更新 | `p -= lr * p.grad` | `optimizer.step()` + `optimizer.zero_grad()` |
| 批数据加载 | 手写 `DataLoader` 切片打乱 | `torch.utils.data.DataLoader` |
| 评估模式 | 手写评估循环 | `model.eval()` + `with torch.inference_mode():` |

PyTorch 并没有改变任何数学本质，而是自动完成了三件事：**记录计算图、自动求梯度、统一管理参数与优化器**。

---

## 3.9 本章练习题与核心解析

1. **连续堆叠多层线性层不加非线性操作**，等价于一个 **线性** 模型；MLP 通过在线性层间加入 **激活函数** 获得非线性表达能力。
2. **PyTorch `nn.CrossEntropyLoss()` 应传入什么？**
   - 答案：**模型直接输出的 logits**（不要提前做 softmax，也不要传 argmax 或 one-hot）。
3. **线性层 $Y=XW+b$ 反向传播三公式**：
   - $\frac{\partial L}{\partial X} = GW^\top$，$\frac{\partial L}{\partial W} = X^\top G$，$\frac{\partial L}{\partial b} = \sum_{i=1}^B G_i$。
4. **数值梯度检查正确说法**：
   - 常用**中心差分**近似梯度并与手写 backward 解析梯度比较；计算代价极高（$2N$ 次前向），不可每步执行，且应避开 ReLU 在 0 附近的不可导点。
5. **形状追踪题**：输入 `x = torch.randn(32, 1, 28, 28)` 经过 `Flatten -> Linear(784, 128) -> ReLU -> Linear(128, 10)`：
   - `logits.shape` = `torch.Size([32, 10])`（32 个样本，每样本 10 类 logits）；
   - `model[1].weight.shape` = `torch.Size([128, 784])`（PyTorch `nn.Linear` 权重按 `(out_features, in_features)` 存储）。
