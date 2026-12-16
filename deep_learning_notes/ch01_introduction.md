# Chapter 1: 深度学习简介 — 学习笔记

> 整理自 Datawhale [`deep-learning-notes` 中文版第一章](https://github.com/datawhalechina/deep-learning-notes/tree/main/zh/ch1-introduction)，覆盖 1.1–1.6 全部小节的核心思想、数学推导、概念对比与高频易错点。

```mermaid
flowchart LR
    A["1.1 参数化函数<br/>y_hat = f(x; θ)"] --> B["1.2 损失函数<br/>L(y_hat, y) 量化误差"]
    B --> C["1.3 计算图与反向传播<br/>链式法则求梯度 ∇L"]
    C --> D["1.4 梯度下降<br/>θ ← θ - η∇L 更新参数"]
    D -.->|"循环迭代"| A
    E["1.5 高维优化直觉<br/>鞍点 · 过参数化 · SGD 噪声 · 流形假设"] -.->|"解释为何可训练"| D
```

---

## 1.1 神经网络：一个可学习的函数

原文：[ch1.1-neural-network.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.1-neural-network.qmd)

### 核心动机：从输入到输出的复杂映射
绝大多数机器学习任务（图像分类、情感分析、时序预测、机器翻译）本质上都是在寻找从输入 $x$ 到输出 $y$ 的映射函数 $y = f(x)$。现实任务之所以不能用简单初等函数刻画，是因为具有四大难点：
1. **输入维度极高**（如 $224 \times 224 \times 3$ 的彩色图像维度高达 $150528$）；
2. **高度非线性**；
3. **有效模式呈多层次结构**（如像素边缘 $\to$ 局部形状 $\to$ 物体语义）；
4. **统计规律分布复杂**，难以人工手写特征提取规则。

### 本质定义：可学习的参数化函数
神经网络剥去“神经元堆叠”的表象后，最精准的数学定义是**参数化函数**：

$$
\hat{y} = f(x; \theta)
$$

理解该定义的三个关键词：
- **函数（Function）**：本质仍是输入到输出的数学映射，而非神秘黑盒。
- **参数化（Parameterized）**：函数形式固定时，具体映射行为完全由参数集合 $\theta$ 决定。
- **可学习（Learnable）**：参数 $\theta$ 无需人工设定，而是通过数据驱动进行**迭代优化**（随机初始化参数 $\to$ 模型预测 $\to$ 计算与目标的偏差 $\to$ 调整参数 $\to$ 重复迭代）。

### “网络”与“深度”的真正含义
- **为什么叫“网络”**：受生物神经系统启发（仅借用连接理念而非生理复刻），将许多**简单变换单元**按阶段组织成**层（Layer）**连接起来，前一层输出作为后一层输入。
- **深度的意义——分层处理信息**：深度的核心不是单纯“层数多”，而是把一步到位的复杂映射拆解为**多阶段连续变换**，逐层提炼表示（浅层提取边缘/纹理 $\to$ 中层组合局部形状 $\to$ 深层整合高层语义）：

$$
\hat{y} = f_L(f_{L-1}(\cdots f_2(f_1(x)) \cdots))
$$

- **通用性来源**：不同领域任务均可抽象为 $x \to y$ 的映射；CNN（空间特征）、RNN/Attention（序列上下文）只是函数 $f$ 的具体结构不同，底层本质一致。

> [!IMPORTANT]
> **模型训练后真正学到了什么？**
> 神经网络学到的**不是**显式写死的 `if-else` 规则，也不是人类意义上的概念理解，而是**将数据中的统计规律编码进了一组最优参数配置 $\theta$ 及其决定的函数行为**。这也解释了对抗/相似特征误判（如把尖耳圆眼的兔子误判为猫），以及**泛化与过拟合**的分野：训练目标是学到通用统计规律，而非死记硬背训练样本。

---

## 1.2 损失函数：模型如何知道自己错了多少

原文：[ch1.2-loss-function.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.2-loss-function.qmd)

### 从定性比较到定量优化目标
设真实目标值（target）为 $y$，模型预测值（prediction）为 $\hat{y} = f(x; \theta)$。直接用差值 $\hat{y} - y$ 会导致正负误差抵消，取平方即可得到最基础的单样本平方损失 $L(\hat{y}, y) = (\hat{y} - y)^2$。

由于训练数据 $(x, y)$ 已知且固定，唯一可调的是参数 $\theta$，因此**损失本质上是参数 $\theta$ 的函数**，训练被严格表述为参数空间中的最小化问题：

$$
\min_{\theta} L(f(x; \theta), y)
$$

### 不同任务的损失函数选择
损失函数不是固定的，**选择什么损失函数，本质上是在定义什么样的预测才算“好”**：

| 任务类型 | 典型场景 | 输出特点 | 常用损失函数 | 核心公式 / 目标 |
| :--- | :--- | :--- | :--- | :--- |
| **回归（Regression）** | 房价预测、气温预测、物理量估计 | 连续实数值 | 均方误差（MSE） | $L_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$ |
| **分类（Classification）** | 图像识别、情感分类 | 各类别的分数 / 概率分布 | 交叉熵（Cross Entropy） | 让正确类别的预测概率尽可能大，错误类别尽可能小 |

### 单样本损失、全局目标与 Mini-batch
- **全数据集目标（经验风险）**：在包含 $N$ 个样本的训练集 $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ 上最小化平均损失：
  $$
  \min_{\theta} J(\theta) = \frac{1}{N} \sum_{i=1}^{N} L(f(x_i; \theta), y_i)
  $$
- **Mini-batch 损失**：实际训练通常每次取一小批样本（大小为 $B$）计算平均损失并更新参数：
  $$
  L_{\text{batch}} = \frac{1}{B} \sum_{i=1}^{B} L_i
  $$

### 核心闭环与遗留问题
一切深度学习模型（MLP、CNN、Transformer、LLM）的训练骨架均为：

$$
\text{Prediction} \rightarrow \text{Loss} \rightarrow \text{Update Parameters}
$$

**遗留的关键问题**：损失值 $L$ 只是一个标量分数（告诉我们“错了多少”），当参数 $\theta = (w_1, \dots, w_n)$ 有数百万乃至数亿维时，仅凭 $L$ 无法知道每个参数该调大还是调小、该调多少。为此必须引入刻画损失对各参数局部敏感度的工具——**梯度（Gradient）**。

---

## 1.3 前向传播、反向传播与计算图

原文：[ch1.3-computation-graph.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.3-computation-graph.qmd)

### 梯度：损失对参数的局部敏感度
对多元参数 $\theta = (w_1, w_2, \ldots, w_n)$，损失函数对所有参数的偏导数组成**梯度向量**：

$$
\nabla_{\theta}L = \left( \frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \ldots, \frac{\partial L}{\partial w_n} \right)
$$

- **符号决定方向**：$\frac{\partial L}{\partial w_i} > 0$ 表示局部增大 $w_i$ 会使 $L$ 增大（应减小 $w_i$）；$\frac{\partial L}{\partial w_i} < 0$ 表示局部增大 $w_i$ 会使 $L$ 减小（应增大 $w_i$）。
- **绝对值决定敏感度**：$\left\lvert \frac{\partial L}{\partial w_i} \right\rvert$ 越大，微小改动 $w_i$ 引起的损失变化越剧烈。

### 计算图、前向传播与反向传播
将嵌套模型 $L = (wx + b - y)^2$ 拆解为基础算子序列：
$$
a = wx, \quad \hat{y} = a + b, \quad e = \hat{y} - y, \quad L = e^2
$$

以 $x=2, w=3, b=1, y=5$ 为例，计算图上的正反向流动如下：

```mermaid
flowchart LR
    subgraph Forward["前向传播 (从左向右算数值，并缓存中间量)"]
        direction LR
        w["w = 3"] & x["x = 2"] --> mul["a = w·x = 6"]
        mul & b["b = 1"] --> add["y_hat = a+b = 7"]
        add & y["y = 5"] --> sub["e = y_hat-y = 2"]
        sub --> sq["L = e² = 4"]
    end
```

- **前向传播（Forward Propagation）**：沿计算图正向依次求值直至得到 $L$，同时**保存反向求导所需的中间结果**（例如算 $\frac{\partial L}{\partial e} = 2e$ 必须用到前向缓存的 $e=2$；算 $\frac{\partial a}{\partial w} = x$ 需用到 $x=2$）。
- **反向传播（Backpropagation）**：从 $\frac{\partial L}{\partial L} = 1$ 开始，沿计算图逆向应用**链式法则（Chain Rule）**，每经过一个节点执行 **`传给前一节点的梯度 = 上游梯度 × 当前算子局部导数`**：
  $$
  \frac{\partial L}{\partial w} = \frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial a}\frac{\partial a}{\partial w} = 2e \cdot 1 \cdot 1 \cdot x = 8, \qquad
  \frac{\partial L}{\partial b} = \frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial b} = 2e \cdot 1 \cdot 1 = 4
  $$

### 为什么反向传播如此高效？
1. **中间梯度复用（反向模式自动微分，Reverse-mode AD）**：神经网络的特点是**“单一标量损失 $L$ 对海量输入参数 $\theta$”**。反向传播先算出一次公共上游梯度（如 $\frac{\partial L}{\partial \hat{y}}$），即可直接分发给 $w$ 和 $b$ 等所有前驱分支复用，避免对每个参数从头展开链式法则带来的巨量重复计算。
2. **多路径梯度累加原则**：若同一变量通过多条分支路径影响最终损失 $L$，反向传播汇合时必须将**各路径传回的梯度相加**（例如 $L = w^2 + 3w \Rightarrow \frac{dL}{dw} = 2w + 3$）。
3. **自动微分（Autograd）的本质**：框架既不做有限差分数值近似，也不展开庞大的符号表达式，而是记录基础张量算子的计算图，利用已知算子的局部导数与链式法则自动拼装梯度。

---

## 1.4 梯度下降：从梯度到参数更新

原文：[ch1.4-gradient-descent.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.4-gradient-descent.qmd)

### 为什么沿负梯度方向能降低 Loss？
最基础的参数更新规则为**梯度下降（Gradient Descent）**：

$$
\theta \leftarrow \theta - \eta \nabla_\theta L
$$

**一阶泰勒局部线性近似解释**：当参数微小变化 $\Delta\theta$ 足够小时：

$$
L(\theta + \Delta\theta) \approx L(\theta) + \nabla_\theta L^T \Delta\theta
$$

取更新步 $\Delta\theta = -\eta \nabla_\theta L$（其中学习率 $\eta > 0$），代入得：

$$
L(\theta - \eta \nabla_\theta L) \approx L(\theta) - \eta \nabla_\theta L^T \nabla_\theta L = L(\theta) - \eta \|\nabla_\theta L\|^2
$$

由于 $\|\nabla_\theta L\|^2 \ge 0$，只要步长 $\eta$ 足够小且当前梯度非零，就有 $L(\theta + \Delta\theta) \lesssim L(\theta)$。
- **核心直觉**：梯度指向局部上升最快的方向，负梯度指向局部下降最快的方向；梯度下降本质上是**“站在当前位置看脚下哪里最陡，向下迈一小步，再重新观察”**的纯局部策略。

### 学习率（Learning Rate）$\eta$：我们相信局部方向到多远？
以 $L(\theta) = \theta^2$ 为例，导数为 $2\theta$，一步更新后 $\theta_{t+1} = (1 - 2\eta)\theta_t$：

| 学习率取值 | 数学表现（以 $L(\theta)=\theta^2$ 为例） | 训练现象 |
| :--- | :--- | :--- |
| **过小**（如 $\eta = 10^{-6}$） | $1 - 2\eta \approx 1$，每步改动极微 | 收敛稳定但极其缓慢，需要海量迭代 |
| **适中**（$0 < \eta < 1$） | $\lvert 1 - 2\eta \rvert < 1$，$\theta_t \to 0$ | 稳定收敛至低损失区域 |
| **过大**（$\eta > 1$） | $\lvert 1 - 2\eta \rvert > 1$，$\lvert \theta_t \rvert$ 不断放大 | 局部线性近似失效，跨过谷底来回震荡甚至直接发散（Loss 爆炸） |

> [!WARNING]
> **高频易错点：Backward 和 Update 是两件独立的事！**
> 反向传播（Backward）**只负责算出梯度 $\nabla_\theta L$**（回答“应该怎么改”），**绝对不会自动修改参数值**；只有执行优化更新（Update）时参数才真正变化。对应 PyTorch 训练循环中的两行核心代码：
> ```python
> loss.backward()   # 1. Backward：沿计算图反向算出各参数的梯度
> optimizer.step()  # 2. Update：优化器根据梯度真正修改参数值
> ```

### 神经网络标准四步训练闭环
$$
\text{Forward} \rightarrow \text{Loss} \rightarrow \text{Backward} \rightarrow \text{Update}
$$
每次 Update 后参数变为 $\theta^{(t+1)}$，下一轮 Forward 的预测、Loss 与梯度均随之改变。注：实际使用 Mini-batch 和复杂优化器时，Loss 未必每一步都严格单调下降，常伴随局部波动，但整体趋势向低损失推进。

---

## 1.5 为什么神经网络能够被训练：高维空间中的优化直觉

原文：[ch1.5-why-neural-networks-can-be-trained.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.5-why-neural-networks-can-be-trained.qmd)

现代神经网络拥有百万至十亿级参数，损失函数 $L: \mathbb{R}^d \to \mathbb{R}$ 是极高维非凸函数。为什么仅靠局部梯度的算法没有轻易卡死在“局部小坑”里？本节从四个维度建立严谨直觉：

### 1. 高维 Loss Landscape 与临界点曲率（破除二维山谷错觉）
二维切片图容易让人误以为梯度为 0（$\nabla L(\theta) = 0$）就是掉进了局部极小值。在高维空间中，临界点的性质取决于二阶 Hessian 矩阵 $H = \nabla^2 L(\theta)$ 在各方向上的特征值（曲率）$\lambda_1, \dots, \lambda_d$：

| 临界点类型 | Hessian 特征值（局部曲率）典型情况 | 几何直觉 |
| :--- | :--- | :--- |
| **局部极小值** | 所有方向都向上弯（特征值全为正） | 往任何方向走 Loss 都会上升 |
| **局部极大值** | 所有方向都向下弯（特征值全为负） | 往任何方向走 Loss 都会下降 |
| **鞍点（Saddle Point）** | 部分方向向上弯，部分方向向下弯（有正有负） | 某些方向看似谷底，但换个方向仍可继续下降 |

在高维空间中，一个临界点必须在**全部 $d$ 个方向**上都向上弯才能成为严格的局部极小值；只要有一个方向曲率为负就仍可逃离。因此真正拖慢优化的往往不只是孤立的坏局部极小值，大量**鞍点与平坦区域**同样关键。*(严谨边界：这不等于“高维网络绝对不会遇到局部极小值”或“必能找到全局最优”。)*

### 2. 过参数化（Over-parameterization）与参数对称性
- **从唯一解到连续解集**：当参数自由度远大于约束条件时（类比 $\theta_1 + \theta_2 = 1$ 的解是一整条直线而非单个点），能良好拟合数据的低 Loss 参数配置非常丰富，甚至形成**连续的低损失区域**——优化器无需大海捞针找唯一解，只需进入其中任意一个好区域。
- **参数对称性**：交换同一隐藏层中两个神经元的顺序并同步交换相连权重，参数向量不同（$\theta_a \neq \theta_b$），但网络表示的函数完全相同（$f(x;\theta_a) = f(x;\theta_b)$）。训练目标是找到理想的函数行为，而非恢复唯一参数。

### 3. Mini-batch SGD 的随机抖动
实际训练计算的 Mini-batch 梯度是全量梯度的**带噪估计**：
$$
g_B = \nabla_\theta \frac{1}{|B|} \sum_{i \in B} L_i(\theta) \neq \nabla_\theta L(\theta)
$$
因此训练轨迹并非确定性小球平滑滚落，而是**“总体向下 + 持续随机抖动”**。这种随机波动在平坦区域或具有下降方向的鞍点附近有时能帮助参数脱离停滞（同样受学习率、Batch Size、初始化与结构影响，并非万能保证）。

### 4. 输入空间的流形假设（Manifold Hypothesis）
现实高维数据（如 $\mathbb{R}^{150528}$ 中的自然图像）并非随机噪声，而是受物理世界强约束，集中分布在**维度低得多的结构附近**。模型无需在整个高维空间处处学出映射，只需在真实数据分布区域附近建立有效边界，并通过逐层变换 $x \to h_1 \to h_2 \to \cdots \to h_L$ 重组表示。

> [!NOTE]
> **两组核心概念辨析**
> 1. **参数空间解结构 vs 数据空间流形假设**：前者说的是“**参数空间**中使 Loss 低的参数配置可能连成一片”；后者说的是“**输入空间**中真实有效数据集中在低维结构附近”。两者切勿混为一谈，且数据低维结构本身不能直接证明参数优化一定容易。
> 2. **可优化（Optimization）vs 可泛化（Generalization）**：能把训练集 Loss 降下来只是优化成功；过参数化网络足以死记训练集，却仍能在未见过的新数据上表现良好，这是**泛化问题**（由数据分布、网络归纳偏置、优化器隐式偏置、正则化等共同决定），也是现代深度学习理论的核心课题。

---

## 1.6 练习题核心考点回顾

原文：[ch1.6-exercises.qmd](https://github.com/datawhalechina/deep-learning-notes/blob/main/zh/ch1-introduction/ch1.6-exercises.qmd)

本节习题重点考察以下 4 个核心判断与手算能力：
1. **参数化函数与训练目标**：$\hat{y} = f(x; \theta)$ 中 $\theta$ 为模型**参数**，训练本质是调整 $\theta$ 使损失函数尽可能**减小**。
2. **反向传播与参数更新职责分离**：反向传播只计算梯度，参数更新才真正修改参数（切忌误选“反向传播会自动改参数”）。
3. **高维临界点判别**：$\nabla L(\theta) = 0$ 仅代表临界点，可能是局部极小值、局部极大值或鞍点，需结合 Hessian 局部曲率进一步判断。
4. **单步梯度下降手算验证**：

```python
theta, lr = 5.0, 0.1
loss1 = (theta - 3) ** 2        # 初始损失: (5 - 3)^2 = 4.0000
grad = 2 * (theta - 3)          # 当前梯度: 2 * (5 - 3) = +4.0 > 0（增大 theta 会增大 loss）
theta = theta - lr * grad       # 负梯度更新: 5.0 - 0.1 * 4.0 = 4.6000（向极小值点 3 靠近）
loss2 = (theta - 3) ** 2        # 更新后损失: (4.6 - 3)^2 = 2.5600 < 4.0000
```

---

## 本章小结

1. **模型视角**：神经网络本质上是多层次复合的**可学习参数化函数** $\hat{y} = f(x; \theta)$，通过调整参数将数据统计规律编码为函数行为。
2. **目标视角**：损失函数 $L(f(x; \theta), y)$ 将模型表现量化为标量误差，把“学习”转化为参数空间上的优化问题 $\min_\theta J(\theta)$。
3. **求导机制**：计算图将复杂网络拆解为基础算子；前向传播计算预测与损失并缓存中间状态，反向传播借助链式法则与公共上游梯度复用，高效求出所有参数的梯度 $\nabla_\theta L$。
4. **更新闭环**：梯度下降沿局部下降最快的负梯度方向更新参数 $\theta \leftarrow \theta - \eta \nabla_\theta L$，构成贯穿整个深度学习的 `Forward → Loss → Backward → Update` 四步循环。
5. **高维直觉**：网络可微、高维空间丰富的逃逸方向（鞍点而非全是坏局部极小值）、过参数化带来的海量可行解、Mini-batch SGD 的随机扰动以及真实数据的内在结构，共同使得高维非凸神经网络在实践中能够被成功训练。
