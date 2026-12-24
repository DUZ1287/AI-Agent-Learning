# 深度学习笔记（Deep Learning Notes）

本目录收录基于 Datawhale 开源教程 [deep-learning-notes（中文版）](https://github.com/datawhalechina/deep-learning-notes/tree/main/zh) 提炼整理的结构化学习笔记，包含核心概念、数学推导、API 选型对比与高频易错点辨析。

## 章节目录

- [Chapter 1: 深度学习简介](./ch01_introduction.md)
  - 1.1 神经网络：一个可学习的函数
  - 1.2 损失函数：模型如何知道自己错了多少
  - 1.3 前向传播、反向传播与计算图
  - 1.4 梯度下降：从梯度到参数更新
  - 1.5 为什么神经网络能够被训练：高维空间中的优化直觉
  - 1.6 练习题核心考点回顾
- [Chapter 2: PyTorch 入门](./ch02_pytorch_introduction.md)
  - 2.1 PyTorch 中的自动微分：从前向计算到反向传播
  - 2.2 PyTorch 中的梯度模式：控制计算图的记录
  - 2.3 PyTorch 中的数据加载：`Dataset`、`DataLoader` 与批处理
  - 2.4 PyTorch 中的 `nn.Module`：组织模型、参数与状态
  - 2.5 PyTorch 中的优化器：从手动更新到参数组与状态管理
  - 2.6 PyTorch 中的训练循环：把数据、模型和优化器连接起来
  - 2.7 PyTorch 中的 Checkpoint：中断训练后如何继续
  - 2.8 练习题核心考点回顾
- [Chapter 3: 多层感知机（MLP）](./ch03_multi_layer_perceptron.md)
  - 3.1 从线性分类器到 MLP：为什么需要隐藏层
  - 3.2 激活函数：给神经网络加入非线性
  - 3.3 Softmax 与 Cross Entropy：从 logits 到分类损失
  - 3.4 线性层的前向传播与反向传播
  - 3.5 用 NumPy 搭建完整 MLP
  - 3.6 用 NumPy 在 MNIST 上训练 MLP
  - 3.7 反向传播检查：用数值梯度验证手写 backward
  - 3.8 用 PyTorch `nn.Module` 重新实现 MLP
  - 3.9 练习题与核心解析
- [Chapter 4: 优化算法与学习率调度](./ch04_optimization_algorithms.md)
  - 4.1 从梯度下降到 SGD
  - 4.2 Momentum 与 Nesterov Momentum
  - 4.3 Adagrad：自适应学习率的起点
  - 4.4 RMSprop 与 Adadelta：修正学习率衰减
  - 4.5 Adam：Momentum 与 RMSprop 的结合
  - 4.6 AdamW：解耦权重衰减
  - 4.7 Muon：矩阵参数的正交化更新
  - 4.8 优化器地图：不同优化算法该在什么时候使用
  - 4.9 学习率调度器：让学习率随训练过程变化
  - 4.10 练习题与核心解析
