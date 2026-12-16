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
