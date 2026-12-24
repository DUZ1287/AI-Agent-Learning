# AI-Agent-Learning

用 9 周时间从 Python 和 HTTP 学起，逐步开发 **AgentRadar**。这个技术研究助手的目标是自主获取资料、调用工具、分析信息并生成研究报告。

**当前进度** · [第 3 周 · 大语言模型基础与 Agent 开发实践](./week03_llm_agent/day01_1.1_llm_basics.md)

## 9 周学习计划

| 周次 | 学习重点 | 实践目标 | 进度 |
| --- | --- | --- | --- |
| [第 1 周](./week01_python_http/) | Python、HTTP、Git | 编写数据获取与处理程序，为批处理逻辑编写测试 | 主要练习已完成 |
| [第 2 周](./week02_fastapi_database/) | FastAPI、数据库、后端基础 | 用 API 接收并校验数据，练习数据库读写 | 暂缓，第 6 周补学 |
| [第 3 周](./week03_llm_agent/) | LLM、Function Calling、Agent Loop、Agent Harness | 用 Python 手写能连续调用工具并按条件停止的 Agent | 进行中 |
| 第 4 周 | Pi 核心源码、LangGraph、状态管理 | 保存执行状态，让工作流中断后可以恢复 | 待开始 |
| 第 5 周 | Tools、MCP、Skills | 搭建可扩展的工具系统，接入新工具 | 待开始 |
| 第 6 周 | 上下文工程、记忆系统、后端补课 | 支持多轮对话和长期任务，补齐后端基础 | 待开始 |
| 第 7 周 | RAG、Embedding、混合检索、Rerank | 建立个人技术知识库，检索并引用原文 | 待开始 |
| 第 8 周 | Multi-Agent、异步、缓存、任务调度 | 让多个 Agent 协作完成自动化研究任务 | 待开始 |
| 第 9 周 | 系统评估、性能优化、部署、面试准备 | 部署完整的 AgentRadar，演示项目并复盘评测结果 | 待开始 |

## 笔记与代码

根目录下的 `weekXX_*` 文件夹只存放学习笔记。练习源码、样例数据和测试统一放在 [`code/`](./code/) 下，按周分组。

| 每周知识点 | 笔记与配套资料 |
| --- | --- |
| [第 1 周 · Python 与 HTTP](./week01_python_http/) | [源码](./code/week01_python_http/) · [样例数据](./code/week01_python_http/data/) · [测试](./code/week01_python_http/tests/test_scanner.py) |
| [第 2 周 · FastAPI 与数据库](./week02_fastapi_database/) | 暂无配套笔记 |
| [第 3 周 · 大语言模型与 Agent 核心原理](./week03_llm_agent/) | [1.1 大语言模型基础与 Agent 开发实践](./week03_llm_agent/day01_1.1_llm_basics.md) |

在仓库根目录运行第 1 周的测试

```sh
python code/week01_python_http/tests/test_scanner.py
```

## 深度学习笔记

基于 Datawhale [deep-learning-notes](https://github.com/datawhalechina/deep-learning-notes/tree/main/zh) 整理的核心学习笔记（详见 [`deep_learning_notes/`](./deep_learning_notes/)）：

- [Chapter 1 · 深度学习简介](./deep_learning_notes/ch01_introduction.md)：参数化函数视角、损失函数、计算图与正反向传播、梯度下降及高维空间优化直觉。
- [Chapter 2 · PyTorch 入门](./deep_learning_notes/ch02_pytorch_introduction.md)：动态图与自动微分（VJP/JVP）、梯度模式控制、`Dataset`/`DataLoader` 数据管道、`nn.Module` 状态管理、优化器、标准训练循环与 Checkpoint 断点续训。
- [Chapter 3 · 多层感知机（MLP）](./deep_learning_notes/ch03_multi_layer_perceptron.md)：从线性分类器到隐藏层、雅可比矩阵与 VJP、激活函数（Sigmoid/Tanh/ReLU）、Softmax 与交叉熵联合反向传播、线性层梯度推导、NumPy 从零训练 MNIST、数值梯度检查与 PyTorch `nn.Module` 对照实现。
- [Chapter 4 · 优化算法与学习率调度](./deep_learning_notes/ch04_optimization_algorithms.md)：从梯度下降到 Mini-batch SGD、Momentum 与 Nesterov、Adagrad/RMSprop/Adadelta、Adam 与偏差修正、AdamW 解耦权重衰减、Muon 矩阵正交化更新、17 种优化器选型地图与学习率调度器（Warmup/Cosine/OneCycle 等）。
