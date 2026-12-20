# 第一周 · Python 与 HTTP

**AI Agent 开发学习笔记 · 第 1 周 / 共 9 周**

如果一个工具返回 `False`，调用方能直接告诉用户“没问题”吗？

这周的样例里，一共有 6 条工具描述。程序检查后，4 条没有命中关键词，2 条无法判断。即使所有测试都通过了，也不能把这批结果概括成“4 条安全”。要解释原因，得先弄清数据是什么形状、函数返回了什么，以及程序到底验证了什么。

## 阅读顺序

| 笔记 | 从一个具体问题开始 | 对照源码 |
|---|---|---|
| [01 · Python 数据处理](notes/01_python_basics.md) | 查找第 2 条记录时，为什么只看了第 1 条就返回了？ | [Path.py](../code/week01_python_http/Path.py) |
| [02 · JSON 与文件读写](notes/02_json_files.md) | 同一个循环，为什么有时拿到字典，有时拿到字符串？ | [storage.py](../code/week01_python_http/storage.py) · [输入样例](../code/week01_python_http/data/skills.json) |
| [03 · HTTP 请求与响应](notes/03_http_requests.md) | 服务器返回 200，为什么程序仍可能拿不到数据？ | [http_status.py](../code/week01_python_http/http_status.py) · [http_body.py](../code/week01_python_http/http_body.py) |
| [04 · 批处理与测试](notes/04_batch_and_tests.md) | 如何让单条异常可追踪，并验证 6 条输入各自的去向？ | [scanner.py](../code/week01_python_http/scanner.py) · [report.py](../code/week01_python_http/report.py) · [测试](../code/week01_python_http/tests/test_scanner.py) |

第 1、2、4 篇可以离线复现。第 3 篇使用 httpbin 观察 HTTP 请求，文末也提供了不联网的测试方法。各篇中的简化示例和改进建议会单独标明。

## 先跑一次

[打开第一周代码目录](../code/week01_python_http/)

在仓库根目录打开终端。以下命令按 Python 3.10 或更高版本编写。

```sh
cd code/week01_python_http
python Path.py
python tests/test_scanner.py
```

第一条 Python 命令会打印一条记录和一个 `None`。第二条会依次执行 5 个测试，全部成功时最后一行是“全部通过”。

保持在代码目录 `code/week01_python_http`，运行下面这条命令即可查看样例统计。它只读取数据，不会改写已有的 [结果文件](../code/week01_python_http/data/results.json)。

```sh
python -c "from storage import load; from scanner import scan_all; from report import summary; print(summary(scan_all(load('data/skills.json')['skills'])))"
```

```text
{'total': 6, 'malicious': 0, 'invalid': 2, 'clean': 4}
```

这里的 `malicious` 和 `clean` 沿用源码的字段名，分别表示命中和未命中词表。`invalid` 表示程序识别出的异常输入。第 4 篇会逐条核对结果，并解释这个分类的局限。

## 这周与 Agent 开发的关系

调用天气查询工具时，用户只关心“重庆今天冷不冷”。开发者还要区分 **气温为 0°C、没有气温字段、请求超时** 三种情况。这些结果会让助手给出完全不同的回答。

这一周先用普通 Python 函数练习这些判断。下一步用 FastAPI 把函数开放成接口时，可以继续沿用同一套输入检查、返回值和测试思路。
