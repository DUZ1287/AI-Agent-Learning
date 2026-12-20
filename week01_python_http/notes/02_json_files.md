# 02 · JSON 与文件读写

[第一周目录](../README.md) · 对照源码 [storage.py](../../code/week01_python_http/storage.py) · [输入样例](../../code/week01_python_http/data/skills.json) · [输出样例](../../code/week01_python_http/data/results.json)

> 从文件读取了一组工具，执行 `for skill in data`，结果只打印出一个单词 `skills`。明明文件里有 6 条记录，其余的去哪了？

## 1. 先找到真正要遍历的那一层

仓库的输入文件最外层是一个对象。为了看清括号，下面只保留第一条记录的部分字段。

```json
{
  "skills": [
    {
      "id": "s1",
      "name": "pdf-helper",
      "content": "读取本地 PDF 文件，按页码拆分后输出到指定目录。"
    }
  ]
}
```

在 `code/week01_python_http` 目录运行以下示例，使用仓库里的完整数据。示例只把 `content` 当作普通文本来读。

```python
from storage import load

data = load("data/skills.json")
print(type(data).__name__)          # dict
print(list(data))                   # ['skills']

skills = data["skills"]
print(type(skills).__name__)        # list
print(len(skills))                  # 6
print(skills[0]["name"])            # pdf-helper
print(type(skills[-1]).__name__)    # str

results = load("data/results.json")
print(type(results).__name__)       # list
print(results[0]["malicious"])      # False
```

遍历字典默认得到键。输入文件的顶层只有一个键 `skills`，所以 `for skill in data` 只执行了一次。取出 `data["skills"]` 之后才拿到了 6 个元素。最后一个元素是字符串，直接对每个元素做 `skill["name"]` 仍然会出错。

输出文件则以 `[` 开头，解析后已经是列表。对它再写一遍 `results["skills"]` 会触发 `TypeError`。**同样的扩展名只说明文件采用相同格式，具体层级由数据本身决定。**

## 2. JSON 文本怎样变成 Python 对象

| JSON | Python | 示例 |
|---|---|---|
| 对象 | `dict` | `{"name": "weather"}` |
| 数组 | `list` | `[1, 2, 3]` |
| 字符串 | `str` | `"2"` |
| 数字 | `int` 或 `float` | `2`、`2.5` |
| `true` / `false` | `True` / `False` | 是否命中规则 |
| `null` | `None` | 暂时没有结论 |

```python
import json

raw = '{"name": "天气", "enabled": false, "reason": null}'
record = json.loads(raw)

assert isinstance(raw, str)
assert isinstance(record, dict)
assert record["enabled"] is False
assert record["reason"] is None

text = json.dumps(record, ensure_ascii=False)
print(text)  # {"name": "天气", "enabled": false, "reason": null}
```

`raw` 看起来像字典，实际仍是字符串。`json.loads` 把文本解析成可按字段访问的对象。反方向的 `json.dumps` 把对象序列化成文本，便于保存或传输。

### 四个函数如何选

| 数据流向 | 调用方式 | 得到什么 |
|---|---|---|
| 文件 → Python | `json.load(file)` | 解析后的对象 |
| 文本 → Python | `json.loads(text)` | 解析后的对象 |
| Python → 文件 | `json.dump(data, file)` | 写入文件，返回 `None` |
| Python → 文本 | `json.dumps(data)` | JSON 字符串 |

一个常见错误是先 `dumps`，再把结果交给 `dump`。这样文件里保存的是一段带转义符的字符串。下次 `load` 只解开一层，得到的还是字符串。把字典直接交给 `dump` 即可。

## 3. 文件读写中的三个独立问题

仓库的 `storage.py` 把读写分别封装为 `load(path)` 和 `save(path, data)`。下面用 `pathlib.Path` 写一个扩展示例，让保存函数也能创建缺失的父目录。代码使用临时目录，不会覆盖仓库样例。

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)

def save_json(path, data):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

with TemporaryDirectory() as folder:
    target = Path(folder) / "output" / "results.json"
    rows = [{"id": "s1", "name": "天气", "reason": None}]
    save_json(target, rows)
    assert load_json(str(target)) == rows
    print(target.read_text(encoding="utf-8"))
```

**路径指向哪里？** `Path("data/skills.json")` 从进程当前工作目录开始解析。在仓库根目录和第一周代码目录执行同一段代码，可能指向两个不同的位置。遇到找不到文件，先打印 `Path.cwd()` 和目标的 `resolve()`。在脚本里要固定从脚本所在目录出发，可用 `Path(__file__).resolve().parent`。交互式终端通常没有 `__file__`。

**中文怎样保存？** `encoding="utf-8"` 决定文件里的字节如何与文本转换。`ensure_ascii=False` 让中文直接显示。`indent=2` 控制缩进。后两项主要影响可读性，不会把字符串 `"2"` 变成数字 `2`。

**什么时候关闭文件？** `with` 代码块结束时会关闭文件，即使中间发生异常。`"w"` 模式打开已有文件时会先清空原内容，所以示例在临时目录里验证写入。仓库现有的 `save` 要求父目录已经存在。

## 4. 文件能打开，数据也可能不合要求

按失败位置分开处理，排错时就知道下一步该看什么。

| 现象 | 失败位置 | 首先检查 |
|---|---|---|
| `FileNotFoundError` | 打开文件 | 工作目录、文件名和父目录 |
| `UnicodeDecodeError` | 字节转文本 | 实际保存编码 |
| `json.JSONDecodeError` | 文本转对象 | 引号、尾逗号和报错行列 |
| `KeyError: 'skills'` | 从字典取值 | 顶层字段名 |
| `TypeError` | 索引或迭代 | 当前对象是否真是预期的列表或字典 |

批处理前可以先验证整份文件的结构，把单条记录的问题留给下一步。

```python
def extract_skills(payload):
    if not isinstance(payload, dict):
        raise ValueError("输入文件顶层应为对象")
    if not isinstance(payload.get("skills"), list):
        raise ValueError("skills 字段缺失或类型不是列表")
    return payload["skills"]

assert extract_skills({"skills": []}) == []
```

`{"skills": []}` 表示文件明确提供了一个空列表。`{}` 则意味着上游连约定的字段都没有提供。用 `payload.get("skills", [])` 会让两者看起来一样，排查时容易误以为这次确实没有任务。

本篇从文件取得 JSON。下一篇把来源换成网络，解析完成后仍要检查对象的层级和字段。

[← Python 数据处理](01_python_basics.md) · [下一篇 · HTTP 请求与响应 →](03_http_requests.md)
