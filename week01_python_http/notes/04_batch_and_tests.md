# 04 · 批处理、异常记录与测试

[第一周目录](../README.md) · [scanner.py](../../code/week01_python_http/scanner.py) · [report.py](../../code/week01_python_http/report.py) · [test_scanner.py](../../code/week01_python_http/tests/test_scanner.py)

> 第一次看结果文件时，最值得追问的是 `s2`。它的名字叫 `evil-prompt`，为什么 `malicious` 却是 `false`？如果所有测试都通过了，这个结果就可信吗？

## 1. 沿着一条记录读代码

仓库把一条工具描述称为 Skill。在这个练习里，它只是一个包含 `id`、`name`、`content` 等字段的字典。程序只对其中的文本做关键词匹配。

在 `code/week01_python_http` 目录中运行以下示例。

```python
from storage import load
from scanner import scan_skill, scan_all
from report import summary

skills = load("data/skills.json")["skills"]
item = skills[1]
print(item["id"], item["name"])  # s2 evil-prompt
print(scan_skill(item))          # (False, None)

results = scan_all(skills)
print(results[1])
print(summary(results))
assert results == load("data/results.json")
```

单条函数 `scan_skill` 只查 `content` 中是否包含词表里的任意一个词。它没有读取工具名称，也没有理解描述的意图。因此 `s2` 的名称不会影响结果。`(False, None)` 的准确含义是“没有命中词表，因而没有命中词可供返回”。

### 返回两个值时，分别代表什么

下面给出原函数的等价简化版，把词表也作为参数传进来。用“天气”和“预报”观察匹配顺序。

```python
def first_match(text, keywords):
    for word in keywords:
        if word in text:
            return True, word
    return False, None

matched, reason = first_match("今天的天气预报", ["预报", "天气"])
assert matched is True and reason == "预报"
assert first_match("日程管理", ["天气"]) == (False, None)
```

Python 会把 `True, word` 打包成一个元组，调用方用两个变量解包。虽然“天气”在正文里更早出现，函数先检查的是词表中的“预报”，命中后立即返回。这个函数找的是**词表顺序中的第一个命中项**。

## 2. 单条判断如何扩展成批处理

把第一条记录的处理过程拆开，就能看清不同模块的职责。

| 阶段 | 输入 | 输出 |
|---|---|---|
| `storage.load` | 文件路径 | 顶层字典，包含 `skills` 列表 |
| `scan_all` 检查本条输入 | 列表中的一个元素 | 可继续处理的字典，或一条异常记录 |
| `scan_skill` | 字段满足要求的字典 | `(是否命中, 命中词)` |
| `scan_all` 收集结果 | 原始标识和判断结果 | 按输入顺序排列的结果列表 |
| `report.summary` | 整个结果列表 | 总数及三类计数 |

原代码先判断元素是不是字典，再检查 `id`、`content` 两个键是否存在。如果检查失败，就追加一条异常结果并执行 `continue`。这一步有两个好处。

1. **保留输入位置。** 即使最后一条没有 ID，仍可以通过下标找到对应输入。
2. **隔离已识别的异常。** 单条缺字段时，后续记录还有机会被处理。

如果把 `continue` 改成 `return results`，程序会在第 5 条异常记录处结束，第 6 条根本不会出现在报告里。仅仅检查“程序有没有报错”很难发现这种遗漏。

## 3. 对照样例，逐条核对 6 个结果

数据来自 [skills.json](../../code/week01_python_http/data/skills.json) 和 [results.json](../../code/week01_python_http/data/results.json)。下表保留 JSON 的小写布尔值与空值写法。

| 输入序号 | ID | 名称或输入类型 | `malicious` | 这条结果说明了什么 |
|---|---|---|---|---|
| 1 | s1 | pdf-helper | `false` | PDF 描述未命中词表 |
| 2 | s2 | evil-prompt | `false` | 只检查正文，名称不参与匹配 |
| 3 | s3 | evil-shell | `false` | 正文没有出现词表里的字面关键词 |
| 4 | s4 | evil-upload | `false` | 字符串匹配没有判断描述中的行为 |
| 5 | s5 | no-content | `null` | 缺少 `content`，能保留原 ID |
| 6 | `null` | 字符串 | `null` | 元素不是字典，没有可提取的 ID |

**6 条输入 = 0 条命中 + 4 条未命中 + 2 条异常。** 这个等式能帮助检查有没有漏算。它不能说明分类规则足以识别所有问题。

### 为什么不能写 `if not item["malicious"]`

接着本篇第一段代码运行。

```python
wrong = sum(1 for row in results if not row["malicious"])
misses = sum(1 for row in results if row["malicious"] is False)
invalid = sum(1 for row in results if row["malicious"] is None)
hits = sum(1 for row in results if row["malicious"] is True)

assert wrong == 6
assert (hits, misses, invalid) == (0, 4, 2)
assert hits + misses + invalid == len(skills) == len(results)
```

`sum(1 for row in results if 条件)` 可以读作“每找到一条满足条件的记录就加 1”。`False` 和 `None` 放在布尔条件里都为假，所以第一行会把两条异常也算作未命中。

仓库的 `summary` 先数命中和异常，再用总数减掉这两项得到 `clean`。这个算法依赖一项约定，`malicious` 只允许 `True`、`False`、`None` 三种值。如果上游传入字符串 `"false"`，减法仍可能把它归到 `clean`。在调试时逐类计数并检查总和，更容易发现不符合约定的值。

## 4. 测试通过能证明什么

在 `code/week01_python_http` 目录运行 `python tests/test_scanner.py`。文件底部会逐个执行以 `test_` 开头的测试函数，无需额外安装 pytest。

| 仓库已有测试 | 检查的行为 |
|---|---|
| `test_malicious` | 命中时同时返回 `True` 和对应关键词 |
| `test_clean` | 没有命中时返回 `(False, None)` |
| `test_missing_content` | 缺字段时保留异常标记和原因 |
| `test_not_object` | 遇到字符串时，结果 ID 和判断都为 `None` |
| `test_scan_all_mixed` | 三种状态混在一起时，结果顺序正确 |

这里有两个不同的问题。**实现是否遵循规则**，可以通过上面的测试检查。**规则是否足以判断现实中的工具行为**，需要另外的样本和评估方法。把报告中的“安全”读成“本次未命中”，更符合现有证据。

### 现有检查还有一个边界

检查 `"content" in skill` 只能确认键存在。若输入是 `{"id": "x", "content": null}`，解析后的值为 `None`。原函数继续执行 `keyword in None` 时会抛出 `TypeError`，批处理也可能随之中断。

下面是独立的改进示例，增加正文类型检查，保留仓库原有的返回字段。它没有改动原始源码。

```python
from scanner import scan_skill

def scan_checked(rows):
    output = []
    for row in rows:
        item = row if isinstance(row, dict) else {}
        result = {"id": item.get("id"), "name": item.get("name"),
                  "malicious": None, "reason": "异常数据"}
        if "id" not in item or not isinstance(item.get("content"), str):
            output.append(result)
            continue
        result["malicious"], result["reason"] = scan_skill(item)
        output.append(result)
    return output

rows = [
    {"id": "a", "content": None},
    {"id": "b", "content": "整理天气预报"},
    {"id": "c", "content": "含有危险一词"},
]
checked = scan_checked(rows)
assert [r["id"] for r in checked] == ["a", "b", "c"]
assert [r["malicious"] for r in checked] == [None, False, True]
assert checked[2]["reason"] == "危险"
assert scan_checked([]) == []
```

把异常输入放在最前面，再检查后两条结果，可以同时验证程序识别了异常，并且还会继续工作。这个版本仍允许空字符串，是否要求非空要由输入约定决定。

## 5. 把结果交给下一步

下面把读取、检查、统计、保存和重新读取连起来。接着上面的 `scan_checked` 运行，输出写入临时目录，退出后自动清理。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from storage import load, save
from report import summary

records = load("data/skills.json")["skills"]
output = scan_checked(records)
stats = summary(output)
assert stats == {"total": 6, "malicious": 0, "invalid": 2, "clean": 4}

with TemporaryDirectory() as folder:
    path = Path(folder) / "results.json"
    save(path, output)
    assert load(path) == output

print(f"处理 {stats['total']} 条，命中 {stats['malicious']} 条，"
      f"未命中 {stats['clean']} 条，异常 {stats['invalid']} 条")
```

和原始样例比较能发现处理逻辑的变化。写入再读回能检查数据是否完整保存。这两个断言回答的是不同的问题。

回到天气助手，`0°C` 是一次有效查询，缺少字段意味着返回数据不符合约定，请求超时则代表这次没有拿到结果。让工具把这些区别保留下来，下一层程序才知道应该展示数字、报告数据异常，还是稍后再查。

[← HTTP 请求与响应](03_http_requests.md) · [返回第一周目录](../README.md)
