# 01 · Python 数据处理与函数返回值

[第一周目录](../README.md) · 对照源码 [Path.py](../../code/week01_python_http/Path.py)

> 给定一组工具记录，查找 `id` 为 2 的那一条。如果没有找到，调用方怎么知道是“没找到”，还是函数只负责打印？

## 1. 先看数据，再写循环

下面是仓库查询练习中的数据。每条记录描述一个工具，`id` 是标识，`name` 是名称，`risk` 是样例中的分类标签。

```python
reports = [
    {"id": 1, "name": "weather_skill", "risk": "low"},
    {"id": 2, "name": "file_reader", "risk": "high"},
    {"id": 3, "name": "browser_skill", "risk": "low"},
]

print(type(reports).__name__)     # list
print(type(reports[0]).__name__)  # dict
print(reports[0]["name"])         # weather_skill
```

读 `reports[0]["name"]` 时，先从列表中取出第一个字典，再用键 `"name"` 取值。每加一层括号，都要知道上一层返回了什么。

| 表达式 | 结果 | 容易混淆的地方 |
|---|---|---|
| `reports[1]` | 第 2 条记录 | 下标从 0 开始 |
| `reports[:2]` | 包含前两条记录的新列表 | 切片右端点不包含在内 |
| `reports[-1]["id"]` | `3` | 最后一条记录的 ID 未必最大 |
| `[r["name"] for r in reports if r["risk"] == "low"]` | `["weather_skill", "browser_skill"]` | 先筛选，再提取名称 |

**下标描述当前位置，ID 标识一条记录。** 假如删掉第一条数据，`file_reader` 会移到下标 0，它的 ID 仍然是 2。按 ID 查找时直接写 `reports[report_id - 1]`，实际上假设了记录连续且有序。

## 2. 查找函数为什么会提前结束

为了方便测试，下面把仓库函数用到的全局列表改成参数。接着上一段运行即可。

```python
def get_report(records, report_id):
    for report in records:
        if report["id"] == report_id:
            return report
    return None

result = get_report(reports, 2)
print(result["name"])                    # file_reader
assert get_report(reports, 99) is None
assert get_report([], 2) is None
```

查询 `2` 时，执行过程如下。

| 当前记录 | 比较结果 | 下一步 |
|---|---|---|
| `weather_skill` | `1 == 2` 为假 | 继续循环 |
| `file_reader` | `2 == 2` 为真 | 返回当前字典，函数立刻结束 |
| `browser_skill` | 没有执行 | 已经找到第一条匹配记录 |

这里有两种不同的判断。看到一条符合条件的记录，就足够说“找到了”。只有所有记录都检查完，才有依据说“没找到”。

下面是一个故意写错的版本。

```python
def find_too_early(records, report_id):
    for report in records:
        if report["id"] == report_id:
            return report
        return None  # 还在循环内部，第一条不匹配就结束

assert find_too_early(reports, 2) is None  # 复现错误
```

只拿 `id=1` 测试，两种写法都会通过。**把目标放到第二个位置**，才能暴露提前返回的问题。若允许重复 ID，当前正确版本也只会返回第一条。需要全部匹配时，可以用列表推导式收集，查不到时得到空列表。

## 3. 打印给人看，返回值给程序用

```python
def show_name(report):
    print(report["name"])

value = show_name(reports[0])  # 终端显示 weather_skill
print(value)                   # None
```

`print` 把内容写到终端。函数执行到末尾没有显式 `return`，Python 就返回 `None`。如果下一步要把工具名称写进文件，应该返回名称，或像 `get_report` 一样返回整条记录，由调用方决定展示和保存哪些字段。

| 语句 | 影响范围 | 在本周练习中的用途 |
|---|---|---|
| `continue` | 跳过本轮剩余语句 | 记录坏数据后处理下一条 |
| `break` | 结束当前这一层循环 | 已找到目标，还要在循环外做收尾 |
| `return` | 结束当前函数 | 立即把查询结果交给调用方 |

## 4. 缺字段和有效的 0 要分开处理

把同样的取值方式用到天气工具。假设接口返回了下面这条记录。

```python
weather = {"city": "重庆", "temp_c": 0, "note": None}

print(weather["city"])                 # 重庆
print(weather.get("wind", "未提供"))    # 未提供
print(weather.get("note", "未提供"))    # None
print(weather.get("temp_c") or "未知")  # 未知，丢掉了有效的 0

temp = weather.get("temp_c")
print("未知" if temp is None else f"{temp}°C")  # 0°C
```

- `d[key]` 适合已经确认存在的键。键缺失时会抛出 `KeyError`，便于发现数据问题。
- `d.get(key, default)` 只在键缺失时使用默认值。键存在且值为 `None` 时，仍会得到 `None`。
- `if not value` 会把 `0`、`False`、空字符串、空列表和 `None` 都归到同一分支。如果它们含义不同，就要明确比较。
- 要进一步区分“没有这个键”和“键存在但值为空”，先写 `"temp_c" in weather`。

这个区别会在第 4 篇再次出现。`False` 表示执行过检查，`None` 表示没有产生有效判断。

## 5. 为什么修改副本也会影响原数据

```python
from copy import deepcopy

original = [{"name": "weather", "tags": ["daily"]}]
copied = original[:]
copied.append({"name": "calendar", "tags": []})
assert len(original) == 1

copied[0]["tags"].append("local")
assert original[0]["tags"] == ["daily", "local"]

independent = deepcopy(original)
independent[0]["tags"].append("test")
assert "test" not in original[0]["tags"]
```

切片创建了新列表，两个列表的第一个元素仍指向同一个字典。对副本追加一条记录，只改变副本的长度。沿着第一条记录找到 `tags` 并追加标签，两个列表都能看到变化。

如果只打算生成一份精简报告，可以直接构造需要的字段，避免修改原记录，也无需复制整份嵌套数据。

```python
brief = [{"id": r["id"], "name": r["name"]} for r in reports]
assert "risk" in reports[0] and "risk" not in brief[0]
```

下一步把列表从代码移到文件里。读取后先看最外层类型，再决定是按键取值还是直接遍历。

[下一篇 · JSON 与文件读写 →](02_json_files.md)
