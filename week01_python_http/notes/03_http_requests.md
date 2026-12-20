# 03 · 用 Requests 发送 HTTP 请求

[第一周目录](../README.md) · 对照源码 [http_status.py](../../code/week01_python_http/http_status.py) · [http_body.py](../../code/week01_python_http/http_body.py)

> 天气接口返回了 `200 OK`，但响应体是一个 HTML 页面。程序应该把这次查询标记为成功吗？

HTTP 状态码可以告诉我们服务器如何处理请求。天气工具还要确认响应能解析成 JSON、字段符合约定、温度确实可用。下面先用 httpbin 观察真实请求，再用一个离线例子把几类失败分开。

## 1. 把一次请求拆开看

在 `code/week01_python_http` 目录中使用当前 Python 环境安装依赖并运行仓库脚本。两份脚本会访问公开的 httpbin 服务，示例只使用虚构数据。

```sh
python -m pip install requests
python http_status.py
python http_body.py
```

| 部分 | 例子 | 它描述什么 |
|---|---|---|
| 方法 | `GET`、`POST` | 希望对资源执行的操作 |
| URL | `https://httpbin.org/get` | 请求发往哪项服务、哪个路径 |
| 查询参数 | `?city=Chongqing&days=2` | 此次查询附带的条件 |
| 请求头 | `Accept: application/json` | 客户端希望接收的格式等信息 |
| 请求体 | `{"city": "重庆"}` | 提交给服务器处理的数据 |
| 响应状态码 | `200`、`404`、`500` | 服务器报告的处理结果 |
| 响应头 | `Content-Type: application/json` | 服务器声明的响应内容类型 |
| 响应体 | JSON、文本或其他内容 | 程序实际要处理的数据 |

httpbin 是回显服务，会把它收到的部分内容放进响应体。下文的 `args`、`headers` 和 `json` 都是它约定的响应字段。换成别的 API，要按那个接口的响应结构取值。

## 2. GET 查询与请求头

仓库脚本使用 `/headers` 查看请求头。这里换成 `/get`，便于同时查看查询参数和请求头。

```python
import requests

headers = {
    "User-Agent": "StudyAgent/1.0",
    "Accept": "application/json",
    "X-Agent-Name": "WeatherAssistant",
}
response = requests.get(
    "https://httpbin.org/get",
    params={"city": "Chongqing", "days": 2},
    headers=headers,
    timeout=10,
)
response.raise_for_status()
body = response.json()

print(response.url)
print(body["args"])                          # 通常为 {'city': 'Chongqing', 'days': '2'}
print(body["headers"].get("X-Agent-Name"))
print(response.headers.get("Content-Type"))
```

`params=` 负责把查询参数编码进 URL。传入的 `days` 在 Python 中是整数，回显里的 `"2"` 却是字符串，因为它来自 URL 查询文本。服务端要做数值计算时，需要解析和校验。

最容易混淆的是最后两行。`body["headers"]` 是 httpbin 在响应体中写下的**它收到的请求头**，中间代理可能调整这些值。`response.headers` 才是**服务器发回的响应头**。这也是为什么仓库脚本中的请求头与回显数据最好使用两个变量名。

## 3. POST 提交 JSON

下面沿用仓库 POST 练习的三个字段，把示例换成天气工具。

```python
import requests

payload = {"name": "weather_tool", "risk": "low", "malicious": False}
response = requests.post("https://httpbin.org/post", json=payload, timeout=10)
response.raise_for_status()

body = response.json()
received = body["json"]
print(received["name"])              # weather_tool
assert received["malicious"] is False
```

这里有三处长得很像的 `json`。

| 写法 | 谁在处理 | 作用 |
|---|---|---|
| `json=payload` | Requests 发送请求 | 把字典编码成 JSON 请求体并设置相应内容类型 |
| `response.json()` | Requests 读取响应 | 尝试把响应体解析成 Python 对象 |
| `body["json"]` | 自己的代码 | 读取 httpbin 回显的请求体字段 |

接口要求表单时常用 `data=字典`，要求 JSON 时用 `json=字典`。两者都能接收 Python 字典，线上传输格式不同。也不要把 `json.dumps(payload)` 的结果再传给 `json=`，否则服务器可能解析出一个字符串。

## 4. 什么时候才算拿到了可用结果

| 看到的现象 | 可以确认什么 | 调用方该做什么 |
|---|---|---|
| `Timeout` | 在设定的等待条件内没有完成请求 | 记录超时，保留未知状态 |
| `404` | 服务器报告目标资源未找到 | 核对路径和资源标识 |
| `500` | 服务端报告内部错误 | 记录状态，按操作性质决定是否重试 |
| `200`，响应为 HTML | HTTP 请求成功，内容不符合 JSON 约定 | 标记解析失败 |
| `200`，内容为 `{}` | JSON 有效，但缺少目标字段 | 标记数据结构异常 |
| `200`，内容为 `{"temp_c": 0}` | 得到有效的数值 | 原样保留 0°C |

`raise_for_status()` 会对 4xx 和 5xx 抛出 `HTTPError`。如果接口只接受特定成功状态，还要显式检查。例如 `204 No Content` 可以是成功响应，却没有可供解析的 JSON 正文。

`timeout=10` 也不能理解成整个任务保证在 10 秒内结束。连接和读取都有等待限制，读取超时关注底层连接等待数据的时间。可以用 `timeout=(3, 10)` 分别设置连接和读取超时。提交订单之类的请求超时后，服务器可能已经完成操作，直接重发可能造成重复提交。

## 5. 把失败原因作为返回值交给调用方

下面是补充练习。约定天气接口只接受 `200`，正文应是包含数值字段 `temp_c` 的对象。`get` 默认使用真正的 `requests.get`，也可以替换成测试函数。这种把外部依赖作为参数传入的做法叫**依赖注入**。

```python
import requests

def fetch_temperature(url, get=requests.get):
    try:
        response = get(url, timeout=(3, 10))
    except requests.Timeout:
        return {"ok": False, "temp_c": None, "error": "timeout"}
    except requests.RequestException:
        return {"ok": False, "temp_c": None, "error": "request_error"}

    if response.status_code != 200:
        return {"ok": False, "temp_c": None, "error": f"http_{response.status_code}"}

    try:
        body = response.json()
    except requests.exceptions.JSONDecodeError:
        return {"ok": False, "temp_c": None, "error": "invalid_json"}

    temp = body.get("temp_c") if isinstance(body, dict) else None
    if type(temp) not in (int, float):
        return {"ok": False, "temp_c": None, "error": "invalid_data"}
    return {"ok": True, "temp_c": temp, "error": None}
```

`Timeout` 属于 `RequestException` 的子类，先捕获范围更小的异常才能保留具体原因。这里特意用 `type(temp)` 检查两种数值类型，因为 Python 中 `isinstance(True, int)` 也会返回 `True`，而布尔值不能当作气温。

## 6. 离线复现超时、错误状态和坏数据

把下段接在函数后运行。`Mock` 替代发请求的函数，`requests.Response` 仍然负责真正的 JSON 解析。这个测试不会访问网络。

```python
from unittest.mock import Mock

def fake_get(status, text):
    response = requests.Response()
    response.status_code = status
    response.encoding = "utf-8"
    response._content = text.encode("utf-8")  # 只在测试中构造响应内容
    return Mock(return_value=response)

url = "https://example.invalid/weather"
zero = fetch_temperature(url, get=fake_get(200, '{"temp_c": 0}'))
assert zero == {"ok": True, "temp_c": 0, "error": None}

cases = [
    (Mock(side_effect=requests.Timeout()), "timeout"),
    (Mock(side_effect=requests.ConnectionError()), "request_error"),
    (fake_get(404, "{}"), "http_404"),
    (fake_get(500, "<html>error</html>"), "http_500"),
    (fake_get(200, "<html>error</html>"), "invalid_json"),
    (fake_get(200, "{}"), "invalid_data"),
    (fake_get(200, '{"temp_c": false}'), "invalid_data"),
]
for get, expected in cases:
    result = fetch_temperature(url, get=get)
    assert result == {"ok": False, "temp_c": None, "error": expected}

print("8 个场景全部通过")
```

最值得对照的是两次相同的 HTML 正文。状态码为 500 时先报告服务端错误。状态码为 200 时继续解析，才发现正文格式不符。**先判断哪一步失败，决定了最终保留下来的错误信息。**

Agent 调用这个工具时，只有 `ok` 为真才能把 `temp_c` 写进回答。超时就说明“本次没有查到实时气温”，不能拿默认值 0 来补空缺。

[← JSON 与文件读写](02_json_files.md) · [下一篇 · 批处理与测试 →](04_batch_and_tests.md)
