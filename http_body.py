import requests

url = "https://httpbin.org/post"
# 创建请求头字典，设置 User-Agent 为 SecurityAgent/1.0。
headers = {
    "User-Agent": "SecurityAgent/1.0"
}
# 创建请求体字典。
data = {
    "name": "terminal_tool",
    "risk": "high",
    "malicious": True
}
try:
    response = requests.post(url, 
                         headers=headers,
                         json=data,
                         timeout=10)
    if response.status_code == 200:
        print(f"状态码: {response.status_code}")
        received_data = response.json()
        received_data = received_data.get("json", {})
        print("接收到的数据:", received_data)
        name = received_data["name"]
        risk = received_data["risk"]
        malicious = received_data["malicious"]
        print(f"name: {name}")
        print(f"risk: {risk}")
        print(f"malicious: {malicious}")
    else:
        print(f"请求失败，状态码: {response.status_code}")
except requests.RequestException as e:
    print(f"请求异常: {e}")


