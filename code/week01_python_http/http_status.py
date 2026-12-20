import requests

url = "https://httpbin.org/headers"

headers = {
    "User-Agent": "SecurityAgent/1.0",
    "Accept": "application/json",
    "X-Agent-Name": "AI_Security_Assistant"
}

try:
    response = requests.get(
        url, 
        timeout=10,
        headers=headers)
    status = response.status_code
    if status == 200:
        print(f"{status}:请求成功")
        data = response.json()
        headers = data.get("headers", {})
        user_agent = headers.get("User-Agent", "Not Found")
        x_agent_name = headers.get("X-Agent-Name", "Not Found")
        print(f"User-Agent: {user_agent}")
        print(f"X-Agent-Name: {x_agent_name}")
    else:
        print(f"{status}:请求失败")
except requests.RequestException as e:
        print(f"Error fetching URL: {e}")