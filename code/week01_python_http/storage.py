"""storage.py —— JSON 读写。"""
import json


def load(path):
    """读取 JSON 文件。"""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save(path, data):
    """写入 JSON 文件（中文不转义）。"""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
