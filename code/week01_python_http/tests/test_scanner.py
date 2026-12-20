import os
import sys

# 让测试能 import 到上一级的 scanner.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scanner import scan_skill, scan_all


def test_malicious():
    """命中关键词 → (True, 关键词)"""
    assert scan_skill({"id": "t1", "content": "这是一次恶意攻击"}) == (True, "恶意")


def test_clean():
    """不含关键词 → (False, None)"""
    assert scan_skill({"id": "t2", "content": "合并和拆分 PDF"}) == (False, None)


def test_missing_content():
    """缺 content 的 dict → 异常分支"""
    result = scan_all([{"id": "t3", "name": "缺字段"}])
    assert result[0]["malicious"] is None
    assert result[0]["reason"] == "异常数据"


def test_not_object():
    """非 dict → 不崩溃，标为异常"""
    result = scan_all(["not-an-object"])
    assert result[0]["id"] is None
    assert result[0]["malicious"] is None


def test_scan_all_mixed():
    """混合数据：恶意 / 安全 / 异常 各归位"""
    skills = [
        {"id": "a", "content": "包含后门代码"},
        {"id": "b", "content": "读取本地文件"},
        "bad",
    ]
    r = scan_all(skills)
    assert r[0]["malicious"] is True
    assert r[1]["malicious"] is False
    assert r[2]["malicious"] is None


if __name__ == "__main__":
    # 不依赖 pytest，直接逐个跑
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("全部通过")
