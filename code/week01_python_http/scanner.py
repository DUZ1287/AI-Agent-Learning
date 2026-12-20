
keywords = ["恶意", "危险", "敏感", "攻击", "病毒", "木马", "钓鱼", "诈骗", "勒索", "间谍", "后门", "漏洞", "黑客", "入侵", "破坏"]
"""返回 (是否恶意, 命中关键词)；未命中返回 (False, None)。"""
def scan_skill(skill):
    """扫描单个 Skill 的 content，判断是否存在恶意关键词。"""
    for keyword in keywords:
        if keyword in skill["content"]:
            return True, keyword
    return False, None  
"""逐条扫描；不是对象或缺 id / content 的记录标记为异常。"""
def scan_all(skills):
    results = []
    for skill in skills:
        if not isinstance(skill, dict) or "id" not in skill or "content" not in skill:
            results.append({"id": skill.get("id") if isinstance(skill, dict) else None,
                            "name": skill.get("name") if isinstance(skill, dict) else None,
                            "malicious": None,
                            "reason": "异常数据"})
            continue
        malicious, reason = scan_skill(skill)
        results.append({"id": skill["id"], 
                        "name": skill.get("name"), 
                        "malicious": malicious, 
                        "reason": reason})
    return results