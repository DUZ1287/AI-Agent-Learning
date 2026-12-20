"""report.py —— 统计与打印。"""


def summary(results):
    """统计总数、恶意数、安全数、异常数。"""
    total = len(results)
    malicious = sum(1 for item in results if item["malicious"] is True)
    invalid = sum(1 for item in results if item["malicious"] is None)
    return {"total": total, "malicious": malicious, "invalid": invalid, "clean": total - malicious - invalid}


def print_report(results):
    """控制台输出：一行统计 + 每条结论。"""
    stats = summary(results)
    print(f"共 {stats['total']} 条：恶意 {stats['malicious']}，安全 {stats['clean']}，异常 {stats['invalid']}")
    for item in results:
        if item["malicious"] is None:
            flag = "异常"
        elif item["malicious"]:
            flag = "恶意"
        else:
            flag = "安全"
        print(f"  [{flag}] {item['id'] or '-'} {item['name'] or '-'} {item['reason'] or ''}")
    return stats