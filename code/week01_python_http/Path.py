reports = [
    {"id": 1, "name": "weather_skill", "risk": "low"},
    {"id": 2, "name": "file_reader", "risk": "high"},
    {"id": 3, "name": "browser_skill", "risk": "low"}
]

def get_report(report_id):
    for report in reports:
        if report["id"] == report_id:
            return report
    return None

print(get_report(2))
print(get_report(99))