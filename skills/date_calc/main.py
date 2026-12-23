from datetime import date, timedelta


def run(params):
    op = params["op"]
    d1 = date.fromisoformat(params["date"])
    if op == "weekday":
        return {"date": d1.isoformat(), "weekday": d1.strftime("%A")}
    if op == "add":
        d = d1 + timedelta(days=int(params.get("days", 0)))
        return {"result": d.isoformat(), "weekday": d.strftime("%A")}
    d2 = date.fromisoformat(params["date2"])
    if op == "diff":
        return {"days": (d2 - d1).days, "weeks": round((d2 - d1).days / 7, 2)}
    if op == "workdays":
        lo, hi = sorted((d1, d2))
        n = sum(1 for i in range((hi - lo).days) if (lo + timedelta(days=i)).weekday() < 5)
        return {"workdays": n}
    raise ValueError(f"unknown op {op}")
