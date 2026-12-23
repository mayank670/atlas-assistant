FACTORS = {  # unit -> (dimension, factor to SI base)
    "mm": ("length", 1e-3), "cm": ("length", 1e-2), "m": ("length", 1.0), "km": ("length", 1e3),
    "in": ("length", 0.0254), "ft": ("length", 0.3048), "yd": ("length", 0.9144), "mi": ("length", 1609.344),
    "mg": ("mass", 1e-6), "g": ("mass", 1e-3), "kg": ("mass", 1.0), "t": ("mass", 1e3),
    "oz": ("mass", 0.028349523125), "lb": ("mass", 0.45359237),
    "ml": ("volume", 1e-3), "l": ("volume", 1.0), "gal": ("volume", 3.785411784), "cup": ("volume", 0.2365882365),
    "ms": ("time", 1e-3), "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0),
    "day": ("time", 86400.0), "week": ("time", 604800.0),
    "mps": ("speed", 1.0), "kmh": ("speed", 1 / 3.6), "mph": ("speed", 0.44704), "knot": ("speed", 0.514444),
    "b": ("data", 1.0), "kb": ("data", 1e3), "mb": ("data", 1e6), "gb": ("data", 1e9), "tb": ("data", 1e12),
    "kib": ("data", 1024.0), "mib": ("data", 1024.0 ** 2), "gib": ("data", 1024.0 ** 3),
}
TEMPS = {"c", "f", "k"}


def _to_c(v, u):
    return v if u == "c" else (v - 32) * 5 / 9 if u == "f" else v - 273.15


def _from_c(v, u):
    return v if u == "c" else v * 9 / 5 + 32 if u == "f" else v + 273.15


def run(params):
    v = float(params["value"])
    a, b = params["from_unit"].lower().strip(), params["to_unit"].lower().strip()
    if a in TEMPS and b in TEMPS:
        result = _from_c(_to_c(v, a), b)
    else:
        if a not in FACTORS or b not in FACTORS:
            raise ValueError(f"unknown unit; supported: {sorted(FACTORS) + sorted(TEMPS)}")
        (da, fa), (db, fb) = FACTORS[a], FACTORS[b]
        if da != db:
            raise ValueError(f"cannot convert {da} to {db}")
        result = v * fa / fb
    return {"value": v, "from": a, "to": b, "result": round(result, 6)}
