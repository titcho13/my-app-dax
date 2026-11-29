import os, csv

def log_signal(system, ts, direction, entry, atr=None):
    os.makedirs("logs", exist_ok=True)
    path = f"logs/{system.replace(' ', '_')}.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["system", "timestamp", "direction", "entry", "atr"])
        w.writerow([system, ts.isoformat(), direction, round(float(entry), 1),
                    "" if atr is None else round(float(atr), 1)])
