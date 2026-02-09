import json
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent
HISTORY_FILE = BASE / "scan_history.json"

def load_history():
    if HISTORY_FILE.exists():
        return json.loads(HISTORY_FILE.read_text())
    return []

def save(summary):
    history = load_history()

    record = {
        "timestamp": datetime.now().isoformat(),
        "farm_health": summary["farm_health"],
        "distribution": summary["distribution"],
        "status": summary["status"]
    }

    history.append(record)
    HISTORY_FILE.write_text(json.dumps(history, indent=2))

def get_last_scan():
    history = load_history()
    if len(history) >= 2:
        return history[-2]
    return None
