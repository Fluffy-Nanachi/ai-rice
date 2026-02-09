from collections import Counter
from history import get_last_scan
from trend import compare

SCORE = {
    "Healthy": 1.0,
    "BrownSpot": 0.6,
    "Hispa": 0.5,
    "LeafBlast": 0.3
}

RECOMMENDATIONS = {
    "Healthy": {
        "immediate": [
            "Maintain current crop management practices",
            "Continue regular field monitoring"
        ],
        "management": [
            "Apply balanced fertilization",
            "Avoid excessive nitrogen use"
        ],
        "benefit": "Maintains optimal yield potential"
    },

    "BrownSpot": {
        "immediate": [
            "Apply Mancozeb or Propiconazole within 3–5 days",
            "Avoid overhead irrigation"
        ],
        "management": [
            "Improve field drainage",
            "Remove infected crop residues after harvest"
        ],
        "benefit": "Early treatment can reduce yield loss by 20–30%"
    },

    "Hispa": {
        "immediate": [
            "Apply recommended insecticide (e.g., Chlorpyrifos)",
            "Remove heavily infested leaves manually if possible"
        ],
        "management": [
            "Maintain proper water level",
            "Encourage natural predators"
        ],
        "benefit": "Controls leaf damage and prevents spread"
    },

    "LeafBlast": {
        "immediate": [
            "Apply Tricyclazole or Isoprothiolane immediately",
            "Avoid excess nitrogen fertilization"
        ],
        "management": [
            "Ensure proper plant spacing",
            "Use resistant varieties in next season"
        ],
        "benefit": "Prevents severe yield loss (up to 50%)"
    }
}

def analyze(results):
    counts = Counter(results)
    total = sum(counts.values())

    if total == 0:
        return None

    distribution = {
        k: round((v / total) * 100, 2)
        for k, v in counts.items()
    }

    weighted = sum(counts[k] * SCORE.get(k, 0) for k in counts)
    farm_health = round((weighted / total) * 100, 2)

    # Determine dominant disease
    dominant = max(distribution, key=distribution.get)

    # Risk status logic (severity-aware)
    if distribution.get("LeafBlast", 0) > 15:
        status = "CRITICAL"
    elif distribution.get("BrownSpot", 0) > 20 or distribution.get("Hispa", 0) > 20:
        status = "MODERATE"
    else:
        status = "GOOD"

    summary = {
        "farm_health": farm_health,
        "status": status,
        "dominant_disease": dominant,
        "total_samples": total,
        "distribution": distribution,
        "recommendations": RECOMMENDATIONS[dominant]
    }

    # ---------------- TREND COMPARISON ----------------
    previous = get_last_scan()
    trend = compare(summary, previous)
    summary["trend"] = trend

    return summary
