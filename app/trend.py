def compare(current, previous):
    if not previous:
        return None

    trend = {}

    # Farm health trend
    delta = current["farm_health"] - previous["farm_health"]
    trend["health_change"] = delta

    if delta > 3:
        trend["health_trend"] = "IMPROVING"
    elif delta < -3:
        trend["health_trend"] = "WORSENING"
    else:
        trend["health_trend"] = "STABLE"

    # Disease trends
    disease_changes = {}
    for d, v in current["distribution"].items():
        prev_v = previous["distribution"].get(d, 0)
        disease_changes[d] = v - prev_v

    trend["disease_changes"] = disease_changes

    return trend
