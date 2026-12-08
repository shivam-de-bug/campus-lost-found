from collections import defaultdict
from datetime import datetime


def compute_analytics(db) -> dict:
    """Computes Loss Analytics Dashboard metrics and institutional recommendations."""
    items = db.get_items()
    registry = db.get_registry_items()
    scans = db.get_qr_scans()
    claims = db.get_claim_verifications()

    found_items = [i for i in items if i.get("status") not in ("lost", "resolved")]
    lost_items = [i for i in items if i.get("status") in ("lost", "resolved")]
    claimed_items = [i for i in items if i.get("status") == "claimed"]

    # Location & Time-of-Day Heatmap
    location_counts = defaultdict(int)
    hour_counts = defaultdict(int)
    heatmap = defaultdict(lambda: defaultdict(int))
    category_counts = defaultdict(int)

    for item in items:
        loc = (item.get("location") or "Unknown").strip()
        cat = (item.get("category") or "Others").strip() or "Others"
        ts = item.get("timestamp")
        location_counts[loc] += 1
        category_counts[cat] += 1
        if ts:
            dt = datetime.fromtimestamp(ts)
            hour_bucket = f"{(dt.hour // 4) * 4:02d}:00-{((dt.hour // 4) * 4 + 4) % 24:02d}:00"
            hour_counts[hour_bucket] += 1
            heatmap[loc][hour_bucket] += 1

    # Recovery Rate & Average Time to Recovery
    total_found_all = len(found_items)
    recovery_rate = round((len(claimed_items) / total_found_all) * 100, 1) if total_found_all > 0 else 0.0

    recovery_hours = []
    for item in claimed_items:
        ts = item.get("timestamp")
        c_ts = item.get("claimed_at")
        if ts and c_ts and c_ts >= ts:
            recovery_hours.append((c_ts - ts) / 3600.0)
    avg_recovery_hours = round(sum(recovery_hours) / len(recovery_hours), 1) if recovery_hours else None

    # Top hotspots & actionable suggestions
    sorted_locs = sorted(location_counts.items(), key=lambda x: x[1], reverse=True)
    top_hotspots = [{"location": k, "count": v} for k, v in sorted_locs[:6]]

    suggestions = []
    if sorted_locs:
        top_loc, top_cnt = sorted_locs[0]
        suggestions.append(
            f"Place a dedicated Lost & Found drop-box and QR sticker kiosk near '{top_loc}' (highest hotspot with {top_cnt} reports)."
        )
    if category_counts:
        top_cat = max(category_counts.items(), key=lambda x: x[1])[0]
        suggestions.append(
            f"Run a QR Belongings Registry drive targeting '{top_cat}' items, which represent the most frequently reported category."
        )
    if recovery_rate < 40.0 and total_found_all > 0:
        suggestions.append(
            "Promote Telegram bot alerts (/link) during student orientation to increase proactive match notifications."
        )

    heatmap_rows = []
    for loc, buckets in sorted(heatmap.items(), key=lambda x: sum(x[1].values()), reverse=True)[:8]:
        heatmap_rows.append({"location": loc, "buckets": dict(buckets), "total": sum(buckets.values())})

    return {
        "summary": {
            "total_items": len(items),
            "found_items": len(found_items),
            "lost_reports": len(lost_items),
            "claimed_items": len(claimed_items),
            "recovery_rate_pct": recovery_rate,
            "avg_recovery_hours": avg_recovery_hours,
            "registered_belongings": len(registry),
            "qr_scans": len(scans),
            "verification_sessions": len(claims),
        },
        "hotspots": top_hotspots,
        "categories": [{"category": k, "count": v} for k, v in sorted(category_counts.items(), key=lambda x: x[1], reverse=True)],
        "time_buckets": [{"bucket": k, "count": v} for k, v in sorted(hour_counts.items())],
        "heatmap": heatmap_rows,
        "suggestions": suggestions,
    }
