from collections import defaultdict
from datetime import datetime

from places import place_of


def reports_by_place(db, since: int) -> dict:
    """How many things were reported lost and found at each place on the campus map, also those whose
    photos are erased by now. Lost reports that were deleted after they were closed are not known any more."""
    counted, elsewhere = {}, 0
    for item in db.get_items() + db.get_item_archive():
        if (item.get("timestamp") or 0) < since:
            continue
        place = place_of(item.get("location"))
        if not place:
            elsewhere += 1
            continue
        own = counted.setdefault(place, {"lost": 0, "found": 0})
        own["lost" if item.get("status") in ("lost", "resolved") else "found"] += 1
    return {"places": counted, "elsewhere": elsewhere}


def compute_analytics(db) -> dict:
    """Computes Loss Analytics Dashboard metrics."""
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

    # Top hotspots
    sorted_locs = sorted(location_counts.items(), key=lambda x: x[1], reverse=True)
    top_hotspots = [{"location": k, "count": v} for k, v in sorted_locs[:6]]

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
    }
