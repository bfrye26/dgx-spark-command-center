def profile_plan(profile, cfg):
    nodes = cfg["cluster"].get("nodes", [])
    count = len(nodes)
    if count < int(profile.get("min_sparks", 1)):
        return {"ok": False, "reason": f"Requires at least {profile['min_sparks']} Sparks."}
    if profile.get("exact_sparks") and count != int(profile["exact_sparks"]):
        return {"ok": False, "reason": f"Designed for exactly {profile['exact_sparks']} Sparks."}
    assignments = []
    template = profile.get("assignments", [])
    for i, n in enumerate(nodes):
        spec = template[min(i, len(template)-1)] if template else {"workload": "custom"}
        assignments.append({
            "node": n.get("name"),
            "workload": spec.get("workload"),
            "notes": spec.get("notes", ""),
        })
    return {
        "ok": True,
        "profile": profile["id"],
        "name": profile["name"],
        "assignments": assignments,
        "requires_confirmation": True,
        "notes": profile.get("notes", []),
    }
