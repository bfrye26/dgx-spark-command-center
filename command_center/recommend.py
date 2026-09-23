INTENTS = {
    "1": ("chat", "Chat / local AI assistant"),
    "2": ("coding", "Coding agent"),
    "3": ("image_generation", "Image generation"),
    "4": ("image_editing", "Image editing"),
    "5": ("video_t2v", "Text-to-video"),
    "6": ("video_i2v", "Image-to-video"),
    "7": ("vision", "Vision / video understanding"),
    "8": ("large_llm", "Run a very large LLM"),
    "9": ("finetune_llm", "Fine-tune an LLM"),
    "10": ("finetune_image", "Fine-tune an image model"),
    "11": ("jupyter", "Development / Jupyter"),
    "12": ("monitoring", "Monitoring / dashboard"),
}

def recommendations(catalog, intent, sparks, interface="both"):
    candidates = []
    for original in catalog.workloads.values():
        if intent not in original.get("intents", []):
            continue
        if sparks < int(original.get("min_sparks", 1)):
            continue
        cluster_max = original.get("cluster_max_sparks")
        if cluster_max is not None and sparks > int(cluster_max):
            continue
        w = dict(original)
        score = {"verified":50,"official":45,"supported":35,"candidate":15,"experimental":5}.get(w.get("maturity"), 0)
        if interface in w.get("interfaces", []) or interface == "both":
            score += 10
        if w.get("recommended"):
            score += 8
        w["_score"] = score
        candidates.append(w)
    candidates.sort(key=lambda x: (-x["_score"], x.get("name", "")))
    return candidates
