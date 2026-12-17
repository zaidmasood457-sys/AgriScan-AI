"""Model ki class ('Wheat___Brown_Rust_(Leaf_Rust)') ke liye bimari ki maloomat dhoondta hai."""
import json
import os
import re


def norm(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def crop_key(plant):
    k = norm(plant).split("_")[0]
    return {"chili": "chilli", "maize": "corn", "paddy": "rice"}.get(k, k)


class DiseaseInfo:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.note = data.get("_note", "")
        self.healthy = data["healthy_template"]
        self.entries = data["diseases"]
        self.by_crop = {}
        for e in self.entries:
            self.by_crop.setdefault(e["crop"], []).append(e)

    def lookup(self, plant, disease_raw, healthy=False, display_plant=None):
        """plant: model ka crop naam ('Pepper,_bell'), disease_raw: 'Brown_Rust_(Leaf_Rust)' -> info dict"""
        if healthy:
            info = dict(self.healthy)
            info["name"] = f"Healthy {display_plant or plant}"
            info["crop"] = crop_key(plant)
            return info
        ck, dk = crop_key(plant), norm(disease_raw)
        cands = self.by_crop.get(ck, [])
        for e in cands:                                   # 1) exact alias
            if dk in e["aliases"]:
                return e
        best, best_len = None, 0                          # 2) partial match (longest alias)
        for e in cands:
            for a in e["aliases"]:
                if (a in dk or dk in a) and len(a) > best_len:
                    best, best_len = e, len(a)
        if best:
            return best
        return {"crop": ck, "name": disease_raw.replace("_", " "), "type": "Unknown", "severity": "Unknown",
                "cause": "Information not available in the library",
                "symptoms": "-", "treatment": ["Consult your local agriculture extension officer"],
                "prevention": ["Monitor the crop regularly"]}

    def library(self):
        return self.entries
