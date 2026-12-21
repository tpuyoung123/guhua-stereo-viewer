"""扫描场景目录并生成前端使用的 scenes/index.json。"""
from __future__ import annotations

import json
from pathlib import Path

SCENE_ORDER = ["xishan_large", "shenzhou_large"]


def write_index(out_root: Path) -> list[dict]:
    entries = []
    for mpath in sorted(out_root.glob("*/manifest.json")):
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"warning: 跳过损坏的 manifest {mpath}: {exc}")
            continue
        entries.append({
            "id": m.get("id", mpath.parent.name),
            "path": mpath.parent.name,
            "title": m.get("title", mpath.parent.name),
            "subtitle": m.get("subtitle", ""),
            "cover": f"{mpath.parent.name}/{m.get('overview', {}).get('image', 'overview.jpg')}",
            "width": m.get("width"),
            "height": m.get("height"),
            "aspect": m.get("aspect"),
            "numLayers": m.get("numLayers"),
        })
    rank = {sid: i for i, sid in enumerate(SCENE_ORDER)}
    entries.sort(key=lambda e: (rank.get(e["id"], len(rank)), e["id"]))
    (out_root / "index.json").write_text(
        json.dumps({"scenes": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries
