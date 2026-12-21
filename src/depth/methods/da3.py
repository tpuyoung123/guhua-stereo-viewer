"""
Depth Anything 3 (DA3) Monocular Depth Estimator
================================================
Loads a local DA3 checkpoint (default: DA3-Small, 34M params / 131 MB) from
``config.models_dir / config.da3_model``. Supported layouts: ``da3-small``,
``da3-base`` and ``da3mono-large`` (all use the same ``DepthAnything3Net``
forward contract and positive relative-depth output; smaller DA3 models are
Any-View variants whose main DPT head still predicts monocular depth).

"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from ...core.config import PipelineConfig

logger = logging.getLogger(__name__)




DA3_LABELS = {
    "da3-small": "DA3-Small",
    "da3-base": "DA3-Base",
    "da3mono-large": "DA3MONO-Large",
}
DA3_FALLBACK_DIRS = ("da3-small", "da3mono-large", "da3-base")


def load_da3_model(config: PipelineConfig):
    import json
    from safetensors.torch import load_file
    from depth_anything_3.cfg import create_object

    preferred = str(getattr(config, "da3_model", "da3-small") or "da3-small")
    pref_path = Path(preferred)
    candidates = [pref_path if pref_path.is_absolute() else config.models_dir / pref_path]
    for name in DA3_FALLBACK_DIRS:
        d = config.models_dir / name
        if d not in candidates:
            candidates.append(d)
    local_dir = None
    for d in candidates:
        if (d / "model.safetensors").exists() and (d / "config.json").exists():
            local_dir = d
            break
    if local_dir is None:
        logger.warning("[DA3] Local weights not found (tried %s)", ", ".join(str(c) for c in candidates))
        return None, "missing"
    if local_dir != candidates[0]:
        logger.warning("[DA3] Requested %s not found; falling back to %s", candidates[0], local_dir)

    meta = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    model_id = str(meta.get("model_name", local_dir.name)).lower()
    display = DA3_LABELS.get(model_id, DA3_LABELS.get(local_dir.name, local_dir.name))
    net = create_object(meta["config"])
    sd = load_file(str(local_dir / "model.safetensors"))
    # Strip leading "model." prefix if present from DepthAnything3 wrapper
    clean_sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    res = net.load_state_dict(clean_sd, strict=False)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    logger.info(
        "[DA3] Loading %s (%.1fM params) from %s on %s (missing=%d unexpected=%d)",
        display, n_params, local_dir, config.device, len(res.missing_keys), len(res.unexpected_keys),
    )
    net = net.to(device=torch.device(config.device))
    net.eval()
    return net, display


