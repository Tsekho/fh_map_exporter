"""Drop config.PURGE instances from a loaded region JSON.

Kept free of bpy so both the Blender build (utils/map.py) and the SVG
layers (utils/svg_render.py) can use it.
"""

from typing import Dict, List, Optional, Tuple


def _transforms_match(a: List[float], b: List[float], tol: float) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


def apply_purge(
    data: dict,
    purge: Optional[Dict[str, List[Tuple[str, List[float]]]]],
    tolerance: float,
    name: str,
    log: bool = True,
) -> None:
    """Remove every purge target from ``data`` in place.

    Symbols/groups/splines match on the instance's own transform,
    blueprints on its _self. A target that isn't found is warned about
    regardless of ``log``; ``log`` only silences the per-hit lines.
    """
    for section, targets in (purge or {}).items():
        raw = data.setdefault(section, {})
        for key, tf in targets:
            instances = raw.get(key, [])
            kept = [
                inst for inst in instances
                if not _transforms_match(
                    inst.get("_self", []) if section == "blueprints"
                    else inst, tf, tolerance)
            ]
            if len(kept) == len(instances):
                print(f"  [WARN] purge: {section} {key} at {tf} not "
                      f"found in {name}")
                continue
            raw[key] = kept
            if log:
                print(f"  purged {len(instances) - len(kept)}x "
                      f"{section} {key} from {name}")
