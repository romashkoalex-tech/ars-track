"""Export the installed built-in specifications for the documentation builder."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camtrack import __version__
from camtrack.node_catalog import CATALOG
from camtrack.translations import ENGLISH

# These properties use hand-built controls rather than generated forms.
SPECIAL_LABELS = {
    ("footage", "legacy_optics"): "legacy_optics",
    ("matte", "object_id"): "Объект для матте",
    ("sam31_matte", "object_id"): "Объект для матте",
    ("refine", "use_project_edits"): "Применять правки матте",
    ("refine", "shift"): "Смещение контура", ("refine", "feather"): "Смягчение",
    ("z_range", "near"): "Ближняя граница", ("z_range", "far"): "Дальняя граница",
    ("z_range", "softness"): "Плавный переход", ("z_range", "auto"): "Весь диапазон Z",
    ("z_range", "invert"): "Инверсия",
}


def specifications():
    result = {}
    for node in CATALOG.values():
        spec = node.spec
        params = {}
        for p in spec.parameters:
            title = p.label or SPECIAL_LABELS[node.kind, p.key]
            unit = p.suffix or (" px" if node.kind == "refine" and p.key in ("shift", "feather") else "")
            params[p.key] = dict(title=title, default=p.default, choices=p.choices, minimum=p.minimum,
                                 maximum=p.maximum, unit=unit, special=p.special_value_text, when=p.visible_when)
        result[node.kind] = dict(title=spec.title, group=spec.group, preset=node.preset, family=node.family,
                                 inputs=[(p.label, p.optional) for p in spec.inputs],
                                 outputs=[p.label for p in spec.outputs], params=params)
    return result


if __name__ == "__main__":
    print(json.dumps(dict(version=__version__, translations=ENGLISH, nodes=specifications())))
