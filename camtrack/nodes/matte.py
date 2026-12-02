"""Generate and read the object alpha associated with a matte node."""

from dataclasses import asdict
import json
import re

from ..graph_frames import _MatteRead, _clip_fingerprint, _fingerprint, _object_stream, validate_source
from ..graph_shot import edit_project
from ..graph_types import Clip
from ..i18n import Message
from ..matte import ObjectMatte, load_mattes, matte_path, matte_root, matte_take_recipe_path, render_matte, save_mattes
from ..matte_edit import load_edits
from ..node_render import NodeRenderer, _ObjectAlpha
from ..project import check_cancel, write_json
from ..node_api import ALPHA, boolean, choice, IMAGE, NodeSpec, NodeType, number, Parameter


_MATTE_ID = re.compile(r"[0-9a-f]{32}")


def _matte_id(value):
    return isinstance(value, str) and (not value or _MATTE_ID.fullmatch(value) is not None)


def matte_project(ctx, node, clip):
    """Keep node-owned prompts separate from legacy project mattes."""
    if node.params.get("source") == "project":
        validate_source(clip, Clip(ctx.project), require_range=False, require_space=False)
        return ctx.project
    return edit_project(ctx, node, clip)


def matte_backend(node):
    if node.kind == "sam31_matte":
        return {"engine": "sam31", "text_prompt": node.params["text_prompt"].strip()}
    return {}


def matte_recipe(node):
    if node.kind == "rvm_matte":
        return {"engine": "rvm", "downsample_ratio": node.params["downsample_ratio"], "device": node.params["device"]}
    refine = node.params["refine"]
    return {"refine": refine, "edge_width": node.params["edge_width"] if refine else 0, **matte_backend(node)}


def _take_settings(project, recipe):
    if recipe.get("engine") == "rvm":
        # Recurrent state starts at the range's first frame. The source key
        # is project-relative where possible, so a copied project can reuse it.
        return {**recipe, "source": project.data["graph_source"], "range": list(project.tracking_range)}
    return recipe


def _take_recipe(obj, recipe):
    if recipe.get("engine") == "sam31" and not recipe.get("text_prompt"):
        first, last = obj.take.first, obj.take.last
        drawings = (obj.strokes, *(region.prompts.strokes for region in obj.regions))
        if any(first <= index <= last and strokes for rows in drawings for index, strokes in rows.items()):
            return {**recipe, "stroke_version": 2}
    return recipe


def save_take_recipe(root, obj, recipe):
    write_json(matte_take_recipe_path(root, obj), _take_recipe(obj, recipe), pretty=True)


def take_matches_recipe(root, obj, recipe):
    if obj.take is None:
        return False
    try:
        saved = json.loads(matte_take_recipe_path(root, obj).read_text(encoding="utf-8"))
    except FileNotFoundError:
        # Takes rendered manually before graph execution only record the refine flag.
        saved = {"refine": obj.take.refine, "edge_width": 4 if obj.take.refine else 0}
    except (OSError, ValueError):
        return False
    if (isinstance(saved, dict) and saved.get("engine") == recipe.get("engine") == "rvm"
            and "device" not in saved and recipe.get("device") in ("auto", "cpu")):
        # Early RVM takes were produced on CPU and lacked a device stamp.
        saved["device"] = recipe["device"]
    return saved == _take_recipe(obj, recipe)


def _matches_recipe(root, obj, bounds, recipe):
    return (obj.matches(*bounds) and take_matches_recipe(root, obj, recipe)
            and all(matte_path(root, obj, index).is_file() for index in range(bounds[0], bounds[1] + 1)))


SAM31_RECALCULATE = "Сначала рассчитайте матте SAM 3.1 с текущими настройками."
RVM_RECALCULATE = "Сначала рассчитайте матте RVM для текущего отрезка и настроек."


def _build_matte(ctx, node, project, obj, bounds):
    root = matte_root(project)
    settings = matte_recipe(node)
    recipe = _take_settings(project, settings)
    before = obj
    if obj is None:
        obj = ObjectMatte.new("RVM MobileNetV3")
    rebuild_take = False
    if obj.adding_region:
        rebuild_take = "engine" in recipe and not take_matches_recipe(root, obj, recipe)
        if rebuild_take and (recipe["engine"] != "sam31" or recipe["text_prompt"] or not obj.can_render(*bounds)):
            raise ValueError(Message(SAM31_RECALCULATE))
        if not obj.can_render(*bounds) and obj.matches(*bounds):
            return obj, None
    elif _matches_recipe(root, obj, bounds, recipe):
        return obj, None
    if rebuild_take:
        settings = {**settings, "rebuild_take": True}
    rendered = render_matte(project, obj, bounds, **settings, progress=ctx.progress, cancel=ctx.cancel)
    check_cancel(ctx.cancel)
    objects = load_mattes(project)
    current = next((value for value in objects if value.id == obj.id), None)
    if current != before or before is None and objects:
        raise RuntimeError(Message("Подсказки матте изменились во время расчёта."))
    save_take_recipe(root, rendered, recipe)
    updated = [rendered if item.id == obj.id else item for item in objects] if before else [rendered]
    save_mattes(project, updated)
    return rendered, updated


def evaluate(ctx, node, inputs):
    clip = inputs["image"]
    project = matte_project(ctx, node, clip)
    bounds = clip.project.tracking_range
    objects = load_mattes(project)
    automatic = node.kind == "rvm_matte"
    selected = node.params.get("object_id")
    if selected:
        obj = next((value for value in objects if value.id == selected), None)
    else:
        obj = next((value for value in objects if value.matches(*bounds)), objects[0] if objects else None)
    if obj is None and not (automatic and ctx.execute):
        raise ValueError(Message(RVM_RECALCULATE if automatic else "Выберите объект для матте в параметрах ноды."))
    if ctx.execute and node.params.get("source", "node") == "node":
        obj, updated = _build_matte(ctx, node, project, obj, bounds)
        if updated is not None:
            objects = updated

    root = matte_root(project)
    required_recipe = {"sam31_matte": SAM31_RECALCULATE, "rvm_matte": RVM_RECALCULATE}.get(node.kind)
    if required_recipe and not take_matches_recipe(root, obj, _take_settings(project, matte_recipe(node))):
        raise ValueError(Message(required_recipe))
    edits = load_edits(root)
    solution = clip.camera.solution if clip.camera is not None else None
    renderer = NodeRenderer(project, solution, objects=objects, edits=edits)
    raw = _fingerprint(_clip_fingerprint(clip), str(root.resolve()), obj.record())
    # An edit can refer to a patch or a different object's take as a holdout.
    edit_fingerprint = _fingerprint({ident: asdict(edit) for ident, edit in edits.items()},
                                    [item.record() for item in objects])
    return _object_stream(_MatteRead(clip, renderer, _ObjectAlpha(obj), raw, edit_fingerprint))


SPEC = NodeSpec("Матте объекта", "matte", (IMAGE,), (ALPHA,), (
    Parameter("object_id", "", _matte_id),
    choice("source", "node", "Источник матте", (("Матте этой ноды", "node"), ("Матте из проекта", "project"))),
    boolean("refine", False, "Уточнять край по RGB"),
    number("edge_width", 4, 0, 160, "Полоса уточнения", " px"),
))
NODE = NodeType("matte", SPEC, evaluate, inline_tool="matte", order=150)
