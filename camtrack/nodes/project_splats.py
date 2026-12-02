"""Source a Gaussian splat scene from a previously solved project."""

from ..graph_shot import PROFILES, _path_fields, _preview_choices, _require_same_shot
from ..graph_types import Clip, Splats
from ..i18n import Message
from ..node_api import CAMERA, choice, NodeSpec, NodeType, optional, SPLATS


def evaluate(ctx, node, inputs):
    camera = inputs.get("camera")
    profile = node.params["profile"]
    if camera is not None:
        _require_same_shot(camera.clip, Clip(ctx.project))
        profile = camera.solution.get("summary", {}).get("profile", profile)
    for preview in _preview_choices(ctx.project, profile):
        path = ctx.project.load_splat_path(preview=preview)
        if path is not None:
            state = ctx.project.data.get("preview", {}) if preview else ctx.project.data
            info = _path_fields(ctx.project, state.get("splats") or {}, relative=False)
            if state.get("solve_token"):
                info.setdefault("source_solve_token", state["solve_token"])
            source_solve = info.get("source_solve_token")
            if camera and source_solve is not None and source_solve != camera.solution.get("solve_token"):
                raise ValueError(Message("Сплат-сцена обучена для другого решения камеры."))
            return Splats(path, camera.clip if camera is not None else None, info, camera=camera)
    raise ValueError(Message("В этом проекте нет сохранённой сплат-сцены для выбранного профиля."))


SPEC = NodeSpec("Сплаты из проекта", "splats", (optional(CAMERA),), (SPLATS,), (
    choice("profile", "auto", "Результат проекта", (("Авто", "auto"), *PROFILES)),
), "Источники")
NODE = NodeType("project_splats", SPEC, evaluate, order=40)
