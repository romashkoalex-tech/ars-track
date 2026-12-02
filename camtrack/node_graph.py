"""Typed project graphs. Edits create snapshots that can be rendered or undone independently."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
from types import MappingProxyType
from uuid import uuid4

from .i18n import Message
from .node_api import REFINE_LIMIT, Z_LIMIT, Scalar
from .node_catalog import SPECS
from .project import ShotProject, write_json


GRAPH_VERSION = 12
NAME_LIMIT = 96
POSITION_LIMIT = 1_000_000
_NODE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")


def _in_range(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def _validate_placement(ident, x, y):
    if not isinstance(ident, str) or not _NODE_ID.fullmatch(ident):
        raise ValueError(Message("У ноды недопустимый идентификатор."))
    if not all(_in_range(value, -POSITION_LIMIT, POSITION_LIMIT) for value in (x, y)):
        raise ValueError(Message("Координаты ноды выходят за пределы графа."))


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    x: float
    y: float
    params: Mapping[str, Scalar] = field(default_factory=dict)
    name: str = ""
    compact: bool = False
    vertical_position: tuple[float, float] | None = None

    def __post_init__(self):
        _validate_placement(self.id, self.x, self.y)
        if not isinstance(self.kind, str) or self.kind not in SPECS:
            raise ValueError(Message("Неизвестный тип ноды «{0}».", self.kind))
        if (not isinstance(self.name, str) or len(self.name) > NAME_LIMIT
                or any(ord(char) < 32 or char in "\x7f\x85\u2028\u2029" for char in self.name)):
            raise ValueError(Message("Имя ноды должно быть одной строкой длиной до {0} символов.", NAME_LIMIT))
        object.__setattr__(self, "name", self.name.strip())
        if type(self.compact) is not bool:
            raise ValueError(Message("Файл графа нод имеет неизвестный или повреждённый формат."))
        if self.vertical_position is not None:
            position = self.vertical_position
            if not isinstance(position, (tuple, list)) or len(position) != 2:
                raise ValueError(Message("Файл графа нод имеет неизвестный или повреждённый формат."))
            _validate_placement(self.id, *position)
            object.__setattr__(self, "vertical_position", tuple(position))

        spec = SPECS[self.kind]
        params = {param.key: param.default for param in spec.parameters}
        if not isinstance(self.params, Mapping) or self.params.keys() - params.keys():
            raise ValueError(Message("Неизвестные параметры ноды «{0}».", Message(spec.title)))
        params.update(self.params)
        if any(not param.accepts(params[param.key]) for param in spec.parameters):
            raise ValueError(Message("Параметры ноды «{0}» выходят за допустимые пределы.", Message(spec.title)))
        if spec.validate_params is not None:
            spec.validate_params(params)
        object.__setattr__(self, "params", MappingProxyType(params))

    def record(self) -> dict:
        row = {"id": self.id, "kind": self.kind, "x": self.x, "y": self.y, "params": dict(self.params)}
        if self.name:
            row["name"] = self.name
        if self.compact:
            row["compact"] = True
        if self.vertical_position is not None:
            row["vertical_position"] = list(self.vertical_position)
        return row


@dataclass(frozen=True)
class Link:
    source: str
    output: str
    target: str
    input: str

    def __post_init__(self):
        if not all(isinstance(value, str) for value in (self.source, self.output, self.target, self.input)):
            raise ValueError(Message("У соединения недопустимый идентификатор ноды или порта."))

    def record(self) -> dict:
        return {"source": self.source, "output": self.output, "target": self.target, "input": self.input}


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...] = ()
    links: tuple[Link, ...] = ()
    # Older project workspaces may still pin a removed Inspect node by its ID.
    legacy_previews: Mapping[str, tuple[str, str] | None] = field(default_factory=dict, repr=False)
    _by_id: Mapping[str, Node] = field(init=False, repr=False, compare=False)
    _by_input: Mapping[tuple[str, str], Link] = field(init=False, repr=False, compare=False)
    evaluation_token: object = field(default_factory=object, init=False, repr=False, compare=False)

    def __post_init__(self):
        nodes, links = tuple(self.nodes), tuple(self.links)
        by_id = {node.id: node for node in nodes}
        if len(by_id) != len(nodes):
            raise ValueError(Message("В графе повторяются идентификаторы нод."))

        if not isinstance(self.legacy_previews, Mapping):
            raise ValueError(Message("Файл графа нод имеет неизвестный или повреждённый формат."))
        previews = {}
        for ident, target in self.legacy_previews.items():
            if not isinstance(ident, str) or not _NODE_ID.fullmatch(ident):
                raise ValueError(Message("У ноды недопустимый идентификатор."))
            if ident in by_id:
                raise ValueError(Message("В графе повторяются идентификаторы нод."))
            if target is not None:
                if (not isinstance(target, (tuple, list)) or len(target) != 2
                        or not all(isinstance(key, str) for key in target)):
                    raise ValueError(Message("Файл графа нод имеет неизвестный или повреждённый формат."))
                source = by_id.get(target[0])
                if source is None:
                    raise ValueError(Message("Соединение ссылается на отсутствующую ноду."))
                if not any(port.key == target[1] for port in SPECS[source.kind].outputs):
                    raise ValueError(Message("Соединение ссылается на отсутствующий порт."))
                target = tuple(target)
            previews[ident] = target

        by_input = {}
        destinations = defaultdict(list)
        indegree = dict.fromkeys(by_id, 0)
        for link in links:
            source = by_id.get(link.source)
            target = by_id.get(link.target)
            if source is None or target is None:
                raise ValueError(Message("Соединение ссылается на отсутствующую ноду."))
            output = next((port for port in SPECS[source.kind].outputs if port.key == link.output), None)
            receiving = next((port for port in SPECS[target.kind].inputs if port.key == link.input), None)
            if output is None or receiving is None:
                raise ValueError(Message("Соединение ссылается на отсутствующий порт."))
            if receiving.type not in (output.type, "any"):
                raise ValueError(Message("Эти порты передают данные разных типов."))

            key = (link.target, link.input)
            if key in by_input:
                raise ValueError(Message("К одному входу можно подключить только один выход."))
            by_input[key] = link
            indegree[link.target] += 1
            destinations[link.source].append(link.target)

        ready = deque(ident for ident, degree in indegree.items() if degree == 0)
        visited = 0
        while ready:
            visited += 1
            for target in destinations[ready.popleft()]:
                indegree[target] -= 1
                if not indegree[target]:
                    ready.append(target)
        if visited != len(nodes):
            raise ValueError(Message("Соединение создаёт цикл в графе."))

        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "links", links)
        object.__setattr__(self, "legacy_previews", MappingProxyType(previews))
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))
        object.__setattr__(self, "_by_input", MappingProxyType(by_input))

    def node(self, node_id: str) -> Node:
        return self._by_id[node_id]

    def source(self, target_id: str, input_key: str) -> Link | None:
        return self._by_input.get((target_id, input_key))

    def legacy_preview(self, ident: str | None = None) -> tuple[str, str] | None:
        """Resolve an old Inspect pin, or the first connected Inspect in an unpinned workspace."""
        if ident is not None:
            return self.legacy_previews.get(ident)
        return next((target for target in self.legacy_previews.values() if target is not None), None)

    def add(self, kind: str, x: float, y: float) -> Graph:
        return replace(self, nodes=(*self.nodes, Node(uuid4().hex, kind, x, y)))

    def move(self, positions: Mapping[str, tuple[float, float]], *, vertical=False) -> Graph:
        changed = {}
        for ident, (x, y) in positions.items():
            node = self.node(ident)
            placed = replace(node, vertical_position=(x, y)) if vertical else replace(node, x=x, y=y)
            if placed != node:
                changed[ident] = placed
        return self._with_layout(changed)

    def reset_vertical_positions(self) -> Graph:
        return self._with_layout({node.id: replace(node, vertical_position=None)
                                  for node in self.nodes if node.vertical_position is not None})

    def rename(self, node_id: str, name: str) -> Graph:
        node = self.node(node_id)
        renamed = replace(node, name=name)
        return self._with_layout({node_id: renamed}) if renamed.name != node.name else self

    def set_compact(self, node_id: str, compact: bool) -> Graph:
        node = self.node(node_id)
        resized = replace(node, compact=compact)
        return self._with_layout({node_id: resized}) if resized.compact != node.compact else self

    def _with_layout(self, changed):
        if not changed:
            return self
        # Display edits preserve every validated connection and computed value.
        snapshot = copy(self)
        object.__setattr__(snapshot, "nodes", tuple(changed.get(node.id, node) for node in self.nodes))
        object.__setattr__(snapshot, "_by_id", MappingProxyType({**self._by_id, **changed}))
        return snapshot

    def edit(self, node_id: str, **params: Scalar) -> Graph:
        node = self.node(node_id)
        updated = replace(node, params={**node.params, **params})
        return replace(self, nodes=tuple(updated if item.id == node_id else item for item in self.nodes))

    def reset_parameters(self, node_id: str) -> Graph:
        node = self.node(node_id)
        updated = replace(node, params={})
        if updated == node:
            return self
        return replace(self, nodes=tuple(updated if item.id == node_id else item for item in self.nodes))

    def remove(self, node_ids: Iterable[str]) -> Graph:
        removed = set(node_ids)
        previews = {ident: None if target and target[0] in removed else target
                    for ident, target in self.legacy_previews.items()}
        return replace(self, nodes=tuple(node for node in self.nodes if node.id not in removed),
                       links=tuple(link for link in self.links if link.source not in removed and link.target not in removed),
                       legacy_previews=previews)

    def connect(self, source: str, output: str, target: str, input: str) -> Graph:
        link = Link(source, output, target, input)
        previous = self.source(target, input)
        if link == previous:
            return self
        return replace(self, links=(*tuple(item for item in self.links if item != previous), link))

    def disconnect(self, target: str, input: str) -> Graph:
        previous = self.source(target, input)
        return replace(self, links=tuple(link for link in self.links if link != previous))

    def as_dict(self) -> dict:
        document = {"version": GRAPH_VERSION, "nodes": [node.record() for node in self.nodes],
                    "links": [link.record() for link in self.links]}
        if self.legacy_previews:
            document["legacy_previews"] = {ident: list(target) if target else None
                                           for ident, target in self.legacy_previews.items()}
        return document

    @classmethod
    def from_dict(cls, document: dict) -> Graph:
        invalid = Message("Файл графа нод имеет неизвестный или повреждённый формат.")
        version = document.get("version") if isinstance(document, dict) else None
        if type(version) is not int or not 1 <= version <= GRAPH_VERSION:
            raise ValueError(invalid)
        optional_keys = {"legacy_previews"} if version >= 4 else set()
        if (document.keys() - optional_keys != {"version", "nodes", "links"}
                or not isinstance(document["nodes"], list) or not isinstance(document["links"], list)):
            raise ValueError(invalid)
        try:
            rows = document["nodes"]
            if version == 1:
                legacy = {"footage": {"legacy_optics": True}, "matte": {"source": "project"}}
                rows = [
                    dict(row, params={**row.get("params", {}), **legacy[row["kind"]]})
                    if row.get("kind") in legacy
                    else row for row in rows
                ]
            links = tuple(Link(**row) for row in document["links"])
            if version < 4:
                rows, links, previews = _migrate_inspect(rows, links)
            else:
                previews = document.get("legacy_previews", {})
            if version < 5:
                migrated = []
                for row in rows:
                    operation = row["kind"]
                    if operation in ("intersect", "union", "subtract"):
                        if row.get("params", {}) != {}:
                            raise ValueError(invalid)
                        row = {**row, "kind": "combine_mattes", "params": {"operation": operation}}
                    migrated.append(row)
                rows = migrated
            return cls(tuple(Node(**row) for row in rows), links, previews)
        except (TypeError, AttributeError, KeyError) as error:
            raise ValueError(invalid) from error


def _migrate_inspect(rows, links):
    nodes, previews = [], {}
    for row in rows:
        if row["kind"] != "viewer":
            nodes.append(row)
            continue
        ident = row["id"]
        _validate_placement(ident, row["x"], row["y"])
        if row.keys() - {"id", "kind", "x", "y", "params"} or row.get("params", {}) != {}:
            raise ValueError(Message("Файл графа нод имеет неизвестный или повреждённый формат."))
        if ident in previews:
            raise ValueError(Message("В графе повторяются идентификаторы нод."))
        previews[ident] = None
    remaining = []
    for link in links:
        if link.target not in previews:
            remaining.append(link)
        elif link.input != "input":
            raise ValueError(Message("Соединение ссылается на отсутствующий порт."))
        elif previews[link.target] is not None:
            raise ValueError(Message("К одному входу можно подключить только один выход."))
        else:
            previews[link.target] = (link.source, link.output)
    return nodes, tuple(remaining), previews


def default_graph() -> Graph:
    """The starter graph follows two branches from the same footage."""
    nodes = (Node("footage", "footage", 0, 52), Node("matte", "matte", 200, 0), Node("depth", "depth", 200, 104),
             Node("refine", "refine", 400, 0), Node("z_range", "z_range", 400, 104),
             Node("intersect", "combine_mattes", 600, 52), Node("png", "png", 800, 52))
    return Graph(nodes, (
        Link("footage", "image", "matte", "image"), Link("footage", "image", "depth", "image"),
        Link("matte", "alpha", "refine", "alpha"), Link("depth", "z", "z_range", "z"),
        Link("refine", "alpha", "intersect", "a"), Link("z_range", "alpha", "intersect", "b"),
        Link("intersect", "alpha", "png", "alpha"),
    ))


def graph_path(project: ShotProject, *, workflow=False) -> Path:
    return project.subdir("work") / (f"nodes-v{GRAPH_VERSION}.json" if workflow else "nodes.json")


def load_graph(project: ShotProject, *, starter=True, workflow=False) -> Graph:
    legacy = graph_path(project)
    paths = (tuple(legacy.with_name(f"nodes-v{version}.json") for version in range(GRAPH_VERSION, 1, -1))
             if workflow else ()) + (legacy,)
    for path in paths:
        try:
            return Graph.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            detail = error.args[0] if error.args and isinstance(error.args[0], Message) else error
            raise ValueError(Message("Не удалось прочитать граф нод. {0}", detail)) from error
    return default_graph() if starter else Graph()


def save_graph(project: ShotProject, graph: Graph, *, workflow=False) -> None:
    path = graph_path(project, workflow=workflow)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, graph.as_dict(), pretty=True)
