"""Resolve only the dependencies of the output the user invokes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace

from .graph_types import Camera, Clip, FrameStream, Mesh, Splats, TrackingMask, Tracks
from .i18n import Message
from .job_preview import JobNode
from .node_catalog import CATALOG
from .project import check_cancel


_OUTPUT_TYPES = {"image": Clip, "matte": FrameStream, "depth": FrameStream, "camera": Camera,
                 "tracks": Tracks, "tracking_mask": TrackingMask, "splats": Splats, "mesh": Mesh}


def missing_input(node, key):
    spec = CATALOG[node.kind].spec
    port = next((port for port in spec.inputs if port.key == key), None)
    if port is None:
        return ValueError(Message("Соединение ссылается на отсутствующий порт."))
    return ValueError(Message("У ноды «{0}» не подключён вход «{1}».", Message(spec.title), Message(port.label)))


class GraphRunner:
    def __init__(self, context, *, resolved=None):
        self.context = context
        self.graph = context.graph
        # An interactive preview can reuse a completed result from this exact graph snapshot.
        self._values = dict(resolved or ())

    def update_preview_graph(self, graph):
        """Retain resolved values whose computation and upstream inputs are still current."""
        if self.context.execute:
            raise RuntimeError(Message("Нельзя менять граф выполняемой операции."))
        before = self.graph
        dirty = set()
        if before.evaluation_token is not graph.evaluation_token:
            previous = {node.id: node for node in before.nodes}
            for node in graph.nodes:
                old = previous.pop(node.id, None)
                if old is None or old.kind != node.kind or old.params != node.params:
                    dirty.add(node.id)
            dirty.update(previous)
            dirty.update(link.target for link in set(before.links).symmetric_difference(graph.links))
            consumers = defaultdict(list)
            for link in graph.links:
                consumers[link.source].append(link.target)
            pending = list(dirty)
            while pending:
                for child in consumers[pending.pop()]:
                    if child not in dirty:
                        dirty.add(child)
                        pending.append(child)
            for ident in dirty:
                self._values.pop(ident, None)
        self.context = replace(self.context, graph=graph)
        self.graph = graph
        return dirty

    def input(self, node_id, key):
        node = self.graph.node(node_id)
        link = self.graph.source(node_id, key)
        if link is None:
            if any(port.key == key and port.optional for port in CATALOG[node.kind].spec.inputs):
                return None
            raise missing_input(node, key)
        return self.evaluate(link.source, link.output)

    def evaluate(self, node_id, output=None):
        context, graph = self.context, self.graph
        check_cancel(context.cancel)
        if output is not None:
            ports = CATALOG[graph.node(node_id).kind].spec.outputs
            if all(port.key != output for port in ports):
                raise ValueError(Message("Соединение ссылается на отсутствующий порт."))
        if node_id in self._values:
            return self._output(node_id, output)
        pending = [(node_id, None)]
        planned = set(self._values)
        order = []
        while pending:
            check_cancel(context.cancel)
            ident, inputs = pending.pop()
            if ident in planned:
                continue
            node = graph.node(ident)
            if inputs is None:
                sources = self._sources(node)
                pending.append((ident, sources))
                pending.extend((link.source, None) for link in reversed(tuple(sources.values()))
                               if link is not None and link.source not in planned)
            else:
                order.append((node, inputs))
                planned.add(ident)
        for index, (node, inputs) in enumerate(order):
            check_cancel(context.cancel)
            values = {key: self._output(link.source, link.output) if link is not None else None
                      for key, link in inputs.items()}
            if context.execute and context.node_started is not None:
                context.node_started(JobNode(node.id, node.kind, index, len(order)))
            self._values[node.id] = self._evaluate(node, values)
        return self._output(node_id, output)

    def resolved_value(self, node_id, output=None):
        """Return the stored value or one of its ports without evaluating the graph."""
        return self._values[node_id] if output is None else self._output(node_id, output)

    def _sources(self, node):
        connected = {}
        for port in CATALOG[node.kind].spec.inputs:
            link = self.graph.source(node.id, port.key)
            if link is None and not port.optional:
                raise missing_input(node, port.key)
            connected[port.key] = link
        return connected

    def _output(self, node_id, output):
        ports = CATALOG[self.graph.node(node_id).kind].spec.outputs
        value = self._values[node_id]
        if len(ports) > 1:
            return value[output if output is not None else ports[0].key]
        return value

    def _evaluate(self, node, inputs):
        context, definition = self.context, CATALOG[node.kind]
        if definition.output and (not context.execute or context.destination is None):
            raise ValueError(Message("Запустите экспорт из параметров ноды."))
        result = definition.evaluate(context, node, inputs)
        ports = definition.spec.outputs
        if not ports:
            return result
        if len(ports) == 1:
            values = {ports[0].key: result}
        elif isinstance(result, Mapping) and set(result) == {port.key for port in ports}:
            values = dict(result)
        else:
            raise ValueError(Message("Нода «{0}» не вернула все заявленные выходы.", Message(definition.spec.title)))
        streams = tuple(value for value in inputs.values() if isinstance(value, FrameStream))
        for port in ports:
            value = values[port.key]
            if (not isinstance(value, _OUTPUT_TYPES[port.type])
                    or isinstance(value, FrameStream) and value.kind != port.type):
                raise ValueError(Message("Нода «{0}» вернула данные неверного типа на выходе «{1}».",
                                         Message(definition.spec.title), Message(port.label)))
            if isinstance(value, FrameStream) and streams and not value.sources and all(value is not s for s in streams):
                # Modules can supply a plain reader closure. Capture its input streams for frame sharing.
                values[port.key] = replace(value, sources=streams)
        return values[ports[0].key] if len(ports) == 1 else values
