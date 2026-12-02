"""Automatic top-to-bottom placement for the graph's vertical view."""

from collections import defaultdict, deque


def vertical_positions(graph, sizes):
    """Place dependencies above their consumers and keep wide layers in two columns."""
    parents, children = defaultdict(list), defaultdict(list)
    for link in graph.links:
        parents[link.target].append(link.source)
        children[link.source].append(link.target)

    incoming = {node.id: len(parents[node.id]) for node in graph.nodes}
    ranks = dict.fromkeys(incoming, 0)
    ready = deque(ident for ident, total in incoming.items() if total == 0)
    while ready:
        ident = ready.popleft()
        for child in children[ident]:
            ranks[child] = max(ranks[child], ranks[ident] + 1)
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)

    layers = defaultdict(list)
    for node in graph.nodes:
        layers[ranks[node.id]].append(node)

    positions = {}
    y = 0.
    horizontal_gap, vertical_gap = 52., 68.
    for rank in sorted(layers):
        def lane(node):
            centers = [positions[parent][0] + sizes[parent][0] / 2 for parent in parents[node.id]]
            return (sum(centers) / len(centers) if centers else node.y, node.x, node.id)

        ordered = sorted(layers[rank], key=lane)
        for start in range(0, len(ordered), 2):
            row = ordered[start:start + 2]
            extent = sum(sizes[node.id][0] for node in row) + (len(row) - 1) * horizontal_gap
            x = -extent / 2
            for node in row:
                positions[node.id] = node.vertical_position or (x, y)
                x += sizes[node.id][0] + horizontal_gap
            y += max(sizes[node.id][1] for node in row) + vertical_gap
    return positions
