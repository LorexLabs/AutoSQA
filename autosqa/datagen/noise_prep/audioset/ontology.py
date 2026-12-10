"""AudioSet ontology helpers: parents, descendants, depth, top-level category, names.

``ontology.json`` (github audioset/ontology, CC BY-SA 4.0; downloaded, not shipped) is a flat list of nodes::

    {"id": "/m/09x0r", "name": "Speech", "child_ids": [...], "restrictions": [...]}

Only child links are stored, so parents and depth are derived here.
:meth:`Ontology.ids` (display name or comma-separated alias -> node ids) is what
lets a free-text label be located in the graph.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Iterable
from pathlib import Path

from autosqa.core.errors import ConfigError

__all__ = ["Ontology", "variants"]


class Ontology:
    """The AudioSet DAG loaded from ``ontology.json``."""

    def __init__(self, path: str | Path):
        path = Path(path)
        try:
            nodes = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read the AudioSet ontology: {exc}", source=str(path)) from exc
        if not isinstance(nodes, list) or not all(isinstance(n, dict) and "id" in n and "name" in n for n in nodes):
            raise ConfigError("ontology must be a JSON list of {id, name, child_ids} nodes", source=str(path))
        self.path = path
        self.nodes = {n["id"]: n for n in nodes}
        self.children = {n["id"]: list(n.get("child_ids") or []) for n in nodes}
        self.parents: dict[str, list[str]] = defaultdict(list)
        for nid, kids in self.children.items():
            for k in kids:
                if k in self.nodes:
                    self.parents[k].append(nid)
        self.roots = [nid for nid in self.nodes if not self.parents[nid]]
        self._depth = self._compute_depth()
        self._top = self._compute_top_level()
        self._name2ids: dict[str, set[str]] = defaultdict(set)
        for n in nodes:
            self._name2ids[n["name"].strip().lower()].add(n["id"])
            for piece in n["name"].split(","):  # "Gunshot, gunfire" -> both
                p = piece.strip().lower()
                if p:
                    self._name2ids[p].add(n["id"])

    # --- basics ---
    def name(self, nid: str) -> str:
        n = self.nodes.get(nid)
        return n["name"] if n else nid

    def __contains__(self, nid: object) -> bool:
        return nid in self.nodes

    def __len__(self) -> int:
        return len(self.nodes)

    def _compute_depth(self) -> dict[str, int]:
        """Shortest hop count from any root (BFS); roots = 0."""
        d = {r: 0 for r in self.roots}
        q = deque(self.roots)
        while q:
            cur = q.popleft()
            for k in self.children.get(cur, []):
                if k in self.nodes and k not in d:
                    d[k] = d[cur] + 1
                    q.append(k)
        for nid in self.nodes:  # unreachable (shouldn't happen) -> depth 0
            d.setdefault(nid, 0)
        return d

    def depth(self, nid: str) -> int:
        return self._depth.get(nid, 0)

    def _compute_top_level(self) -> dict[str, str]:
        """Map every node to the root it descends from (first root reached upward).
        A few nodes have multiple parents; BFS from roots gives a stable choice."""
        top: dict[str, str] = {}
        for r in self.roots:
            q = deque([r])
            while q:
                cur = q.popleft()
                for k in self.children.get(cur, []):
                    if k in self.nodes and k not in top:
                        top[k] = r
                        q.append(k)
            top[r] = r
        return top

    def top_level(self, nid: str) -> str:
        return self.name(self._top.get(nid, nid))

    def ancestors(self, nid: str, include_self: bool = False) -> set[str]:
        """Full ancestor closure of one node. The ontology is a DAG (a node can have
        several parents), so this walks every upward path, not one chain."""
        out: set[str] = set()
        q = deque([nid])
        if include_self and nid in self.nodes:
            out.add(nid)
        while q:
            cur = q.popleft()
            for p in self.parents.get(cur, []):
                if p not in out:
                    out.add(p)
                    q.append(p)
        return out

    def descendants(self, root_ids: Iterable[str], include_self: bool = True) -> set[str]:
        """All ids under any of root_ids (used to drop the Speech branch)."""
        out: set[str] = set()
        q: deque[str] = deque()
        for r in root_ids:
            if r in self.nodes:
                if include_self:
                    out.add(r)
                q.append(r)
        while q:
            cur = q.popleft()
            for k in self.children.get(cur, []):
                if k in self.nodes and k not in out:
                    out.add(k)
                    q.append(k)
        return out

    def deepest(self, mids: Iterable[str]) -> str | None:
        """Most specific label among a clip's mids. FSD50K ships the full ancestor
        chain per clip, so the deepest node is the actual leaf. Ties -> stable by id."""
        cand = [m for m in mids if m in self.nodes]
        if not cand:
            return None
        return sorted(cand, key=lambda m: (-self.depth(m), m))[0]

    def ids(self, name: str) -> set[str]:
        """Node ids whose display name, or one of its comma-separated pieces, equals ``name`` (case-insensitive)."""
        return set(self._name2ids.get((name or "").strip().lower(), ()))


def variants(display_name: str, drop: Iterable[str] = ()) -> list[str]:
    """AudioSet names are comma-joined synonyms ("Walk, footsteps"). Split them into
    surface forms; drop jargon variants."""
    dropped = {d.lower() for d in drop}
    out = []
    for p in display_name.split(","):
        p = p.strip()
        if p and p.lower() not in dropped:
            out.append(p)
    return out or [display_name.strip()]
