"""Retrieval helpers that need no LLM or embedding libraries (unit-testable)."""


def _meta(node):
    return getattr(node, "metadata", None) or {}


def find_cover_node(nodes, file_name):
    """First chunk of page 1 for `file_name`, or None.

    `nodes` are index nodes with .metadata (file_name, page_label) and
    optionally .start_char_idx; when page 1 split into several chunks,
    the one starting earliest is the cover.
    """
    candidates = [
        n for n in nodes
        if _meta(n).get("file_name") == file_name
        and str(_meta(n).get("page_label", "")) == "1"
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda n: getattr(n, "start_char_idx", None) or 0)


def add_cover(results, cover, make_result):
    """Append the cover chunk to retrieval results unless already present.

    `results` are NodeWithScore-like objects (with .node.node_id);
    `make_result(cover)` wraps the cover node the same way.
    """
    if cover is None:
        return list(results)
    if any(r.node.node_id == cover.node_id for r in results):
        return list(results)
    return list(results) + [make_result(cover)]
