"""Interactive MCTS tree visualization using PyVis HTML export."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pyvis.network import Network

from infertsa.config import settings
from infertsa.mcts.tree import Tree
from infertsa.storage.db import get_nodes


def _color_for_value(value: float) -> str:
    """Return hex color corresponding to search node value."""
    if value >= 1.0:
        return "#2ecc71"  # Emerald green (solve)
    elif value >= 0.75:
        return "#27ae60"  # Green
    elif value >= 0.5:
        return "#3498db"  # Blue
    elif value >= 0.25:
        return "#9b59b6"  # Purple
    elif value > 0.0:
        return "#f39c12"  # Amber/Orange
    else:
        return "#e74c3c"  # Coral red


def _action_label(action_data: Any) -> str:
    """Extract a concise readable label from action data."""
    if not action_data:
        return "Root"
    if isinstance(action_data, str):
        try:
            action_dict = json.loads(action_data)
        except json.JSONDecodeError:
            return action_data[:24]
    elif isinstance(action_data, dict):
        action_dict = action_data
    else:
        return str(action_data)[:24]

    name = action_dict.get("name", "action")
    args = action_dict.get("args", {})
    if not args:
        return name

    # Summarize key argument
    first_arg = next(iter(args.values()))
    str_arg = str(first_arg)
    if len(str_arg) > 16:
        str_arg = str_arg[:13] + "..."
    return f"{name}({str_arg})"


def export_html(
    run_id: str,
    db_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Export an interactive PyVis HTML tree visualization from SQLite node records.

    Args:
        run_id: Search run identifier.
        db_path: Optional custom path to SQLite database.
        output_path: Optional custom path to target HTML file.

    Returns:
        Path: Destination path of the generated HTML visualization.
    """
    nodes = get_nodes(run_id, db_path=db_path)
    if output_path is None:
        target_dir = settings.RUNS_DIR / run_id
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / "tree.html"
    else:
        out_file = output_path
        out_file.parent.mkdir(parents=True, exist_ok=True)

    net = Network(
        directed=True,
        height="850px",
        width="100%",
        bgcolor="#181926",
        font_color="#cad3f5",
    )

    # Configure physics for tree visualization
    net.set_options(
        """
        {
          "physics": {
            "hierarchicalRepulsion": {
              "centralGravity": 0.0,
              "springLength": 100,
              "springConstant": 0.01,
              "nodeDistance": 120,
              "damping": 0.09
            },
            "solver": "hierarchicalRepulsion"
          },
          "layout": {
            "hierarchical": {
              "enabled": true,
              "direction": "UD",
              "sortMethod": "directed"
            }
          }
        }
        """
    )

    for n in nodes:
        node_id = str(n.get("id"))
        parent_id = n.get("parent_id")
        action_json = n.get("action_json")
        visits = int(n.get("visits", 0))
        value = float(n.get("value", 0.0))
        depth = int(n.get("depth", 0))

        label = _action_label(action_json)
        color = _color_for_value(value)
        size = 14 + min(visits * 3, 30)

        # Build tooltip title
        title_lines = [
            f"<b>Node ID:</b> {node_id[:8]}...",
            f"<b>Depth:</b> {depth}",
            f"<b>Visits:</b> {visits}",
            f"<b>Value (Reward):</b> {value:.3f}",
            f"<b>Action:</b> {action_json}",
        ]
        title = "<br>".join(title_lines)

        net.add_node(
            node_id,
            label=f"{label}\n(V:{value:.2f}, N:{visits})",
            title=title,
            color=color,
            size=size,
            shape="dot",
        )

        if parent_id and any(str(x.get("id")) == str(parent_id) for x in nodes):
            net.add_edge(str(parent_id), node_id)

    net.write_html(str(out_file))
    return out_file


def export_tree_to_html(
    tree: Tree,
    run_id: str,
    output_path: Optional[Path] = None,
) -> Path:
    """Export an in-memory search Tree directly to interactive PyVis HTML.

    Args:
        tree: In-memory MCTS tree.
        run_id: Search run identifier.
        output_path: Optional destination HTML path.

    Returns:
        Path: Destination path of the generated HTML visualization.
    """
    if output_path is None:
        target_dir = settings.RUNS_DIR / run_id
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / "tree.html"
    else:
        out_file = output_path
        out_file.parent.mkdir(parents=True, exist_ok=True)

    net = Network(
        directed=True,
        height="850px",
        width="100%",
        bgcolor="#181926",
        font_color="#cad3f5",
    )

    net.set_options(
        """
        {
          "physics": {
            "hierarchicalRepulsion": {
              "nodeDistance": 120
            },
            "solver": "hierarchicalRepulsion"
          },
          "layout": {
            "hierarchical": {
              "enabled": true,
              "direction": "UD",
              "sortMethod": "directed"
            }
          }
        }
        """
    )

    for node in tree.nodes.values():
        label = "Root" if node.action_taken is None else _action_label(node.action_taken.model_dump())
        color = _color_for_value(node.value)
        size = 14 + min(node.visits * 3, 30)

        action_str = node.action_taken.model_dump_json() if node.action_taken else "Root Node"
        title = (
            f"<b>Node:</b> {node.id[:8]}...<br>"
            f"<b>Depth:</b> {node.depth}<br>"
            f"<b>Visits:</b> {node.visits}<br>"
            f"<b>Value:</b> {node.value:.3f}<br>"
            f"<b>Action:</b> {action_str}"
        )

        net.add_node(
            node.id,
            label=f"{label}\n(V:{node.value:.2f}, N:{node.visits})",
            title=title,
            color=color,
            size=size,
            shape="dot",
        )

        if node.parent is not None:
            net.add_edge(node.parent.id, node.id)

    net.write_html(str(out_file))
    return out_file
