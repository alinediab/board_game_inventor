"""
Export the compiled LangGraph as Mermaid text and a PNG (Graphviz `dot`).

    python -m graph.diagram         # writes docs/langgraph_architecture.{mmd,dot,png}

Nodes and edges are read from the *compiled* graph (graph.get_graph()), so the
diagram always matches the code. Edge labels for conditional edges come from
the routing table in graph/routing.py.
"""
from __future__ import annotations

import shutil
import subprocess

import config
from agents.common import Deps
from graph.workflow import build_graph

EDGE_LABELS = {
    ("rules_lawyer", "simulator"): "valid", ("rules_lawyer", "designer"): "invalid",
    ("rules_lawyer", "finalize"): "invalid, budget used",
    ("simulator", "balance_analyst"): "ok", ("simulator", "designer"): "engine error",
    ("simulator", "finalize"): "error, budget used",
    ("balance_analyst", "fun_critic"): "balanced", ("balance_analyst", "designer"): "unbalanced",
    ("balance_analyst", "finalize"): "unbalanced, budget used",
    ("fun_critic", "finalize"): "fun >= min OR budget used", ("fun_critic", "designer"): "fun < min",
    ("designer", "rules_lawyer"): "RuleSet", ("designer", "finalize"): "repeated LLM failure",
    ("finalize", "rulebook_writer"): "best valid game", ("finalize", "__end__"): "no valid game",
}
STYLE = {
    "designer": ("Game Designer\n(LLM + design RAG,\nmechanics catalogue)", "#dbe8f8"),
    "rules_lawyer": ("Rules Lawyer\n(LLM + rule validation\ntool)", "#dbe8f8"),
    "simulator": ("Game Simulator\n(Python engine, no LLM:\nrandom / greedy / MCTS)", "#e6e5e0"),
    "balance_analyst": ("Balance Analyst\n(LLM + balance stats,\nmatchups, balance RAG)", "#dbe8f8"),
    "fun_critic": ("Fun Critic\n(LLM + fun metrics,\nengagement RAG)", "#dbe8f8"),
    "finalize": ("Finalize\n(select best valid\nversion, no LLM)", "#e6e5e0"),
    "rulebook_writer": ("Rulebook Writer\n(LLM + rules reference,\nexample game, RAG)", "#dbe8f8"),
    "__start__": ("START", "#ffffff"), "__end__": ("END", "#ffffff"),
}


def to_dot(g) -> str:
    lines = ['digraph G {', '  rankdir=TB; nodesep=0.5; ranksep=0.45;',
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#52514e"];',
             '  edge [fontname="Helvetica", fontsize=9, color="#52514e", fontcolor="#52514e"];']
    for nid in g.nodes:
        label, fill = STYLE.get(nid, (nid, "#ffffff"))
        shape = ', shape=oval' if nid.startswith("__") else ""
        lines.append(f'  "{nid}" [label="{label}", fillcolor="{fill}"{shape}];')
    for e in g.edges:
        lab = EDGE_LABELS.get((e.source, e.target), "")
        style = ', style=dashed' if e.conditional else ""
        lines.append(f'  "{e.source}" -> "{e.target}" [label="{lab}"{style}];')
    lines.append("}")
    return "\n".join(lines)


def main():
    graph = build_graph(Deps(model_factory=lambda a: None))
    g = graph.get_graph()
    out = config.ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "langgraph_architecture.mmd").write_text(g.draw_mermaid())
    dot = to_dot(g)
    (out / "langgraph_architecture.dot").write_text(dot)
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", str(out / "langgraph_architecture.png")],
                       input=dot.encode(), check=True)
        print(f"wrote {out / 'langgraph_architecture.png'}")
    else:
        print("Graphviz `dot` not found: wrote .mmd and .dot only (paste the .mmd into https://mermaid.live)")
    print(f"{len(g.nodes)} nodes, {len(g.edges)} edges ({sum(e.conditional for e in g.edges)} conditional)")


if __name__ == "__main__":
    main()
