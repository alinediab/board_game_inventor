"""Streamlit presentation for the recorded LangChain messages."""
from __future__ import annotations

import streamlit as st

TYPE_COLORS = {
    "SYSTEM": "violet", "HUMAN": "blue", "AI (response)": "cyan",
    "AI (tool request)": "orange", "TOOL (result)": "green", "AI (structured)": "red",
}


def render_message_inspector(records: list[dict], *, dry_run: bool) -> None:
    st.subheader("Message Inspector")
    st.caption("Scripted dry run · LangChain messages from the test model" if dry_run else
               "Live run · LangChain messages in execution order")
    if not records:
        st.info("Agent messages will appear here after generation.")
        return

    agents = sorted({record["agent"] for record in records})
    iterations = sorted({record["iteration"] for record in records})
    kinds = sorted({record["kind"] for record in records})
    a, b, c = st.columns(3)
    selected_agents = a.multiselect("Agents", agents)
    selected_iterations = b.multiselect("Iterations", iterations)
    selected_kinds = c.multiselect("Message types", kinds)
    st.caption("Leave a filter empty to show all values.")

    results = {(r["agent"], r["iteration"], r["sequence"]): r for r in records
               if r["kind"] == "TOOL (result)" and "sequence" in r}
    for index, record in enumerate(records, 1):
        agent, iteration, kind = record["agent"], record["iteration"], record["kind"]
        if ((selected_agents and agent not in selected_agents)
                or (selected_iterations and iteration not in selected_iterations)
                or (selected_kinds and kind not in selected_kinds)):
            continue
        color = TYPE_COLORS.get(kind, "gray")
        label = f"#{index} · Iteration {iteration} · {agent} · :{color}[{kind}] · `{record['class']}`"
        with st.expander(label):
            if record.get("message_id"):
                st.text(f"Message ID · {record['message_id']}")
            st.caption("Message content")
            st.text(record["content"] or "(empty)")
            if record["tool_call_id"] is not None:
                st.text(f"Tool result · {record['tool_name'] or 'Unknown tool'} · ID {record['tool_call_id']}")
                if "request_sequence" in record:
                    st.caption(f"Request #{record['request_sequence']} in this agent run")
                if "tool_arguments" in record:
                    st.caption("Request arguments")
                    st.json(record["tool_arguments"] if record["tool_arguments"] is not None else {})
            for call in record["tool_calls"]:
                call_type = "Output schema" if kind == "AI (structured)" else "Tool request"
                st.text(f"{call_type} · {call['name'] or 'Unknown'} · ID {call['id'] or 'Unavailable'}")
                st.caption("Arguments")
                st.json(call["args"] if call["args"] is not None else {})
                result = results.get((agent, iteration, call.get("result_sequence")))
                if result:
                    st.caption(f"Corresponding tool result · ID {result['tool_call_id']}")
                    st.text(result["content"] or "(empty)")
            if structured := record.get("structured_output"):
                if structured["parsed"] is not None:
                    st.caption(f"Parsed Pydantic output · {structured['schema']}")
                    st.json(structured["parsed"])
                if structured["error"]:
                    st.caption("Parsing or validation error")
                    st.text(structured["error"])
