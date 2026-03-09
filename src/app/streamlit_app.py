"""Streamlit dashboard for the Engineering Knowledge Graph platform."""

import httpx
import streamlit as st
from pyvis.network import Network

from src.config import settings

API_BASE_URL = settings.api_base_url

TYPE_COLORS = {
    "concept": "#0072B2",
    "device": "#D55E00",
    "parameter": "#009E73",
    "experiment": "#E69F00",
    "equation": "#CC79A7",
    "research_paper": "#56B4E9",
    "author": "#8C6D46",
    "optimization_approach": "#F0E442",
    "computational_tool": "#332288",
    "material": "#88CCEE",
    "design_metric": "#CC6677",
    "unknown": "#888888",
}

TYPE_ICONS = {
    "concept": "atom",
    "device": "cpu",
    "parameter": "sliders",
    "experiment": "flask",
    "equation": "sigma",
    "research_paper": "file-text",
    "author": "user",
    "optimization_approach": "target",
    "computational_tool": "terminal",
    "material": "layers",
    "design_metric": "bar-chart-2",
}


def _api_get(path: str, params: dict | None = None, timeout: int = 30):
    """Helper: GET request to the API. Returns JSON or None."""
    try:
        r = httpx.get(f"{API_BASE_URL}{path}", params=params, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except httpx.ConnectError:
        return None
    return None


def _api_post(path: str, params: dict | None = None, timeout: int = 120):
    """Helper: POST request to the API. Returns JSON or None."""
    try:
        r = httpx.post(f"{API_BASE_URL}{path}", params=params, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except httpx.ConnectError:
        return None
    return None


def main():
    st.set_page_config(
        page_title="Proxima Fusion — Knowledge Graph",
        page_icon="PF",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --- Custom CSS ---
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    .block-container { padding-top: 2rem; max-width: 1280px; }

    .main-header {
        background: #F2F1EE;
        border: 1px solid #DEDCD6;
        border-radius: 6px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        color: #1C1917;
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, #0072B2, #009E73, #E69F00);
    }
    .main-header h1 {
        font-family: 'STIX Two Text', 'Times New Roman', serif;
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .main-header p {
        font-family: 'STIX Two Text', 'Georgia', serif;
        font-size: 0.95rem;
        color: #57534E;
        margin: 0;
        line-height: 1.65;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid #DEDCD6;
        border-radius: 6px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        border-top: 2px solid #DEDCD6;
    }
    .metric-card .value {
        font-family: 'STIX Two Text', serif;
        font-size: 2rem;
        font-weight: 700;
        color: #1C1917;
    }
    .metric-card .label {
        font-family: 'Inter', sans-serif;
        font-size: 0.72rem;
        color: #A8A29E;
        font-variant: small-caps;
        text-transform: lowercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }

    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
    }
    .status-on { background: rgba(46,125,50,0.12); color: #2E7D32; }
    .status-off { background: rgba(185,28,28,0.12); color: #B91C1C; }

    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-right: 16px;
        margin-bottom: 6px;
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem;
        color: #57534E;
    }
    .legend-dot {
        width: 12px; height: 12px;
        border-radius: 50%;
        display: inline-block;
    }

    .source-card {
        background: #FFFFFF;
        border: 1px solid #DEDCD6;
        border-left: 3px solid #C8C5BC;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .source-card .score {
        font-family: 'JetBrains Mono', monospace;
        color: #1C1917;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .source-card .filename {
        font-family: 'JetBrains Mono', monospace;
        color: #A8A29E;
        font-size: 0.72rem;
    }
    .source-card .text {
        font-family: 'STIX Two Text', serif;
        color: #57534E;
        font-size: 0.82rem;
        line-height: 1.6;
        margin-top: 0.5rem;
    }

    .graph-entity {
        background: #FFFFFF;
        border: 1px solid #DEDCD6;
        border-radius: 6px;
        padding: 0.6rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }
    .graph-entity .name { font-family: 'STIX Two Text', serif; color: #1C1917; font-weight: 600; }
    .graph-entity .rel { color: #A8A29E; }

    div[data-testid="stSidebar"] {
        background: #F2F1EE;
        border-right: 1px solid #DEDCD6;
    }

    .pipeline-step {
        background: #FFFFFF;
        border-left: 3px solid #1C1917;
        border-radius: 0 6px 6px 0;
        padding: 0.6rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.82rem;
        color: #57534E;
        font-family: 'Inter', sans-serif;
    }
    .pipeline-step strong { color: #1C1917; }

    /* Respect Streamlit dark mode */
    @media (prefers-color-scheme: dark) {
        .main-header { background: #252421; border-color: #3D3A35; color: #E7E5E0; }
        .main-header h1 { color: #E7E5E0; }
        .main-header p { color: #A8A29E; }
        .main-header::before { background: linear-gradient(90deg, #4DA6D9, #33B889, #F0B840); }
        .metric-card { background: #1A1918; border-color: #3D3A35; border-top-color: #3D3A35; }
        .metric-card .value { color: #E7E5E0; }
        .metric-card .label { color: #78716C; }
        .source-card { background: #1A1918; border-color: #3D3A35; border-left-color: #524F48; }
        .source-card .score { color: #E7E5E0; }
        .source-card .text { color: #A8A29E; }
        .graph-entity { background: #1A1918; border-color: #3D3A35; }
        .graph-entity .name { color: #E7E5E0; }
        .graph-entity .rel { color: #78716C; }
        .pipeline-step { background: #1A1918; border-left-color: #E7E5E0; color: #A8A29E; }
        .pipeline-step strong { color: #E7E5E0; }
        div[data-testid="stSidebar"] { background: #1A1918; border-color: #3D3A35; }
    }
    </style>
    """, unsafe_allow_html=True)

    # --- Header ---
    st.markdown("""
    <div class="main-header">
        <h1>Living Engineering Handbook</h1>
        <p>Always-current knowledge base powered by Google Drive, Slack, and AI extraction</p>
    </div>
    """, unsafe_allow_html=True)

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("""
        <div style="padding: 0.5rem 0 1rem 0; border-bottom: 1px solid #DEDCD6; margin-bottom: 1rem;">
            <div style="font-family: 'STIX Two Text', serif; font-size: 1.1rem; font-weight: 700; color: #1C1917;">
                Knowledge Graph
            </div>
            <div style="font-family: 'Inter', sans-serif; font-size: 0.7rem; color: #A8A29E; letter-spacing: 1px; text-transform: uppercase;">
                Proxima Fusion &middot; Stellarator Research
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("### System Status")
        health = _api_get("/health")
        if health:
            services = health.get("services", {})
            cols = st.columns(2)
            for i, (name, label) in enumerate([
                ("neo4j", "Neo4j"),
                ("vector_store", "Vectors"),
                ("query_engine", "Query"),
                ("vertex_ai", "Vertex AI"),
                ("google_drive_enabled", "Drive"),
                ("slack_enabled", "Slack"),
            ]):
                on = services.get(name, False)
                badge = "status-on" if on else "status-off"
                text = "Online" if on else "Offline"
                cols[i % 2].markdown(
                    f'<span class="status-badge {badge}">{label}: {text}</span>',
                    unsafe_allow_html=True,
                )

            stats = services.get("neo4j_stats", {})
            vec_count = services.get("vector_store_count", 0)
            st.caption(
                f"Graph: {stats.get('nodes', 0)} nodes, "
                f"{stats.get('relationships', 0)} edges | "
                f"Vectors: {vec_count} chunks"
            )
        else:
            st.error("API not reachable")

        st.markdown("---")

        # Ingest
        st.markdown("### Document Ingestion")
        if st.button("Ingest Sample Documents", type="primary", use_container_width=True):
            with st.spinner("Running pipeline..."):
                result = _api_post("/ingest")
                if result:
                    st.success(
                        f"{result['documents_loaded']} docs / "
                        f"{result['entities_extracted']} entities / "
                        f"{result['relationships_extracted']} relationships"
                    )
                    agent = result.get("agent_summary")
                    if agent and agent.get("actions"):
                        st.caption("Agent actions:")
                        for action in agent["actions"]:
                            st.caption(f"  {action}")
                    st.rerun()
                else:
                    st.error("Ingestion failed")

        st.markdown("---")

        # Pipeline explanation
        st.markdown("### Pipeline")
        steps = [
            ("Source Watchers", "Drive + Slack monitoring"),
            ("Document Loading", "PDF/text extraction"),
            ("Semantic Chunking", "Overlap-based splitting"),
            ("Entity Extraction", "LLM-powered NER"),
            ("Graph Construction", "Neo4j MERGE"),
            ("Vector Indexing", "ChromaDB embeddings"),
            ("Agent Review", "Dedup & merge"),
        ]
        for title, desc in steps:
            st.markdown(
                f'<div class="pipeline-step"><strong>{title}</strong> &mdash; {desc}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Legend
        st.markdown("### Entity Types")
        legend_html = ""
        for etype, color in TYPE_COLORS.items():
            if etype == "unknown":
                continue
            legend_html += (
                f'<div class="legend-item">'
                f'<span class="legend-dot" style="background:{color}"></span>'
                f'{etype}</div>'
            )
        st.markdown(legend_html, unsafe_allow_html=True)

    # --- Main content ---
    tab_graph, tab_query, tab_explore, tab_activity = st.tabs([
        "Knowledge Graph",
        "Ask Questions",
        "Entity Explorer",
        "Ingestion Activity",
    ])

    with tab_graph:
        _render_graph_tab()

    with tab_query:
        _render_query_tab()

    with tab_explore:
        _render_explore_tab()

    with tab_activity:
        _render_activity_tab()


def _render_graph_tab():
    """Full interactive graph visualization."""
    col_search, col_filter = st.columns([2, 3])
    with col_search:
        search = st.text_input(
            "Search entities",
            placeholder="e.g., stellarator, plasma confinement",
            label_visibility="collapsed",
        )
    with col_filter:
        active_types = st.multiselect(
            "Filter types",
            options=[t for t in TYPE_COLORS if t != "unknown"],
            default=[t for t in TYPE_COLORS if t != "unknown"],
            label_visibility="collapsed",
        )

    if search:
        data = _api_get("/graph/search", params={"q": search})
        if not data:
            st.warning("No results or API unavailable.")
            return
        nodes, edges = _parse_search_results(data)
    else:
        data = _api_get("/graph")
        if not data:
            st.info("Connect to the API to see the knowledge graph.")
            return
        nodes = data.get("nodes", [])
        edges = data.get("edges", [])

    if not nodes:
        st.info("No entities yet. Use the sidebar to ingest documents.")
        return

    # Filter
    filtered_nodes = [n for n in nodes if n.get("type", "unknown") in active_types]
    filtered_names = {n["name"] for n in filtered_nodes}
    filtered_edges = [
        e for e in edges
        if e.get("source") in filtered_names and e.get("target") in filtered_names
    ]

    # Metrics
    type_counts = {}
    for n in filtered_nodes:
        t = n.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    cols = st.columns(min(len(type_counts) + 2, 7))
    cols[0].markdown(
        f'<div class="metric-card"><div class="value">{len(filtered_nodes)}</div>'
        f'<div class="label">Entities</div></div>',
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        f'<div class="metric-card"><div class="value">{len(filtered_edges)}</div>'
        f'<div class="label">Relationships</div></div>',
        unsafe_allow_html=True,
    )
    for i, (t, count) in enumerate(sorted(type_counts.items())):
        if i + 2 < len(cols):
            color = TYPE_COLORS.get(t, "#888888")
            cols[i + 2].markdown(
                f'<div class="metric-card">'
                f'<div class="value" style="color:{color}">{count}</div>'
                f'<div class="label">{t}s</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")

    # Build graph
    net = Network(
        height="650px",
        width="100%",
        bgcolor="#FAFAF8",
        font_color="#1C1917",
        directed=True,
    )
    net.barnes_hut(
        gravity=-2500,
        central_gravity=0.30,
        spring_length=180,
        spring_strength=0.02,
        damping=0.12,
    )
    net.set_options("""{
        "interaction": {
            "hover": true,
            "tooltipDelay": 150,
            "zoomView": true,
            "dragView": true,
            "keyboard": {"enabled": true}
        },
        "physics": {
            "stabilization": {"iterations": 100}
        }
    }""")

    for node in filtered_nodes:
        ntype = node.get("type", "unknown")
        color = TYPE_COLORS.get(ntype, "#888888")
        # Size by connection count
        conn_count = sum(
            1 for e in filtered_edges
            if e.get("source") == node["name"] or e.get("target") == node["name"]
        )
        size = 14 + min(conn_count * 3, 20)

        net.add_node(
            node["name"],
            label=node["name"],
            color={
                "background": color,
                "border": color,
                "highlight": {"background": "#FAFAF8", "border": color},
            },
            title=f"<b>{node['name']}</b><br>Type: {ntype}<br>Connections: {conn_count}",
            size=size,
            font={"size": 11, "color": "#1C1917", "face": "Inter, sans-serif",
                  "strokeWidth": 2, "strokeColor": "#FAFAF8"},
            borderWidth=2,
            shadow={"enabled": False},
        )

    for edge in filtered_edges:
        rel = edge.get("relation", "related_to")
        net.add_edge(
            edge["source"],
            edge["target"],
            title=rel,
            label=rel,
            color={"color": "#C8C5BC", "highlight": "#57534E"},
            font={"size": 7, "color": "#A8A29E", "face": "Inter, sans-serif", "strokeWidth": 0},
            width=1,
            arrows={"to": {"enabled": True, "scaleFactor": 0.35}},
            smooth={"type": "continuous", "roundness": 0.15},
        )

    html = net.generate_html()
    # Fix background color in generated HTML
    html = html.replace(
        "border: 1px solid lightgray;",
        "border: 1px solid #DEDCD6; border-radius: 6px;"
    )
    st.components.v1.html(html, height=670, scrolling=False)


def _render_query_tab():
    """Question-answering interface."""
    st.markdown("#### Ask a question about your ingested documents")

    # Example chips
    examples = [
        "What experiments relate to plasma confinement?",
        "What parameters influence magnetic stability?",
        "How does W7-X optimize the magnetic field?",
        "What is the relationship between turbulence and energy transport?",
    ]
    cols = st.columns(2)
    selected = None
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            selected = ex

    question = st.text_input(
        "Your question",
        value=selected or "",
        placeholder="Type a question about plasma physics, stellarators, confinement...",
        label_visibility="collapsed",
    )

    if question:
        with st.spinner("Searching documents and graph..."):
            result = _api_get("/query", params={"q": question}, timeout=60)

        if not result:
            st.error("Query failed. Check that the API is running.")
            return

        # Answer
        answer = result.get("answer", "")
        st.markdown("---")
        st.markdown("#### Answer")
        st.markdown(answer)

        # Sources and graph context side by side
        col_src, col_graph = st.columns(2)

        with col_src:
            sources = result.get("sources", [])
            if sources:
                st.markdown(f"#### Sources ({len(sources)} chunks)")
                for s in sources:
                    score = s.get("score", 0)
                    filename = s.get("metadata", {}).get("filename", "unknown")
                    text = s.get("text", "")[:300]
                    score_pct = f"{score:.0%}"
                    st.markdown(
                        f'<div class="source-card">'
                        f'<span class="score">{score_pct} match</span> '
                        f'<span class="filename">&mdash; {filename}</span>'
                        f'<div class="text">{text}...</div></div>',
                        unsafe_allow_html=True,
                    )

        with col_graph:
            graph_ctx = result.get("graph_context", [])
            if graph_ctx:
                st.markdown(f"#### Graph Context ({len(graph_ctx)} entities)")
                for item in graph_ctx:
                    name = item.get("name", "?")
                    etype = item.get("type", "unknown")
                    neighbors = item.get("neighbors", [])
                    color = TYPE_COLORS.get(etype, "#888888")
                    rels_html = ""
                    for n in neighbors[:6]:
                        rels_html += (
                            f'<span class="rel">{n.get("relation", "?")} &rarr; '
                            f'{n.get("name", "?")}</span><br>'
                        )
                    st.markdown(
                        f'<div class="graph-entity">'
                        f'<span class="legend-dot" style="background:{color}; '
                        f'width:8px; height:8px; display:inline-block; border-radius:50%; '
                        f'margin-right:6px;"></span>'
                        f'<span class="name">{name}</span> '
                        f'<span class="rel">({etype})</span><br>'
                        f'{rels_html}</div>',
                        unsafe_allow_html=True,
                    )


def _render_explore_tab():
    """Entity explorer with details."""
    data = _api_get("/graph")
    if not data or not data.get("nodes"):
        st.info("No entities yet. Ingest documents first.")
        return

    nodes = data["nodes"]
    edges = data["edges"]

    # Group by type
    by_type: dict[str, list] = {}
    for n in nodes:
        t = n.get("type", "unknown")
        by_type.setdefault(t, []).append(n)

    selected_type = st.selectbox(
        "Entity type",
        options=sorted(by_type.keys()),
        format_func=lambda x: f"{x.title()} ({len(by_type.get(x, []))})",
    )

    if selected_type:
        type_nodes = by_type[selected_type]
        cols = st.columns(3)

        for i, node in enumerate(type_nodes):
            name = node["name"]
            # Find connections
            connections = [
                e for e in edges
                if e.get("source") == name or e.get("target") == name
            ]

            with cols[i % 3]:
                color = TYPE_COLORS.get(selected_type, "#888888")
                conn_html = ""
                for c in connections[:5]:
                    if c["source"] == name:
                        conn_html += f"&rarr; <b>{c['target']}</b> ({c['relation']})<br>"
                    else:
                        conn_html += f"&larr; <b>{c['source']}</b> ({c['relation']})<br>"

                if not conn_html:
                    conn_html = "<em style='color:#A8A29E'>No connections</em>"

                st.markdown(
                    f'<div style="background:#FFFFFF; border:1px solid #DEDCD6; '
                    f'border-radius:6px; padding:1rem 1.25rem; margin-bottom:0.75rem; '
                    f'border-top: 3px solid {color};">'
                    f'<div style="font-family: STIX Two Text, serif; font-weight:600; color:#1C1917; font-size:0.95rem; '
                    f'margin-bottom:0.5rem;">{name}</div>'
                    f'<div style="font-size:0.8rem; color:#57534E; line-height:1.6;">'
                    f'{conn_html}</div></div>',
                    unsafe_allow_html=True,
                )


SOURCE_TYPE_LABELS = {
    "drive": "Google Drive",
    "slack": "Slack",
    "upload": "Upload",
}

STATUS_COLORS = {
    "completed": "#2E7D32",
    "processing": "#D97706",
    "failed": "#B91C1C",
    "pending": "#A8A29E",
}


def _render_activity_tab():
    """Show recent ingestion activity — what documents were ingested, from where, and when."""
    st.markdown("#### Ingestion Activity")
    st.caption("Live feed of documents entering the knowledge base from all sources")

    data = _api_get("/ingestion/status", params={"limit": 30})
    if not data:
        st.info(
            "No ingestion activity yet, or the ingestion tracker is not available. "
            "Ingest some documents or enable Google Drive / Slack watchers."
        )
        return

    recent = data.get("recent", [])
    if not recent:
        st.info("No documents have been ingested yet.")
        return

    # Summary metrics
    source_counts = {}
    status_counts = {}
    for doc in recent:
        src = doc.get("source_type", "upload")
        source_counts[src] = source_counts.get(src, 0) + 1
        status = doc.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    cols = st.columns(len(source_counts) + 1)
    cols[0].markdown(
        f'<div class="metric-card"><div class="value">{len(recent)}</div>'
        f'<div class="label">Total Documents</div></div>',
        unsafe_allow_html=True,
    )
    for i, (src, count) in enumerate(sorted(source_counts.items())):
        label = SOURCE_TYPE_LABELS.get(src, src)
        cols[i + 1].markdown(
            f'<div class="metric-card"><div class="value">{count}</div>'
            f'<div class="label">From {label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # Activity list
    for doc in recent:
        source_type = doc.get("source_type", "upload")
        status = doc.get("status", "unknown")
        filename = doc.get("filename", "unknown")
        entity_count = doc.get("entity_count", 0)
        rel_count = doc.get("relationship_count", 0)
        updated = doc.get("updated_at", "")
        error = doc.get("error_message")

        source_label = SOURCE_TYPE_LABELS.get(source_type, source_type)
        status_color = STATUS_COLORS.get(status, "#A8A29E")

        error_html = ""
        if error:
            error_html = (
                f'<div style="color:#B91C1C; font-size:0.8rem; margin-top:0.3rem;">'
                f'{error[:200]}</div>'
            )

        st.markdown(
            f'<div class="source-card">'
            f'<span class="score">{filename}</span> '
            f'<span class="filename">&mdash; {source_label}</span>'
            f'<span style="float:right; color:{status_color}; font-weight:600; '
            f'font-size:0.8rem;">{status}</span>'
            f'<div class="text">'
            f'{entity_count} entities, {rel_count} relationships'
            f'{f" &mdash; {updated}" if updated else ""}'
            f'</div>'
            f'{error_html}'
            f'</div>',
            unsafe_allow_html=True,
        )


def _parse_search_results(data: dict) -> tuple[list, list]:
    """Parse search API response into nodes and edges."""
    nodes = []
    edges = []
    seen = set()
    for result in data.get("results", []):
        name = result["name"]
        if name not in seen:
            nodes.append({"name": name, "type": result.get("type", "unknown")})
            seen.add(name)
        for neighbor in result.get("neighbors", []):
            n_name = neighbor["name"]
            if n_name not in seen:
                nodes.append({"name": n_name, "type": neighbor.get("type", "unknown")})
                seen.add(n_name)
            if neighbor.get("direction") == "outgoing":
                edges.append({"source": name, "relation": neighbor.get("relation", "related_to"), "target": n_name})
            else:
                edges.append({"source": n_name, "relation": neighbor.get("relation", "related_to"), "target": name})
    return nodes, edges


if __name__ == "__main__":
    main()
