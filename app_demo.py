from __future__ import annotations

import time
from typing import Any, Dict, Optional

import requests
import streamlit as st


DEFAULT_API_BASE = "http://localhost:8000"


def api_get(path: str, base: str, timeout: float = 2.0) -> requests.Response:
    return requests.get(f"{base}{path}", timeout=timeout)


def api_post(
    path: str, base: str, payload: Dict[str, Any], timeout: float = 10.0
) -> requests.Response:
    return requests.post(f"{base}{path}", json=payload, timeout=timeout)


def health_status(base: str) -> tuple[bool, str]:
    try:
        r = api_get("/health", base=base, timeout=1.5)
        if r.status_code == 200 and r.json().get("status") == "ok":
            return True, "Healthy"
        return False, f"Unhealthy (status={r.status_code})"
    except Exception as e:
        return False, f"Not reachable ({e.__class__.__name__})"


def build_payload(
    query_text: str,
    top_k: int,
    location: Optional[str],
    seniority: Optional[str],
    domain: Optional[str],
) -> Dict[str, Any]:
    # This demo UI only supports the reranked retrieval method.
    method = "reranked"
    filters = {
        k: v
        for k, v in {
            "location": location,
            "seniority": seniority,
            "domain": domain,
        }.items()
        if v
    }
    return {
        "query_text": query_text,
        "top_k": top_k,
        "method": method,
        "filters": filters or None,
    }


def render_card(result: Dict[str, Any]) -> str:
    # Keep HTML minimal: Streamlit will escape by default, so use unsafe_allow_html at the caller.
    title = result.get("title", "")
    company = result.get("company", "")
    job_id = result.get("job_id", "")
    domain = result.get("domain", "")
    seniority = result.get("seniority", "")
    location = result.get("location", "")
    score = float(result.get("score", 0.0))
    snippet = result.get("snippet", "") or ""
    snippet_short = snippet[:500]
    matched_skills = result.get("matched_skills") or []

    pill_html = "".join(
        [
            f'<span class="sb-pill">{x}</span>'
            for x in [domain, seniority, location]
            if x
        ]
    )

    skills_html = ""
    if matched_skills:
        skills_html = (
            "<div style='margin-top:10px;'>"
            "<div class='sb-subtle'><b>Matched skills</b></div>"
            f"<div style='margin-top:4px; line-height:1.35;'>{', '.join(matched_skills[:10])}</div>"
            "</div>"
        )

    return f"""
    <div class="sb-card" style="margin-bottom:12px;">
      <div style="display:flex; justify-content:space-between; gap:14px; align-items:flex-start; flex-wrap:wrap;">
        <div>
          <div class="sb-card-title">{title}</div>
          <div class="sb-card-sub">{company} • <span style="opacity:.75">job_id={job_id}</span></div>
          <div style="margin-top:10px;">{pill_html}</div>
        </div>
        <div style="text-align:right;">
          <div class="sb-subtle">Score</div>
          <div style="font-size:22px; font-weight:900;">{score:.4f}</div>
        </div>
      </div>
      <div class="sb-card-hr"></div>
      <div class="sb-subtle"><b>Snippet</b></div>
      <div style="margin-top:6px; line-height:1.45;">{snippet_short}</div>
      {skills_html}
    </div>
    """


st.set_page_config(page_title="Semantic Resume - Job Matching Demo", layout="wide")

st.markdown(
    """
    <style>
      .sb-card {
        border: 1px solid rgba(60, 60, 60, .12);
        border-radius: 14px;
        padding: 16px;
        background: rgba(255, 255, 255, .75);
      }
      .sb-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .2px;
        background: rgba(40, 120, 255, .12);
        color: #0b4db8;
        border: 1px solid rgba(40, 120, 255, .25);
      }
      .sb-subtle {
        color: rgba(30, 30, 30, .68);
        font-size: 13px;
      }
      .sb-pill {
        display: inline-block;
        padding: 4px 10px;
        margin: 3px 6px 0 0;
        border-radius: 999px;
        font-size: 12px;
        background: rgba(30, 30, 30, .06);
        border: 1px solid rgba(30, 30, 30, .10);
        color: rgba(30, 30, 30, .78);
      }
      .sb-metric {
        border: 1px solid rgba(60, 60, 60, .10);
        border-radius: 12px;
        padding: 12px;
        background: rgba(255, 255, 255, .70);
      }
      .sb-card-title {
        font-size: 15px;
        font-weight: 900;
        margin-bottom: 4px;
      }
      .sb-card-sub {
        font-size: 13px;
        color: rgba(30, 30, 30, .68);
      }
      .sb-card-hr {
        height: 1px;
        background: rgba(0,0,0,.06);
        margin: 10px 0 12px 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div>
      <div style="display:flex; gap:12px; align-items:baseline; flex-wrap:wrap;">
        <div style="font-size:32px; font-weight:900; letter-spacing:-0.4px;">Semantic Resume - Job Matching</div>
        <div class="sb-badge">Reranked semantic matching</div>
      </div>
      <div class="sb-subtle" style="margin-top:6px;">
        Match resume-style summaries to relevant jobs using embeddings, retrieval, and reranking.
        <br/>Author: <b>Riddhi Jain</b>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Semantic Job Matcher")
    st.markdown('<div class="sb-subtle">NLP search + reranked matching</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Backend status")
    api_base = st.text_input("FastAPI base URL", value=DEFAULT_API_BASE)
    ok, msg = health_status(api_base)
    st.markdown(f"**API:** {msg}")

    st.markdown("---")
    st.markdown("### Search controls")
    top_k = st.slider("Top K", min_value=3, max_value=20, value=10, step=1)

    st.markdown("### Filters (optional)")
    location = st.text_input("Location contains", value="")
    seniority = st.text_input("Seniority contains", value="")
    domain = st.text_input("Domain contains", value="")

    st.markdown("---")
    st.markdown("### Recommended demo queries")
    recommended = [
        "Built ETL pipelines and dashboards for business teams using SQL, Python, and Power BI.",
        "Worked on NLP retrieval systems, embeddings, nearest-neighbor search, ranking, and search APIs.",
        "Looking for roles involving cloud infrastructure automation and containerized backend deployment.",
    ]
    for i, q in enumerate(recommended):
        if st.button(f"Use example {i+1}", key=f"ex_{i}", use_container_width=True):
            st.session_state["query_text_override"] = q

    st.markdown("---")
    st.markdown(
        '<div class="sb-subtle"><b>Powered by:</b> reranked semantic matching</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

left, right = st.columns([2.1, 1.0])
with left:
    st.markdown("### Query")
    query_text = st.text_area(
        "Paste a resume summary or write a job-matching query",
        value="Built ETL pipelines and dashboards for business teams using SQL, Python, and Power BI.",
        height=150,
    )

with right:
    st.markdown("### Search")
    st.markdown('<div class="sb-card-sub">Method: <code>reranked</code></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-card-sub" style="margin-top:6px;">Try the recommended examples from the sidebar.</div>', unsafe_allow_html=True)

if "query_text_override" in st.session_state:
    query_text = st.session_state.pop("query_text_override")

run = st.button("Search jobs", type="primary", use_container_width=True)

if not ok:
    st.error(
        "FastAPI backend is not reachable.\n"
        "Start it first, then refresh this page:\n\n"
        "`PYTHONPATH=. .venv/bin/uvicorn app.api.main:app --reload`"
    )

if run and ok:
    payload = build_payload(
        query_text=query_text,
        top_k=top_k,
        location=location.strip() or None,
        seniority=seniority.strip() or None,
        domain=domain.strip() or None,
    )

    with st.spinner("Searching..."):
        t0 = time.perf_counter()
        try:
            resp = api_post("/search", base=api_base, payload=payload, timeout=20.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

    if resp.status_code != 200:
        st.error(f"API error: status={resp.status_code}\n\n{resp.text}")
        st.stop()

    data = resp.json()
    api_latency = float(data.get("latency_ms", 0.0))
    results = data.get("results", [])

    if not results:
        st.info("No results returned. Try a different query or broaden filters.")
        st.stop()

    shown = min(len(results), 10)
    filters_applied = payload.get("filters") or {}

    metric_cols = st.columns([1.2, 1.1, 1.1])
    with metric_cols[0]:
        st.markdown(
            f"""
            <div class="sb-metric">
              <div class="sb-subtle">Results shown</div>
              <div style="font-size:22px; font-weight:900;">{shown}/{len(results)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with metric_cols[1]:
        st.markdown(
            f"""
            <div class="sb-metric">
              <div class="sb-subtle">API latency</div>
              <div style="font-size:22px; font-weight:900;">{api_latency:.1f} ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with metric_cols[2]:
        st.markdown(
            f"""
            <div class="sb-metric">
              <div class="sb-subtle">Round-trip</div>
              <div style="font-size:22px; font-weight:900;">{elapsed_ms:.1f} ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="sb-card" style="margin-top:14px;">
          <div class="sb-card-title">Top matches</div>
          <div class="sb-card-sub">Powered by <b>reranked semantic matching</b>. Filters: <code>{filters_applied}</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Results table")
    table_rows = [
        {
            "job_id": r.get("job_id", ""),
            "title": r.get("title", ""),
            "company": r.get("company", ""),
            "domain": r.get("domain", ""),
            "location": r.get("location", ""),
            "seniority": r.get("seniority", ""),
            "score": r.get("score", 0.0),
        }
        for r in results[:shown]
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.markdown("### Results (cards)")
    for r in results[:shown]:
        st.markdown(render_card(r), unsafe_allow_html=True)

    st.caption("Tip: use optional filters to steer results (location/seniority/domain).")

