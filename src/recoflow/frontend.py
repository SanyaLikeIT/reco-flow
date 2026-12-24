"""Streamlit client: all data and recommendations come from the HTTP API."""

import os
from uuid import uuid4

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="RecoFlow · Recommendation lab", page_icon="↗", layout="wide")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def api(method, path, **kwargs):
    with httpx.Client(base_url=API_URL, timeout=30) as client:
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()


st.markdown(
    """<style>
.stApp {background: linear-gradient(135deg,#f7faf8 0%,#eef4f1 100%);}
h1,h2,h3 {letter-spacing:-.035em;color:#173c32;}
[data-testid="stSidebar"] {background:#e5efea;}
[data-testid="stMetric"] {background:white;border:1px solid #d5e4dc;border-radius:12px;padding:14px;}
.stButton>button[kind="primary"] {background:#205c48;border-color:#205c48;}
</style>""",
    unsafe_allow_html=True,
)
st.caption("RECOFLOW / THE RECOMMENDATION LAB")
st.title("RecoFlow")
st.write("Explore how interaction histories connect two product domains.")

try:
    ready = api("GET", "/ready")
    profiles = api("GET", "/users", params={"limit": 500})
    models = api("GET", "/models")
    domains = api("GET", "/domains")
    counts = api("GET", "/metrics")
except httpx.HTTPError:
    st.error(
        "The recommendation service is not ready. Start the backend with a trained model run and initialized profiles."
    )
    st.stop()
if not profiles:
    st.info("No supported profiles are available yet.")
    st.stop()

with st.sidebar:
    st.header("Your exploration")
    user = st.selectbox("Profile", profiles)
    domain = st.selectbox("Product domain", domains)
    compatible = [row["id"] for row in models if row["domain"] in {None, domain}]
    preferred = [name for name in ["cross:popular", "cross:als"] if name in compatible]
    chosen = st.multiselect(
        "Models to compare", compatible, default=preferred or compatible[:1], max_selections=3
    )
    k = st.slider("Recommendations per model", 1, 20, 5)
    st.button("Refresh profile", width="stretch")
    st.divider()
    st.caption(
        "Connected · "
        + ("Asynchronous events" if ready["events_mode"] == "kafka" else "Local event recording")
    )
    st.caption("Profiles are pseudonymized. Review history represents observed interactions.")

columns = st.columns(3)
columns[0].metric("Supported profiles", f"{counts['profiles']:,}")
columns[1].metric("Catalog items", f"{counts['catalog_items']:,}")
columns[2].metric("Product domains", len(domains))
recommendation_tab, history_tab, experiment_tab, about_tab = st.tabs(
    ["Recommendations", "History", "Experiments", "About"]
)

with recommendation_tab:
    st.subheader("Compare your next recommendations")
    st.caption(
        "Each model ranks the chosen domain and excludes previously observed items. Scores belong to individual models and have different scales."
    )
    signature = (user, domain, k, tuple(chosen))
    if st.session_state.get("signature") != signature:
        st.session_state.pop("recommendations", None)
        st.session_state["signature"] = signature
    if st.button("Generate recommendations", type="primary"):
        if not chosen:
            st.warning("Select at least one model to compare.")
        else:
            try:
                with st.spinner("Ranking the catalog…"):
                    st.session_state["recommendations"] = [
                        api(
                            "GET",
                            "/recommendations",
                            params={"user_id": user, "model": model, "domain": domain, "k": k},
                        )
                        for model in chosen
                    ]
            except httpx.HTTPError:
                st.error("Recommendations could not be generated. Try refreshing the profile.")
    results = st.session_state.get("recommendations", [])
    if results:
        for column, result in zip(st.columns(len(results)), results, strict=True):
            with column:
                st.subheader(result["model"])
                st.caption(
                    f"{result['history_length']} history events · {result['latency_ms']:.1f} ms"
                )
                if not result["items"]:
                    st.info("No unseen items remain in this domain.")
                for position, item in enumerate(result["items"], 1):
                    with st.container(border=True):
                        st.markdown(f"**{position:02d} / {item['parent_asin']}**")
                        st.caption(item["domain"].replace("_", " "))
                        st.write(f"Score: {item['score']:.4f}")
                        if st.button(
                            "Record interaction", key=f"event-{result['model']}-{item['item_id']}"
                        ):
                            try:
                                response = api(
                                    "POST",
                                    "/interactions",
                                    json={
                                        "event_id": str(uuid4()),
                                        "user_id": user,
                                        "item_id": item["item_id"],
                                        "event_type": "view",
                                    },
                                )
                                st.success(
                                    "Interaction queued."
                                    if response["status"] == "queued"
                                    else "Interaction recorded."
                                )
                            except httpx.HTTPError:
                                st.error("The interaction could not be recorded.")

with history_tab:
    st.subheader("Observed interaction history")
    try:
        history = api("GET", f"/users/{user}/history", params={"limit": 500})
        rows = [
            {
                "Item": row["item"]["parent_asin"],
                "Domain": row["item"]["domain"],
                "Time (UTC)": pd.to_datetime(row["occurred_at_ms"], unit="ms", utc=True),
                "Event": row["event_type"],
                "Source": row["source"],
            }
            for row in history
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Offline profiles include training-period reviews only. New application events are stored separately from ML training data."
        )
    except httpx.HTTPError:
        st.error("Interaction history is temporarily unavailable.")

with experiment_tab:
    st.subheader("Measured model performance")
    try:
        evaluation = api("GET", "/evaluations")
        st.caption(
            "Final test · frozen configuration"
            if evaluation["phase"] == "test"
            else "Validation · used for model selection"
        )
        metrics = pd.DataFrame(evaluation["results"])
        if metrics.empty:
            st.info("No experimental metrics have been recorded.")
        else:
            selected = metrics[metrics.domain.eq(domain)].copy()
            metric_columns = [
                name
                for name in metrics
                if name.startswith(("recall@", "ndcg@", "hit_rate@"))
                or name in {"mrr", "coverage", "latency_ms_p50", "latency_ms_p95", "queries"}
            ]
            st.dataframe(
                selected[
                    [
                        "model",
                        "history_mode",
                        *(["inference_device"] if "inference_device" in selected else []),
                        *metric_columns,
                    ]
                ],
                hide_index=True,
                width="stretch",
            )
            ndcg = next(name for name in metric_columns if name.startswith("ndcg@"))
            selected["configuration"] = selected["history_mode"] + " / " + selected["model"]
            st.bar_chart(selected.set_index("configuration")[[ndcg]], color="#36745a")
            st.caption(
                "Full target-domain catalog ranking. Small held-out cohorts have high statistical uncertainty; values do not establish a general cross-domain advantage."
            )
            st.caption(
                "Latency comes from the offline evaluation device shown in the report. API serving has its own measured response latency."
            )
    except (httpx.HTTPError, KeyError):
        st.error("The experimental report is temporarily unavailable.")

with about_tab:
    st.subheader("A reproducible recommendation experiment")
    st.write(
        "RecoFlow compares popularity, ItemKNN, implicit ALS, causal next-item prediction and bidirectional masked-item prediction. The Transformers are compact adaptations inspired by SASRec and BERT4Rec."
    )
    st.write(
        "The catalog uses parent ASINs from Amazon Reviews 2023. Product titles are displayed as ASINs because the compact public ID export does not contain descriptive metadata."
    )
    st.markdown(
        "[Dataset provenance](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) · [Source code](https://github.com/SanyaLikeIT/reco-flow)"
    )
