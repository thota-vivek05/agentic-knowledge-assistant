
import streamlit as st


PIPELINE_LABELS = {
    "baseline": "Baseline RAG",
    "corrective": "Corrective RAG",
}


def render_query_metrics(
    result: dict,
) -> None:

    pipeline = result["pipeline"]

    st.caption(
        PIPELINE_LABELS.get(
            pipeline,
            pipeline,
        )
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Response time",
        f"{result['execution_time_ms'] / 1000:.2f}s",
    )

    col2.metric(
        "Query rewrites",
        result["rewrite_count"],
    )

    col3.metric(
        "Source chunks",
        len(result.get("sources", [])),
    )


def build_comparison_rows(
    results: dict,
) -> list[dict]:

    rows = []

    for pipeline in [
        "baseline",
        "corrective",
    ]:

        entry = results.get(pipeline)

        if not entry:

            continue

        label = PIPELINE_LABELS[pipeline]

        if not entry["success"]:

            rows.append(
                {
                    "Pipeline": label,
                    "Status": "Error",
                    "Time (s)": None,
                    "Rewrites": None,
                    "Sources": None,
                }
            )

            continue

        result = entry["result"]

        rows.append(
            {
                "Pipeline": label,
                "Status": (
                    "Answered"
                    if result["answered"]
                    else "Insufficient evidence"
                ),
                "Time (s)": round(
                    result["execution_time_ms"] / 1000,
                    3,
                ),
                "Rewrites": result["rewrite_count"],
                "Sources": len(
                    result.get("sources", [])
                ),
            }
        )

    return rows


def render_comparison_metrics(
    results: dict,
) -> None:

    st.subheader("Pipeline metrics")

    rows = build_comparison_rows(results)

    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
    )

    successful = [
        entry["result"]
        for entry in results.values()
        if entry["success"]
    ]

    if len(successful) != 2:

        return

    chart_data = {
        "Pipeline": [
            PIPELINE_LABELS[result["pipeline"]]
            for result in successful
        ],
        "Response time (seconds)": [
            result["execution_time_ms"] / 1000
            for result in successful
        ],
    }

    st.bar_chart(
        chart_data,
        x="Pipeline",
        y="Response time (seconds)",
        horizontal=True,
    )

    st.caption(
        "These are individual request measurements, "
        "not controlled performance benchmarks. "
        "Answer status does not establish factual accuracy."
    )
