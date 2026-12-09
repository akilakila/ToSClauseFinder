"""Manually score retrievers on the sample policy queries and plot the results.

Judge each retriever's top-five passages for a query as a whole: use "correct"
when a useful relevant passage is ranked well, "partial" when evidence is weak
or ranked poorly, and "wrong" when no useful passage is returned. Fill in
BASELINE_JUDGMENTS with one of those verdicts. For partial/wrong judgments,
choose a cause from CAUSES. Then run `.venv/bin/python verification.py`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verification_config import (
    BASELINE_JUDGMENTS,
    CAUSES,
    MY_QUESTIONS,
    OUTPUT_DIR,
    RETRIEVERS,
    RETRIEVER_LABELS,
    VERDICT_SCORES,
)


def judgment_frame(judgments=BASELINE_JUDGMENTS):
    """Validate and flatten entered judgments into one row per query/retriever."""
    question_ids = [question["id"] for question in MY_QUESTIONS]
    if set(judgments) != set(question_ids):
        raise ValueError("BASELINE_JUDGMENTS must contain exactly one entry per MY_QUESTIONS id.")

    records = []
    for question in MY_QUESTIONS:
        query_id = question["id"]
        query_judgments = judgments[query_id]
        if set(query_judgments) != set(RETRIEVERS):
            raise ValueError(f"{query_id}: judgments must be provided for {', '.join(RETRIEVERS)}.")

        for retriever in RETRIEVERS:
            judgment = query_judgments[retriever]
            verdict = judgment["verdict"]
            cause = judgment["cause"]
            note = judgment["note"]
            if verdict is None:
                records.append(
                    {
                        "query_id": query_id,
                        "query_number": question_ids.index(query_id) + 1,
                        "document_id": question["document_id"],
                        "document": question["document"],
                        "category": question["category"],
                        "query": question["query"],
                        "retriever": retriever,
                        "verdict": "",
                        "score": np.nan,
                        "cause": "",
                        "cause_description": "",
                        "note": "",
                    }
                )
                continue
            if verdict not in VERDICT_SCORES:
                raise ValueError(f"{query_id}/{retriever}: unsupported verdict {verdict!r}.")
            if verdict in {"partial", "wrong"}:
                if cause not in CAUSES:
                    raise ValueError(f"{query_id}/{retriever}: choose a cause from CAUSES.")
                if cause == "other" and not note.strip():
                    raise ValueError(f"{query_id}/{retriever}: add a note when cause is 'other'.")
            elif cause:
                raise ValueError(f"{query_id}/{retriever}: correct judgments must not have a cause.")

            records.append(
                {
                    "query_id": query_id,
                    "query_number": question_ids.index(query_id) + 1,
                    "document_id": question["document_id"],
                    "document": question["document"],
                    "category": question["category"],
                    "query": question["query"],
                    "retriever": retriever,
                    "verdict": verdict,
                    "score": VERDICT_SCORES[verdict],
                    "cause": cause,
                    "cause_description": CAUSES.get(cause, ""),
                    "note": note,
                }
            )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "query_id",
            "query_number",
            "document_id",
            "document",
            "category",
            "query",
            "retriever",
            "verdict",
            "score",
            "cause",
            "cause_description",
            "note",
        ],
    )


def save_plots(judgments, output_dir=OUTPUT_DIR):
    """Save query-by-query/aggregate performance and failure-cause charts."""
    rated = judgments[judgments["score"].notna()].copy()
    if rated.empty:
        raise ValueError("Add at least one correct, partial, or wrong judgment before plotting.")

    output_dir.mkdir(parents=True, exist_ok=True)
    query_order = [question["id"] for question in MY_QUESTIONS]
    scores = (
        rated.pivot(index="query_id", columns="retriever", values="score")
        .reindex(index=query_order, columns=RETRIEVERS)
    )
    x = np.arange(len(MY_QUESTIONS))

    fig, (trend_ax, mean_ax) = plt.subplots(2, 1, figsize=(16, 10), constrained_layout=True)
    for retriever in RETRIEVERS:
        values = scores[retriever].to_numpy(dtype=float)
        if np.isfinite(values).any():
            trend_ax.plot(x, values, marker="o", linewidth=1.5, label=RETRIEVER_LABELS[retriever])
    trend_ax.set_title("Manual relevance verdict by query")
    trend_ax.set_ylabel("Verdict")
    trend_ax.set_ylim(-0.1, 1.1)
    trend_ax.set_yticks([0, 0.5, 1], labels=["Wrong", "Partial", "Correct"])
    trend_ax.set_xticks(x, labels=[f"Q{i}" for i in range(1, len(MY_QUESTIONS) + 1)], rotation=45)
    trend_ax.set_xlabel("Query (in supplied order)")
    trend_ax.grid(axis="y", alpha=0.25)
    trend_ax.legend(ncol=3, loc="upper right")

    mean_scores = rated.groupby("retriever")["score"].agg(["mean", "count"]).reindex(RETRIEVERS)
    present = mean_scores["mean"].notna()
    bars = mean_ax.bar(
        [RETRIEVER_LABELS[m] for m in mean_scores.index[present]],
        mean_scores.loc[present, "mean"],
        color="#3274a1",
    )
    mean_ax.set_title("Mean manual relevance score by retriever")
    mean_ax.set_ylabel("Mean score (wrong=0, partial=0.5, correct=1)")
    mean_ax.set_ylim(0, 1.15)
    mean_ax.grid(axis="y", alpha=0.25)
    for bar, count in zip(bars, mean_scores.loc[present, "count"]):
        mean_ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"n={count}", ha="center")

    fig.savefig(output_dir / "retriever_performance.png", dpi=160)
    plt.close(fig)

    errors = judgments[judgments["verdict"].isin(["partial", "wrong"])].copy()
    counts = pd.crosstab(errors["retriever"], errors["cause"]).reindex(
        index=RETRIEVERS, columns=list(CAUSES), fill_value=0
    )
    counts = counts.loc[:, counts.sum(axis=0) > 0]
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    if counts.empty:
        ax.text(0.5, 0.5, "No partial or wrong judgments recorded.", ha="center", va="center")
        ax.set_axis_off()
    else:
        counts.index = [RETRIEVER_LABELS[retriever] for retriever in counts.index]
        counts.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
        ax.set_title("Reported causes of partial or wrong judgments")
        ax.set_xlabel("Retriever")
        ax.set_ylabel("Number of judgments")
        ax.legend(
            [CAUSES[cause] for cause in counts.columns],
            title="Cause",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )
        ax.tick_params(axis="x", rotation=0)
    fig.savefig(output_dir / "retriever_error_causes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    judgments = judgment_frame()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    judgments.to_csv(OUTPUT_DIR / "manual_judgments.csv", index=False)
    rated = judgments[judgments["score"].notna()]
    if rated.empty:
        print(f"Judgment template written to {OUTPUT_DIR / 'manual_judgments.csv'}")
        print("Enter verdicts in BASELINE_JUDGMENTS, then rerun to generate the charts.")
        return

    summary = (
        rated.groupby("retriever")["score"]
        .agg(mean_score="mean", judged_queries="count")
        .reindex(RETRIEVERS)
        .rename_axis("retriever")
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "retriever_summary.csv", index=False)
    save_plots(judgments, OUTPUT_DIR)
    print(f"Judgments and charts saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
