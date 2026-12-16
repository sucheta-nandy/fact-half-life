
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "full_data"
RESULTS_DIR = BASE_DIR / "full_results"
FIGURES_DIR = RESULTS_DIR / "Figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Claude": DATA_DIR / "claude50_judgments_t10_v1.xlsx",
    "GPT": DATA_DIR / "gpt50_judgments_t10_v3.xlsx",
    "Llama": DATA_DIR / "llama50_judgments_t10_v1.xlsx",
}

FACT_TYPES = [
    "causal",
    "event",
    "named_entity",
    "numerical",
    "relation",
    "spatial",
    "temporal",
    "verbal",
]

LABELS = ["present", "absent", "mutated"]

WORD_LIMITS = {
    1: 200,
    2: 182,
    3: 164,
    4: 147,
    5: 129,
    6: 111,
    7: 93,
    8: 76,
    9: 58,
    10: 40,
}

all_overall = []
all_categories = []

# --------------------------------------------------
# Load and prepare data
# --------------------------------------------------

for model, path in FILES.items():

    print(f"\nProcessing {model}...")

    df = pd.read_excel(
        path,
        sheet_name="Fact Judgments"
    )

    df = df.rename(columns={"claude_label": "label"})

    df["label"] = df["label"].str.lower().str.strip()
    df["type"] = df["type"].str.lower().str.strip()
    df["generation"] = df["generation"].astype(int)

    # Validate the expanded sample
    n_articles = df["article_id"].nunique()

    print(f"Articles: {n_articles}")
    print(f"Original judgment rows: {len(df)}")

    if n_articles != 50:
        raise ValueError(
            f"{model}: Expected 50 articles, found {n_articles}"
        )

    if not df["label"].isin(LABELS).all():
        raise ValueError(f"{model}: Unexpected fact labels")

    if not df["type"].isin(FACT_TYPES).all():
        raise ValueError(f"{model}: Unexpected fact types")

    # T1 is shared between both branches
    shared = df[df["branch"] == "shared"].copy()

    branch_a = df[df["branch"] == "A"].copy()
    branch_b = df[df["branch"] == "B"].copy()

    branch_a = pd.concat(
        [shared.assign(branch="A"), branch_a],
        ignore_index=True
    )

    branch_b = pd.concat(
        [shared.assign(branch="B"), branch_b],
        ignore_index=True
    )

    df = pd.concat(
        [branch_a, branch_b],
        ignore_index=True
    )

    df["word_limit"] = 200

    mask = df["branch"] == "A"

    df.loc[mask, "word_limit"] = (
        df.loc[mask, "generation"].map(WORD_LIMITS)
    )

    keys = [
        "article_id", "branch", "generation", "fact_id"
    ]

    if df.duplicated(keys).any():
        raise ValueError(f"{model}: Duplicate fact keys")

    coverage = df.groupby(
        ["branch", "generation"]
    )["article_id"].nunique()

    if len(coverage) != 20 or not coverage.eq(50).all():
        raise ValueError(f"{model}: Incomplete article coverage")

    # --------------------------------------------------
    # Calculate percentages by fact category
    # --------------------------------------------------

    group_cols = [
        "branch", "generation", "word_limit", "type"
    ]

    counts = (
        df.groupby(group_cols + ["label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=LABELS, fill_value=0)
    )

    percentages = (
        counts.div(counts.sum(axis=1), axis=0) * 100
    ).reset_index()

    percentages.to_csv(
        RESULTS_DIR / f"{model.lower()}_percentages.csv",
        index=False
    )

    counts.reset_index().to_csv(
        RESULTS_DIR / f"{model.lower()}_fact_counts.csv",
        index=False
    )

    all_categories.append(
        percentages.assign(model=model)
    )

    # --------------------------------------------------
    # Generate category-level graphs
    # --------------------------------------------------

    for branch in ["A", "B"]:

        branch_data = percentages[
            percentages["branch"] == branch
        ]

        for label in LABELS:

            fig, ax = plt.subplots(figsize=(12, 7))

            for fact_type in FACT_TYPES:

                subset = branch_data[
                    branch_data["type"] == fact_type
                ].sort_values("generation")

                if branch == "A":
                    x = subset["word_limit"]
                else:
                    x = subset["generation"]

                ax.plot(
                    x,
                    subset[label],
                    marker="o",
                    linewidth=2,
                    label=fact_type.replace("_", " ").title()
                )

            if branch == "A":

                ax.set_xticks(list(WORD_LIMITS.values()))
                ax.invert_xaxis()
                ax.set_xlabel("Maximum summary word count")

                subtitle = "Progressive compression (Branch A)"
                suffix = "by_word_limit"

            else:

                ax.set_xticks(range(1, 11))
                ax.set_xlabel("Summarization iteration")

                subtitle = "Fixed 200-word limit (Branch B)"
                suffix = "by_iteration"

            ax.set_title(
                f"{model}: {label.title()} facts "
                f"{suffix.replace('_', ' ')}\n{subtitle}"
            )

            ax.set_ylabel(
                f"{label.title()} original facts (%)"
            )

            ax.set_ylim(0, 100)

            ax.axhline(
                50,
                color="gray",
                linestyle=":",
                linewidth=1
            )

            ax.grid(alpha=0.2)

            ax.legend(
                loc="center left",
                bbox_to_anchor=(1.01, 0.5)
            )

            fig.tight_layout()

            fig.savefig(
                FIGURES_DIR /
                f"{model.lower()}_{branch}_{label}_{suffix}.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

    # --------------------------------------------------
    # Overall percentages across all original facts
    # --------------------------------------------------

    overall_counts = (
        df.groupby(["branch", "generation", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=LABELS, fill_value=0)
    )

    overall = (
        overall_counts.div(
            overall_counts.sum(axis=1),
            axis=0
        ) * 100
    ).reset_index()

    overall["model"] = model

    all_overall.append(overall)

    overall.to_csv(
        RESULTS_DIR /
        f"{model.lower()}_overall_percentages.csv",
        index=False
    )

    # --------------------------------------------------
    # Compression penalty by generation
    # --------------------------------------------------

    retention = overall.pivot(
        index="generation",
        columns="branch",
        values="present"
    )

    retention["compression_penalty"] = (
        retention["B"] - retention["A"]
    )

    retention.to_csv(
        RESULTS_DIR /
        f"{model.lower()}_compression_penalty.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        retention.index,
        retention["compression_penalty"],
        marker="o",
        linewidth=2
    )

    ax.axhline(0, color="gray", linestyle=":")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Summarization iteration")
    ax.set_ylabel("Retention difference (percentage points)")
    ax.set_title(f"{model}: Compression penalty")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        f"{model.lower()}_compression_penalty.png",
        dpi=300
    )

    plt.close(fig)

    print(f"Finished {model}")

# --------------------------------------------------
# Combined results
# --------------------------------------------------

overall_df = pd.concat(all_overall, ignore_index=True)
category_df = pd.concat(all_categories, ignore_index=True)

overall_df.to_csv(
    RESULTS_DIR / "all_models_overall.csv",
    index=False
)

category_df.to_csv(
    RESULTS_DIR / "all_models_by_fact_type.csv",
    index=False
)

# Final retention comparison
final = overall_df[
    overall_df["generation"] == 10
]

final.to_csv(
    RESULTS_DIR / "final_retention_comparison.csv",
    index=False
)

print("\nFinal retention comparison:")
print(
    final[
        ["model", "branch", "present", "absent", "mutated"]
    ].to_string(index=False)
)

# --------------------------------------------------
# Cross-model comparison graphs
# --------------------------------------------------

for branch in ["A", "B"]:

    for label in LABELS:

        fig, ax = plt.subplots(figsize=(10, 6))

        for model in FILES:

            subset = overall_df[
                (overall_df["model"] == model)
                & (overall_df["branch"] == branch)
            ].sort_values("generation")

            if branch == "A":
                x = subset["generation"].map(WORD_LIMITS)
            else:
                x = subset["generation"]

            ax.plot(
                x,
                subset[label],
                marker="o",
                linewidth=2,
                label=model
            )

        if branch == "A":
            ax.set_xticks(list(WORD_LIMITS.values()))
            ax.invert_xaxis()
            ax.set_xlabel("Maximum summary word count")
        else:
            ax.set_xticks(range(1, 11))
            ax.set_xlabel("Summarization iteration")

        ax.set_ylabel(f"{label.title()} original facts (%)")
        ax.set_title(
            f"Cross-model comparison: {label.title()} "
            f"facts (Branch {branch})"
        )

        ax.set_ylim(0, 100)
        ax.grid(alpha=0.2)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR /
            f"all_models_{branch}_{label}.png",
            dpi=300
        )

        plt.close(fig)

print("\nAnalysis complete!")
print(f"Figures saved to: {FIGURES_DIR}")
print(f"Results saved to: {RESULTS_DIR}")
