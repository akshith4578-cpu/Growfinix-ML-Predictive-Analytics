"""
End-to-end Market Basket Analysis using Apriori and Association Rules
for Project 4: Retail - Market Basket Analysis.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

from data_preprocessing import encode_baskets, load_and_clean_transactions

sns.set_theme(style="whitegrid")


def format_itemset(itemset: frozenset) -> str:
    """Convert frozenset of products into a readable comma-separated label."""
    return ", ".join(sorted(itemset))


def generate_eda_visualizations(
    basket_df: pd.DataFrame, transactions: list[list[str]], results_dir: Path
) -> pd.Series:
    """Plot Top 15 most purchased items and transaction basket size distribution."""
    results_dir.mkdir(parents=True, exist_ok=True)
    item_support = basket_df.mean().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    top_15 = item_support.head(15).sort_values(ascending=True)
    axes[0].barh(top_15.index, top_15.values * 100, color="#2a9d8f", edgecolor="black")
    axes[0].set_title("Top 15 Most Frequently Purchased Products", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Support (% of Transactions)")

    basket_sizes = [len(b) for b in transactions]
    sns.histplot(basket_sizes, bins=range(1, max(basket_sizes) + 2), color="#457b9d", edgecolor="black", ax=axes[1])
    axes[1].set_title("Basket Size Distribution (Items per Transaction)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Number of Items in Basket")
    axes[1].set_ylabel("Number of Transactions")
    axes[1].set_xlim(0.5, 20.5)

    plt.tight_layout()
    plt.savefig(results_dir / "eda_top_products_and_basket_size.png", dpi=150)
    plt.close()

    return item_support


def visualize_association_rules(rules_df: pd.DataFrame, results_dir: Path) -> None:
    """Create scatter plot (Support vs Confidence colored by Lift) and Top Rules chart."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    scatter = axes[0].scatter(
        rules_df["support"],
        rules_df["confidence"],
        c=rules_df["lift"],
        s=rules_df["lift"] * 40,
        cmap="viridis",
        alpha=0.8,
        edgecolors="black",
        linewidths=0.5,
    )
    cbar = plt.colorbar(scatter, ax=axes[0])
    cbar.set_label("Lift")
    axes[0].set_title("Association Rules: Support vs. Confidence (Size & Color = Lift)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Support")
    axes[0].set_ylabel("Confidence")

    top_rules = rules_df.sort_values("lift", ascending=False).head(12).iloc[::-1]
    labels = [f"{r['antecedents_str']}  ->  {r['consequents_str']}" for _, r in top_rules.iterrows()]
    axes[1].barh(labels, top_rules["lift"], color="#e76f51", edgecolor="black")
    axes[1].axvline(1.0, color="black", linestyle="--", lw=1, label="Independence (Lift = 1.0)")
    axes[1].set_title("Top 12 Product Associations by Lift", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Lift")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(results_dir / "association_rules_visualization.png", dpi=150)
    plt.close()


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    dataset_dir = project_dir / "dataset"
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PROJECT 4: RETAIL - MARKET BASKET ANALYSIS (APRIORI)")
    print("=" * 70)

    transactions, summary = load_and_clean_transactions(dataset_dir)
    print("Dataset Summary:", json.dumps(summary, indent=2))

    basket_df = encode_baskets(transactions)
    item_support = generate_eda_visualizations(basket_df, transactions, results_dir)

    # Apply Apriori with min_support=0.01 (appears in >= ~98 transactions)
    frequent_itemsets = apriori(basket_df, min_support=0.01, use_colnames=True)
    frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
    frequent_itemsets["itemset_str"] = frequent_itemsets["itemsets"].apply(format_itemset)

    # Generate association rules filtered for meaningful lift & confidence
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)
    rules = rules[rules["confidence"] >= 0.25].copy()
    rules["antecedents_str"] = rules["antecedents"].apply(format_itemset)
    rules["consequents_str"] = rules["consequents"].apply(format_itemset)
    rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

    visualize_association_rules(rules, results_dir)

    # Save tables
    frequent_itemsets[["itemset_str", "length", "support"]].sort_values(
        "support", ascending=False
    ).to_csv(results_dir / "frequent_itemsets.csv", index=False)

    export_cols = [
        "antecedents_str",
        "consequents_str",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    rules[export_cols].to_csv(results_dir / "association_rules.csv", index=False)

    report = {
        "summary": summary,
        "min_support": 0.01,
        "min_confidence": 0.25,
        "min_lift": 1.2,
        "total_frequent_itemsets": int(len(frequent_itemsets)),
        "multi_item_frequent_itemsets": int((frequent_itemsets["length"] >= 2).sum()),
        "total_rules_found": int(len(rules)),
        "top_5_items": [
            {"item": k, "support": round(float(v), 4)}
            for k, v in item_support.head(5).items()
        ],
        "top_10_rules": [
            {
                "rule": f"{row['antecedents_str']} -> {row['consequents_str']}",
                "support": round(float(row["support"]), 4),
                "confidence": round(float(row["confidence"]), 4),
                "lift": round(float(row["lift"]), 4),
            }
            for _, row in rules.head(10).iterrows()
        ],
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nFrequent Itemsets Found: {len(frequent_itemsets)} (multi-item: {(frequent_itemsets['length'] >= 2).sum()})")
    print(f"Association Rules Found: {len(rules)}")
    print("\nTop 10 Association Rules by Lift:")
    display_df = rules[["antecedents_str", "consequents_str", "support", "confidence", "lift"]].head(10).copy()
    display_df[["support", "confidence", "lift"]] = display_df[["support", "confidence", "lift"]].round(4)
    print(display_df.to_string(index=False))


if __name__ == "__main__":
    main()
