"""
Transaction loading, cleaning, and basket one-hot encoding utilities
for Project 4: Retail - Market Basket Analysis (Association Rules).
"""

from pathlib import Path
import urllib.request
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

GROCERIES_URL = (
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/"
    "master/groceries.csv"
)


def load_and_clean_transactions(dataset_dir: Path) -> tuple[list[list[str]], dict]:
    """
    Load groceries.csv line by line, strip whitespace, remove empty entries,
    and deduplicate repeated items within each individual basket.
    """
    csv_path = dataset_dir / "groceries.csv"
    if not csv_path.exists():
        dataset_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(GROCERIES_URL, csv_path)

    transactions: list[list[str]] = []
    raw_count = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            raw_count += 1
            # Clean whitespace (e.g. 'cream cheese ' -> 'cream cheese') and deduplicate per basket
            items = list(dict.fromkeys(item.strip() for item in line.strip().split(",") if item.strip()))
            if items:
                transactions.append(items)

    unique_items = sorted({item for basket in transactions for item in basket})
    basket_sizes = [len(b) for b in transactions]

    summary = {
        "raw_lines": raw_count,
        "valid_transactions": len(transactions),
        "unique_items": len(unique_items),
        "avg_basket_size": round(sum(basket_sizes) / len(basket_sizes), 2),
        "max_basket_size": max(basket_sizes),
        "multi_item_baskets": sum(1 for s in basket_sizes if s >= 2),
    }
    return transactions, summary


def encode_baskets(transactions: list[list[str]]) -> pd.DataFrame:
    """Convert list of transaction baskets into a boolean one-hot DataFrame."""
    te = TransactionEncoder()
    encoded_array = te.fit(transactions).transform(transactions)
    return pd.DataFrame(encoded_array, columns=te.columns_)
