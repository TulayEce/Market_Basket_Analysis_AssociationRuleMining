from __future__ import annotations
import pandas as pd
from typing import List, Tuple

def load_transactions(csv_path: str) -> List[List[str]]:
    """
    Reads groceries-style CSV and returns list of transactions.
    Supports:
    - single column with comma/semicolon separated items
    - multiple columns where each cell is an item
    """
    df = pd.read_csv(csv_path, dtype=str)

    transactions: List[List[str]] = []

    # Case 1: single column (maybe "items" as "a,b,c")
    if df.shape[1] == 1:
        col = df.columns[0]
        for v in df[col].fillna("").astype(str).tolist():
            v = v.strip()
            if not v:
                transactions.append([])
                continue
            # split by common separators
            parts = [p.strip() for p in v.replace(";", ",").split(",")]
            items = [p.lower() for p in parts if p]
            transactions.append(items)
        return transactions

    # Case 2: multiple columns, each cell is an item
    for _, row in df.iterrows():
        items = []
        for cell in row.tolist()[1:]:
            if cell is None:
                continue
            s = str(cell).strip()
            if s and s.lower() != "nan":
                items.append(s.lower())
        transactions.append(items)

    return transactions


def item_frequencies(transactions: List[List[str]]) -> pd.Series:
    """Returns a pandas Series of item counts, sorted desc."""
    all_items = []
    for t in transactions:
        all_items.extend(t)
    s = pd.Series(all_items)
    if s.empty:
        return pd.Series(dtype=int)
    return s.value_counts()
