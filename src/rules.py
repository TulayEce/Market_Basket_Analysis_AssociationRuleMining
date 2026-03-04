from __future__ import annotations
import pandas as pd
from mlxtend.frequent_patterns import association_rules

def build_rules(itemsets: pd.DataFrame, min_confidence: float) -> pd.DataFrame:
    """
    Builds association rules from frequent itemsets.
    Filters by confidence >= min_confidence.
    Returns sorted rules by lift, confidence, support.
    """
    if itemsets.empty:
        return pd.DataFrame()

    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)

    if rules.empty:
        return rules

    # Sort for "best" rules
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=[False, False, False]).reset_index(drop=True)
    return rules
