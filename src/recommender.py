from __future__ import annotations
import pandas as pd
from typing import List, Tuple

def recommend_from_rules(basket: List[str], rules_df: pd.DataFrame, top_n: int = 5) -> List[Tuple[str, float]]:
    """
    basket: list of items user has (strings)
    Returns: [(recommended_item, score), ...]
    Score uses confidence * lift.
    """
    if rules_df is None or rules_df.empty:
        return []

    basket_set = set([x.strip().lower() for x in basket if x and x.strip()])
    scores = {}

    for _, r in rules_df.iterrows():
        antecedents = set(r["antecedents"])
        consequents = set(r["consequents"])

        if antecedents.issubset(basket_set):
            for item in consequents:
                item = str(item).lower()
                if item in basket_set:
                    continue
                score = float(r["confidence"]) * float(r["lift"]) # usage a composite score to balance reliability with specificity, 
                # ensuring recommendations are neither too generic (high confidence only) nor too niche (high lift only).
                scores[item] = max(scores.get(item, 0.0), score)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]
