from __future__ import annotations
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth

def mine_itemsets(df_bool: pd.DataFrame, method: str, min_support: float, max_len: int | None = None) -> pd.DataFrame:
    """
    method: 'apriori' or 'fpgrowth'
    Returns DataFrame with columns: ['support', 'itemsets']
    """
    method = method.lower()
    if method == "apriori":
        itemsets = apriori(df_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    elif method == "fpgrowth":
        itemsets = fpgrowth(df_bool, min_support=min_support, use_colnames=True, max_len=max_len)
    else:
        raise ValueError("method must be 'apriori' or 'fpgrowth'")

    itemsets = itemsets.sort_values("support", ascending=False).reset_index(drop=True)
    return itemsets
