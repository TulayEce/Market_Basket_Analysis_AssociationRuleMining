from __future__ import annotations
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from typing import List

def one_hot_encode(transactions: List[List[str]]) -> pd.DataFrame:
    """
    Converts transactions -> boolean one-hot dataframe.
    Rows: transactions, Cols: items
    """
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions)
    df_bool = pd.DataFrame(arr, columns=te.columns_)
    return df_bool
