from __future__ import annotations
import argparse
import os
import time
import pandas as pd

from src.preprocess import load_transactions, item_frequencies
from src.encoding import one_hot_encode
from src.mining import mine_itemsets
from src.rules import build_rules
from src.viz import plot_top_items, plot_rules_scatter
from src.recommender import recommend_from_rules

def ensure_dir(path: str) -> None:
    """Create directory if it does not exist (safe to call multiple times)."""
    os.makedirs(path, exist_ok=True)

def save_df(df: pd.DataFrame, path: str) -> None:
    """Save a DataFrame as CSV."""
    if df is None:
        return
    df.to_csv(path, index=False)

def main():
    p = argparse.ArgumentParser()
    
    # Input / Configuration
    p.add_argument("--data", type=str, default="data/groceries.csv")
    p.add_argument("--method", type=str, choices=["apriori", "fpgrowth", "both"], default="both")
    p.add_argument("--min-support", type=float, default=0.01)
    p.add_argument("--min-confidence", type=float, default=0.3)
    p.add_argument("--max-len", type=int, default=4)
   
    # Output / Reporting
    p.add_argument("--top-n-items", type=int, default=20)
    p.add_argument("--recommend", type=str, default="")
    p.add_argument("--top-n-recs", type=int, default=5)
    p.add_argument("--out", type=str, default="outputs")
    args = p.parse_args()

    print(f"Starting Analysis...")
    print(f"Dataset: {args.data}")
    print(f"Settings: Support={args.min_support}, Confidence={args.min_confidence}, Method={args.method}\n")

    # Prepare output folders
    ensure_dir(args.out)
    ensure_dir(os.path.join(args.out, "figures"))
    ensure_dir(os.path.join(args.out, "tables"))

    # 1) Load transactions
    t0_load = time.perf_counter()
    transactions = load_transactions(args.data)
    print(f"Loaded {len(transactions)} transactions in {time.perf_counter()-t0_load:.4f} sec")

    # 2) EDA basics
    freq = item_frequencies(transactions)
    print(f"Unique items: {len(freq)}")
    avg_basket = sum(len(t) for t in transactions) / max(len(transactions), 1)
    print(f"Avg basket size: {avg_basket:.2f}")

    print("-------- Top 10 Items --------")
    print(freq.head(10)) 
    print("-"*30 + "\n")
    plot_path = os.path.join(args.out, "figures", "top_items.png")
    plot_top_items(freq, top_n=args.top_n_items, out_path=plot_path)
    print(f"Top items plot saved to {plot_path}")

    # 3) Encode
    print("\nEncoding transactions to One-Hot Matrix...")
    t0_enc = time.perf_counter()
    df_bool = one_hot_encode(transactions)
    print(f"Encoding done in {time.perf_counter()-t0_enc:.4f} sec. Shape: {df_bool.shape}")

    def run(method: str):
        print(f"\n--- Running Method: {method.upper()} ---")

        t_start = time.perf_counter()

        # 4) Mine itemsets
        itemsets = mine_itemsets(df_bool, method=method, min_support=args.min_support, max_len=args.max_len)
        save_df(itemsets, os.path.join(args.out, "tables", f"itemsets_{method}.csv"))
        print(f"[{method}] itemsets: {len(itemsets)}")

        # 5) Build rules
        rules = build_rules(itemsets, min_confidence=args.min_confidence)
        save_df(rules, os.path.join(args.out, "tables", f"rules_{method}.csv"))
        print(f"[{method}] rules: {len(rules)}")

        # 6) Plot rules
        if not rules.empty:
            scatter_path = os.path.join(args.out, "figures", f"rules_scatter_{method}.png")
            plot_rules_scatter(rules, scatter_path)
            print(f"Rules scatter plot saved to {scatter_path}") 
                  
        t_end = time.perf_counter()
        elapsed = t_end - t_start

        return rules, elapsed

    final_rules = None

    if args.method == "both":
        rules_ap, time_ap = run("apriori")
        rules_fp, time_fp = run("fpgrowth")

        # Algorithm Comparison Table
        print("\n" + "="*40)
        print("----- ALGORITHM COMPARISON -----")
        print("="*40)
        print(f"{'Metric':<15} | {'Apriori':<10} | {'FP-Growth':<10}")
        print("-" * 40)
        print(f"{'Total Time':<15} | {time_ap:.4f}s    | {time_fp:.4f}s")
        print(f"{'Rules Found':<15} | {len(rules_ap):<10} | {len(rules_fp):<10}")
        print("="*40)
    
        final_rules = rules_fp
    else:
        final_rules, _ = run(args.method)

    # 7) Recommendation Demo
    if args.recommend.strip():
        basket = [x.strip() for x in args.recommend.split(",")]
        print(f"\nGenerating Recommendations for basket: {basket}")

        recs = recommend_from_rules(basket, final_rules, top_n=args.top_n_recs)
        
        if recs:
            print("\nRecommended Items:")
            for item, score in recs:
                print(f"   - {item} (Score: {score:.4f})")
        else:
            print("   (No recommendations found. Try lowering min_support.)")
        
    print(f"\nRun Successful! Check the '{args.out}' folder.")

if __name__ == "__main__":
    main()
