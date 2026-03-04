from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set a clean theme for all plots
sns.set_theme(style="whitegrid", context="notebook", palette="viridis")

def plot_top_items(freq_series: pd.Series, top_n: int = 20, out_path: str = None) -> None:
    """
    Plots the top N most frequent items using a horizontal bar chart.
    """
    if freq_series.empty:
        print("No data to plot.")
        return

    # Select top N items
    top_items = freq_series.head(top_n)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(
        x=top_items.values, 
        y=top_items.index, 
        palette="viridis", 
        hue=top_items.index, 
        legend=False
    )
    
    plt.title(f"Top {top_n} Most Frequent Items", fontsize=15)
    plt.xlabel("Number of Transactions", fontsize=12)
    plt.ylabel("Item Name", fontsize=12)
    
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    

def plot_rules_scatter(rules_df: pd.DataFrame, out_path: str = None) -> None:
    """
    Scatter plot for Association Rules.
    X-axis: Support
    Y-axis: Confidence
    Color/Size: Lift
    """
    if rules_df is None or rules_df.empty:
        print("No rules to visualize.")
        return

    plt.figure(figsize=(10, 6))
    
    sns.scatterplot(
        data=rules_df, 
        x="support", 
        y="confidence", 
        hue="lift", 
        size="lift",
        sizes=(20, 200),
        palette="rocket_r", # Darker colors for higher lift
        alpha=0.7
    )
    
    plt.title("Association Rules: Support vs Confidence", fontsize=15)
    plt.xlabel("Support", fontsize=12)
    plt.ylabel("Confidence", fontsize=12)
    
    # Move legend outside to prevent overlapping
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0, title="Lift")
    
    plt.tight_layout()
    
    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close() 
    else:
        plt.show()

