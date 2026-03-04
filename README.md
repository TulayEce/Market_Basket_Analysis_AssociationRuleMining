# Market Basket Analysis with Association Rule Mining

**Course:** Artificial Intelligence and Data Science  
**Student:** Tulay Ece Yildirim  
**Academic Year:** Fall_2025/2026

---

## Table of Contents

- [Overview](#overview)
- [Project Goals](#project-goals)
- [Key Results](#key-results)
- [Quick Start Guide](#quick-start-guide)
- [Project Structure](#project-structure)
- [CLI Arguments](#cli-arguments)
- [Methodology](#methodology)
- [Parameter Scenarios](#parameter-scenarios)
- [Example Output](#example-output)
- [Dependencies](#dependencies)
- [Documentation](#documentation)


**Note:** For detailed theoretical background and in-depth analysis, please refer to the full project report PDF.

---

## Overview

This project analyzes 9,835 grocery transactions to discover strong product associations using frequent itemset mining. The system generates actionable association rules (e.g., "Customers who buy X are likely to buy Y") and implements a prototype recommendation engine.

### Key Features

- **Dual Algorithm Implementation**: Apriori and FP-Growth with performance comparison
- **Comprehensive Analysis**: EDA, parameter sensitivity, and rule visualization
- **Recommendation Engine**: Real-time product suggestions based on basket contents
- **Professional Visualizations**: High-quality plots for reports
- **Interactive Notebooks**: Jupyter notebooks with widgets for exploration


---

## Project Goals

1. Discover frequent itemsets and association rules from transaction data
2. Compare algorithmic efficiency (Apriori vs FP-Growth)
3. Evaluate rule quality using Support, Confidence, and Lift metrics
4. Build a prototype recommendation system for cross-selling

---

## Key Results

- **9,835 transactions** analyzed across **169 unique items**
- **125 association rules** generated with balanced parameters
- **FP-Growth ~20% faster** than Apriori on this dataset
- Strong associations discovered (e.g., Beef → Root Vegetables, Lift > 3.0)

---

## Quick Start Guide

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

```bash
# Clone the repository (or download the project)
cd Market_Basket_Analysis_AssociationRuleMining 

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run analysis with both algorithms
python src/main.py --method both --min_support 0.01 --min_confidence 0.3

# Run only FP-Growth (faster)
python src/main.py --method fpgrowth --min_support 0.01 --min_confidence 0.3

# Get product recommendations
python src/main.py --recommend "whole milk,yogurt" --top_n_recs 5

# Try different parameter scenarios
python src/main.py --method fpgrowth --min_support 0.005 --min_confidence 0.2  # Loose
python src/main.py --method fpgrowth --min_support 0.02 --min_confidence 0.45   # Strict
```

---

## Project Structure

```
project/
├── src/                    # Source code package
│   ├── main.py       	  	 # CLI entry point for running experiments
│   ├── preprocess.py  	     # Data loading and text cleaning logic
│   ├── encoding.py		       # One-hot encoding transformation
│   ├── mining.py    		     # Implementation of Apriori & FP-Growth
│   ├── rules.py     		     # Rule generation and filtering (Lift/Confidence)
│   ├── viz.py       		     # Plotting functions for report figures
│   └── recommender.py 	     # Prototype recommendation logic
├── notebooks/        		  # Jupyter notebooks for interactive analysis
│    ├── 01_EDA.ipynb   	   # Exploratory Data Analysis
│    └── 02_results.ipynb    # Results visualization and prototype UI
├── data/		              	# Raw input dataset (groceries.csv)
├── outputs/		          	# Generated figures and result CSVs
├── report/		          	  # Project report
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## CLI Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data` | str | `data/groceries.csv` | Path to CSV file |
| `--method` | str | `both` | Algorithm: `apriori`, `fpgrowth`, or `both` |
| `--min_support` | float | `0.01` | Minimum support threshold (0-1) |
| `--min_confidence` | float | `0.3` | Minimum confidence threshold (0-1) |
| `--max_len` | int | `4` | Maximum itemset size |
| `--top_n_items` | int | `20` | Number of items in frequency plot |
| `--recommend` | str | `""` | Comma-separated items for recommendations |
| `--top_n_recs` | int | `5` | Number of recommendations to show |
| `--out` | str | `outputs` | Output directory path |

---

## Methodology

### Data Preprocessing
1. Load transaction data from CSV
2. Clean and normalize item names (lowercase, strip whitespace)
3. Transform to one-hot encoded matrix (9835 × 169)

### Frequent Itemset Mining
- **Apriori**: Bottom-up candidate generation with level-wise pruning
- **FP-Growth**: Compact FP-tree structure with recursive mining

### Association Rule Generation
Rules evaluated using three metrics:
- **Support**: P(A ∪ B) - Frequency of itemset
- **Confidence**: P(B|A) - Reliability of the rule
- **Lift**: P(B|A) / P(B) - Strength of association

### Recommendation System
Composite scoring function: `Score = Confidence × Lift`
- Balances reliability (confidence) with specificity (lift)
- Filters items already in basket
- Returns top-N ranked recommendations

---

## Parameter Scenarios

| Scenario | Min Support | Min Confidence | Rules Found | Use Case |
|----------|-------------|----------------|-------------|----------|
| **Loose** | 0.005 (0.5%) | 0.2 (20%) | ~892 | Discover niche patterns |
| **Balanced** | 0.01 (1%) | 0.3 (30%) | ~125 | Optimal balanced case |
| **Strict** | 0.02 (2%) | 0.45 (45%) | ~6 | Only strongest patterns |

---

## Example Output

```
Starting Analysis...
Dataset: data/groceries.csv
Settings: Support=0.01, Confidence=0.3, Method=both

Loaded 9835 transactions in 0.0234 sec
Unique items: 169
Avg basket size: 4.41

--- Running Method: APRIORI ---
[apriori] itemsets: 333
[apriori] rules: 125

--- Running Method: FPGROWTH ---
[fpgrowth] itemsets: 333
[fpgrowth] rules: 125

========================================
----- ALGORITHM COMPARISON -----
========================================
Metric          | Apriori    | FP-Growth
----------------------------------------
Total Time      | 1.2453s    | 0.9876s
Rules Found     | 125        | 125
========================================

Generating Recommendations for basket: ['whole milk', 'yogurt']

Recommended Items:
   - other vegetables (Score: 1.2847)
   - tropical fruit (Score: 1.1923)
   - rolls/buns (Score: 1.1456)
   - root vegetables (Score: 1.0934)
   - soda (Score: 1.0621)
```

---

## Dependencies

```
pandas>=1.3.0        # Data manipulation
numpy>=1.21.0        # Numerical operations
matplotlib>=3.4.0    # Plotting
seaborn>=0.11.0      # Statistical visualizations
mlxtend>=0.19.0      # Association rule mining algorithms
ipykernel>=6.0.0     # Jupyter notebook support
ipywidgets>=7.6.0    # Interactive widgets
```

---

## Documentation

- **Full Report**: See [report/Market_Basket_Analysis_ProjectReport.pdf](https://github.com/TulayEce/Market_Basket_Analysis_AssociationRuleMining/blob/main/report/Market_Basket_Analysis_ProjectReport.pdf)
- **EDA Notebook**: `notebooks/01_EDA.ipynb` - Data exploration and statistics
- **Results Notebook**: `notebooks/02_results.ipynb` - Rule analysis and interactive demo

---
## References

- Dataset: [Groceries Market Basket Dataset](https://www.kaggle.com/datasets/irfanasrullah/groceries) on Kaggle
- Algorithms: Agrawal et al. (1994) - Fast Algorithms for Mining Association Rules
- Course materials: UNIMORE AI & Data Science program

---

**Project Repository:** https://github.com/TulayEce/Market_Basket_Analysis_AssociationRuleMining.git 

