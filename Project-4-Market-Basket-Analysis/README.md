# Project 4: Retail – Market Basket Analysis (Association Rules)

## Objective
Discover frequently co-purchased grocery products using the **Apriori algorithm** and **Association Rule Mining**, computing **Support**, **Confidence**, and **Lift** to power retail recommendations and store planning.

## Dataset
- **Source**: Machine Learning with R Datasets (`groceries.csv`)
- **Transactions**: `9,835` supermarket baskets (`7,676` multi-item baskets)
- **Products**: `169` unique grocery categories (average basket size: `4.41` items, max: `32`)
- **Cleaning**: Trimmed trailing spaces, removed empty entries, deduplicated repeated items per basket, and transformed baskets into a `9,835 x 169` boolean matrix using `TransactionEncoder`.

## Tech Stack
- Python, Pandas, NumPy
- Mlxtend (`TransactionEncoder`, `apriori`, `association_rules`)
- Matplotlib, Seaborn

## Results Summary
- **Frequent Itemsets (`min_support = 0.01`)**: `333` total (`245` multi-item itemsets)
- **Association Rules (`lift >= 1.2`, `confidence >= 0.25`)**: `168` rules
- **Top 5 Individual Items**: `whole milk` (25.55%), `other vegetables` (19.35%), `rolls/buns` (18.39%), `soda` (17.44%), `yogurt` (13.95%)

### Top Association Rules by Lift

| Antecedent(s) | Consequent(s) | Support | Confidence | Lift |
| :--- | :--- | :---: | :---: | :---: |
| `citrus fruit, other vegetables` | `root vegetables` | 0.0104 | 0.3592 | **3.2950** |
| `other vegetables, tropical fruit` | `root vegetables` | 0.0123 | 0.3428 | **3.1448** |
| `beef` | `root vegetables` | 0.0174 | 0.3314 | **3.0404** |
| `citrus fruit, root vegetables` | `other vegetables` | 0.0104 | **0.5862** | 3.0296 |
| `curd, whole milk` | `yogurt` | 0.0101 | 0.3852 | 2.7614 |

## Retail Applications
1. **Product Recommendations**: Suggest `root vegetables` or `yogurt` dynamically at digital checkout when shoppers add `other vegetables`, `citrus fruit`, or `curd + whole milk`.
2. **Promotional Bundling**: Create meal-prep bundles (e.g., `beef + root vegetables`, `tropical fruit + yogurt`) to lift average basket value.
3. **Store Layout Planning**: Co-locate high-lift complements (`yogurt`, `curd`, `whipped/sour cream`) and place anchor staples (`whole milk`, `other vegetables`) strategically across aisles.

## Visualizations

| Top Products & Basket Sizes | Association Rules Visualization |
| :---: | :---: |
| ![EDA Products](results/eda_top_products_and_basket_size.png) | ![Association Rules](results/association_rules_visualization.png) |

## How to Run
```bash
cd Project-4-Market-Basket-Analysis
python src/market_basket_analysis.py
```
Or open and execute `notebook.ipynb`.
