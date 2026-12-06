# LinkedIn Video Script – Project 4: Retail – Market Basket Analysis (Association Rules)

- **Target Length:** 75 seconds (60–90s)
- **Video Title:** Supermarket Market Basket Analysis with Apriori Algorithm | Growfinix ML Internship (Project 4)
- **Video Description:** Mining 9,835 real supermarket transactions across 169 products using Mlxtend's Apriori algorithm to discover 333 frequent itemsets and 168 high-lift association rules for retail cross-selling and store layout planning.
- **Visual Theme:** Dark retail-tech theme (`#14213D`), viridis/teal (`#2A9D8F`) & coral (`#E76F51`), basket network overlays.
- **Copyright-Safe Music Suggestions:**
  - *YouTube Audio Library*: "Bright Tech Groove" / "Minimal Innovation"
  - *Pixabay Music*: "Upbeat Retail Tech" (Royalty-Free)

---

## Scene-by-Scene Storyboard & Narration Script

| Time | Scene | Visual / Screen Recording | Text Overlay | Narration Script |
| :--- | :--- | :--- | :--- | :--- |
| **0:00–0:09** | **Title & Hook** | Title card: `People who buy bread also buy butter — proved with data` | `Project 4: Market Basket Analysis` / `Apriori & Association Rules` | "Ever wondered how supermarkets decide which products sit side by side—or how carts recommend add-ons at checkout? For Project 4 at Growfinix, I built a Market Basket Analysis engine." |
| **0:09–0:22** | **Dataset & Basket Encoding** | Show `groceries.csv` + `eda_top_products_and_basket_size.png` | `9,835 Baskets • 169 Products` / `TransactionEncoder One-Hot Matrix` | "Using 9,835 real supermarket transactions across 169 grocery items, I cleaned product labels, inspected basket sizes averaging 4.4 items, and encoded every receipt into a boolean matrix with Mlxtend's `TransactionEncoder`." |
| **0:22–0:37** | **Apriori & Metrics Explained** | Show `market_basket_analysis.py`: `apriori(..., min_support=0.01)` & `association_rules(...)` | `Support • Confidence • Lift` / `333 Frequent Itemsets • 168 Rules` | "Next, I applied the Apriori algorithm with 1% minimum support, discovering 333 frequent itemsets and 168 strong association rules—evaluated by Support, Confidence, and Lift above 1.2." |
| **0:37–0:58** | **Top Rules & Visualization** | Zoom into `association_rules_visualization.png` (Support vs Confidence scatter + Top 12 Lift bars) | `Top Lift: 3.30x` / `citrus fruit + other veg -> root veg` | "The strongest rule—citrus fruit plus other vegetables predicting root vegetables—achieved a 3.30 Lift, meaning shoppers are over 3 times more likely to buy them together! Similarly, curd plus whole milk predicted yogurt with 38.5% confidence." |
| **0:58–1:15** | **Retail Impact & Closing** | Strategy slide (Cross-selling, Bundles, Store Planning) + Growfinix Closing Screen | `Growfinix ML Internship • Month 1` / `github.com/akshith4578-cpu` | "Retailers turn these rules into smart checkout recommendations, meal bundles, and strategic aisle layouts. Check out the notebook and CSV rule tables in my Growfinix GitHub repo!" |

---

## Recording & Editing Instructions (OBS Studio + CapCut)
1. **OBS Studio**: Record `Project-4-Market-Basket-Analysis/notebook.ipynb` showing the `TransactionEncoder`, `apriori`, and `association_rules` table + charts.
2. **CapCut**: Highlight `Lift = 3.2950` and `Confidence = 0.5862` rows in the rules table, keep background music at `-20 dB`, export `1080p MP4`.

---

## LinkedIn Post Caption

```text
🛒 Project 4/5 Complete — Market Basket Analysis with Apriori (Growfinix ML Internship)

How do retailers turn raw checkout receipts into smart "Frequently Bought Together" recommendations?

For Project 4 of my Growfinix Machine Learning Internship, I analyzed 9,835 supermarket transactions across 169 products using `mlxtend`:

🔹 Preprocessing: Cleaned item strings and built a 9,835 × 169 boolean basket matrix via `TransactionEncoder`.
🔹 Pattern Mining: Applied Apriori (`min_support = 0.01`) to extract 333 frequent itemsets (`245` multi-item).
🔹 Association Rules: Filtered 168 high-value rules (`lift >= 1.2`, `confidence >= 0.25`).

📊 Standout Product Associations:
• `citrus fruit, other vegetables -> root vegetables` | Support: 1.04% | Confidence: 35.92% | Lift: 3.30x
• `citrus fruit, root vegetables -> other vegetables` | Support: 1.04% | Confidence: 58.62% | Lift: 3.03x
• `curd, whole milk -> yogurt` | Support: 1.01% | Confidence: 38.52% | Lift: 2.76x

Retailers can immediately apply these insights to digital cross-selling, promotional meal bundles, and physical shelf placement.

🔗 Full code, notebook & exported rule tables on GitHub:
https://github.com/akshith4578-cpu/Growfinix-ML-Predictive-Analytics

#MarketBasketAnalysis #Apriori #AssociationRules #RetailAnalytics #DataScience #MachineLearning #Python #Mlxtend #Growfinix
```
