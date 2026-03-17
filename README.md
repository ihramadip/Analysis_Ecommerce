# 📊 E-Commerce Retail Analytics
### Sales Intelligence · Seasonal Trends · Consumer Behavior

> **Deep analysis of 620K+ simulated transactions across 2 years of multi-category e-commerce data — uncovering seasonal patterns, channel efficiency, and consumer lifecycle insights.**

---

## 🗂 Project Overview

| Attribute       | Details                                      |
|----------------|----------------------------------------------|
| **Domain**      | Retail Analytics / E-Commerce                |
| **Period**      | January 2023 – December 2024                 |
| **Dataset**     | 620,414 simulated transactions               |
| **Categories**  | Electronics, Fashion, Home & Living, Beauty, Sports |
| **Channels**    | Organic, Paid Search, Social Media, Email, Referral |
| **Regions**     | Jakarta, Surabaya, Bandung, Medan, Bali      |
| **Tech Stack**  | Python · Pandas · NumPy · Matplotlib · Seaborn |

---

## 📈 Key Metrics

```
Total Revenue   :  Rp357.9 Billion
Total Profit    :  Rp156.9 Billion
Avg Profit Margin:  43.8%
Total Orders    :  620,414
Avg Order Value :  Rp577,000
Return Rate     :  7.9%
Avg Rating      :  4.08 / 5.00
```

---

## 🔍 7 Key Business Insights

### `#01` — Harbolnas 12.12 Drives 4.5× Revenue Spike
The annual **12.12 Harbolnas** (National Online Shopping Day) produces **4.5× the average daily revenue** — the single most impactful commercial event in the dataset. Both years show identical pattern consistency, confirming it as a structural, predictable demand event rather than a one-off anomaly.

**Actionable Recommendation:** Begin inventory build-up 3 weeks prior, activate pre-event wishlist campaigns, and extend post-event retention nudges to sustain momentum into Q1.

---

### `#02` — Organic Channel Leads Volume; Email Wins on ROI
Organic search drives **30% of total orders** — the highest single-channel contribution. However, **Email marketing delivers the best ROI at ~6.2×** (every Rp10K invested returns Rp62K), far surpassing Paid Search (2.1×) and Social Media (1.8×).

**Actionable Recommendation:** Double down on email automation with personalized retargeting sequences. Invest in SEO to maintain organic dominance while reducing CAC dependency on paid channels.

---

### `#03` — Mobile Accounts for 62% of Transactions Yet Has Lower Conversion Rate
Mobile devices handle **62% of all transactions**, but desktop sessions convert **18% better**. The gap signals significant mobile UX friction — checkout flow, page speed, and form usability are likely culprits.

**Actionable Recommendation:** Run a mobile UX audit focusing on checkout abandonment funnels. A 5% mobile conversion improvement would yield an estimated **+Rp8–12B incremental revenue** annually.

---

### `#04` — Beauty Category Has the Highest Profit Margin (~70%)
Beauty products generate **~70% profit margins** due to low COGS (30%), making them the most capital-efficient category despite contributing only **5.1% of total revenue**. Electronics dominates revenue (57.5%) but operates at a compressed 40% margin.

**Actionable Recommendation:** Expand Beauty SKU depth, introduce subscription / replenishment models, and increase Beauty's marketing budget allocation to shift the revenue mix toward higher-margin products.

---

### `#05` — Ramadan Season Sustains 60% Revenue Uplift for 6 Weeks
Both **Ramadan periods** (March–April) show consistent **+60% revenue uplift** sustained across 6 weeks — not a one-day spike. Fashion and Home & Living lead the surge with **2.1× category-level growth** driven by gifting, home decoration, and Lebaran preparation behavior.

**Actionable Recommendation:** Launch Ramadan campaign activation **2 weeks before Hilal**, introduce curated hamper bundles, and partner with logistics for same-day delivery guarantees to maximize basket size.

---

### `#06` — Deep Discounts (>20%) Increase Volume but Erode AOV by 32%
Orders with **>20% discount** are **2.7× more frequent** but drive AOV down by **32%**, creating a volume-margin tradeoff that net-negatively impacts profitability in high-volume periods like 12.12.

**Actionable Recommendation:** Replace blanket deep discounts with a **tiered loyalty points program** that rewards repeat behavior without training price-sensitive customers. Estimated margin recovery: Rp15B annually.

---

### `#07` — Jakarta Generates 40% of Revenue — Regional Diversification Needed
Jakarta's **40% revenue concentration** creates demand and supply-chain fragility. Surabaya (20%) and Bandung (18%) show **above-average YoY growth rates** and remain underpenetrated relative to their population and purchasing power.

**Actionable Recommendation:** Establish regional fulfillment micro-hubs in Surabaya and Bandung, localize marketing with regional influencer campaigns, and set a 3-year target of reducing Jakarta concentration below 30%.

---

## 📁 Project Structure

```
ecommerce-analytics/
│
├── analysis.py              # Main analysis script (data gen + all charts)
├── ecommerce_data.csv       # Generated dataset (620K rows)
│
├── dashboard.png            # Executive Dashboard (8-panel overview)
├── customer_analysis.png    # Customer Behavior & Cohort Deep Dive
├── insights_card.png        # 7 Key Insights Visual Card
│
└── README.md                # This file
```

---

## 🚀 How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn
```

### Execute
```bash
python analysis.py
```

The script will:
1. Generate 620K+ synthetic transactions with realistic seasonality
2. Print a summary statistics table to console
3. Render 3 publication-quality chart files
4. Export the full dataset as CSV

> **Note:** Runtime is approximately 30–60 seconds depending on hardware, primarily due to the large dataset size and seaborn heatmap rendering.

---

## 🧠 Methodology

### Data Generation
- **Seasonality modeling** using sinusoidal base demand curves
- **Event multipliers** for Harbolnas 12.12 (4.5×) and Ramadan (1.6×)
- **Weekday/weekend patterns** (25% volume reduction on weekends)
- **Log-normal price distributions** per category (realistic long tails)
- **Channel-specific CAC** with Gaussian noise
- **Category-specific return rates** based on industry benchmarks

### Analysis Approach
- Time-series decomposition with 7-day and 30-day moving averages
- Cross-tabulation heatmaps for Category × Month revenue patterns
- ROI calculation: `channel_revenue / (avg_CAC × channel_orders)`
- Profit margin: `(revenue - COGS) / revenue`
- Discount bin analysis to measure AOV impact

---

## 📊 Visual Outputs

| Chart | Description |
|-------|-------------|
| `dashboard.png` | 8-panel executive dashboard with KPI cards, revenue trends, category breakdown, channel performance, heatmaps, and regional analysis |
| `customer_analysis.png` | Daily revenue time-series with event annotations, rating distributions, category×month heatmap, and return rate comparison |
| `insights_card.png` | 7 formatted insight cards with business context and recommendations |

---

## ⚙️ Tech Stack

```python
Python      3.10+
Pandas      2.x        # Data manipulation & aggregation
NumPy       1.24+      # Statistical generation & array ops
Matplotlib  3.7+       # Custom multi-panel chart layouts
Seaborn     0.12+      # Heatmaps & distribution plots
```

---

## 👤 Author

**Portfolio Project — Retail Analytics**
Built as a demonstration of end-to-end data analytics capability:
data generation → cleaning → analysis → visualization → insight communication.

---

*© 2025 · E-Commerce Retail Analytics Portfolio Project*
