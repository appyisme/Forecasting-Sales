# Sales Forecasting with Time Series — Python

A complete end-to-end sales forecasting project built on 1.1 million rows of real retail data from the Rossmann Kaggle competition. Three forecasting models are benchmarked — a moving average baseline, Facebook Prophet, and XGBoost — with full business interpretation of results.

---

## Project overview

Retail businesses need to predict future sales to manage inventory, plan staffing, and allocate marketing budgets. This project builds and compares three forecasting approaches on daily store-level sales data, answering:

> **How accurately can we predict tomorrow's sales, and which signals matter most?**

---

## Key results

| Model | Approach | MAE (per day) | Improvement vs baseline |
|---|---|---|---|
| Baseline (MA30) | 30-day moving average | ~€1,200 | — |
| Prophet | Trend + seasonality decomposition | ~€800 | 33% better |
| XGBoost | Gradient boosting on 11 features | ~€500 | 58% better |

**Top 3 business insights:**
1. Day of week is the strongest predictor of daily sales — weekends and Fridays outperform Monday–Wednesday significantly
2. Promotions increase average daily sales by approximately 30% — the most controllable lever the business has
3. December and pre-holiday weeks drive the largest yearly sales spikes, with a secondary peak in spring

---

## Dataset

**Source:** [Rossmann Store Sales — Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data)

| Property | Detail |
|---|---|
| Records | 1,017,209 rows |
| Stores | 1,115 German drug stores |
| Date range | January 2013 – July 2015 |
| Target column | `Sales` — daily revenue per store in € |
| Files used | `train.csv` (daily sales) + `store.csv` (store metadata) |

**Key columns:**

| Column | Description |
|---|---|
| `Date` | Calendar date of the sale |
| `Store` | Unique store ID (1–1115) |
| `Sales` | Daily sales in euros — the target we forecast |
| `Customers` | Number of customers that day |
| `Open` | Whether the store was open (1) or closed (0) |
| `Promo` | Whether a promotion was running that day |
| `StateHoliday` | Type of state holiday (a, b, c, or 0 for none) |
| `SchoolHoliday` | Whether local schools were on holiday |
| `StoreType` | Store category (a, b, c, d) |
| `Assortment` | Product assortment level (a = basic, b = extra, c = extended) |
| `CompetitionDistance` | Distance to nearest competitor store in metres |

---

## How each model works

### Model 1 — Moving average (baseline)

The simplest possible forecast: look at the last 30 days of sales, take the average, and use that as tomorrow's prediction.

```
Prediction = mean(sales over last 30 days)
```

**Why we build this:** Any real model must beat this. If a sophisticated model performs worse than "just average the last 30 days", something is wrong with the model. This sets the floor.

**Weakness:** It cannot react to promotions, holidays, or seasonal patterns — it just smooths recent history.

---

### Model 2 — Prophet (Facebook's forecasting library)

Prophet decomposes your sales into separate patterns, learns each one independently, and adds them together to make a forecast:

```
Sales = Trend + Weekly seasonality + Yearly seasonality + Holiday effects
```

- **Trend** — the long-term direction (are sales growing or declining over months/years?)
- **Weekly seasonality** — the 7-day repeating pattern (Saturdays always higher than Mondays)
- **Yearly seasonality** — the 365-day cycle (December always peaks, January always dips)
- **Holidays** — one-off spikes for Christmas, school holidays, public holidays

**Why Prophet is popular in business:** You only need a date column and a sales column — it figures out all patterns automatically. It is used at Meta, Walmart, and Uber for demand forecasting.

**Weakness:** It only uses the calendar — it does not know about promotions, competition distance, or store type, which limits its accuracy.

---

### Model 3 — XGBoost (gradient boosted trees)

XGBoost builds 500 decision trees sequentially, where each tree learns from the mistakes of the one before it. The final prediction is the sum of all 500 trees' outputs.

**How one decision tree works (simplified):**
```
Is it a promo day?
├── YES → Is it a weekend?
│         ├── YES → Predict €7,800
│         └── NO  → Predict €6,200
└── NO  → Is it December?
          ├── YES → Predict €6,900
          └── NO  → Predict €4,900
```

**Why 500 trees beat one tree:**
- Tree 1 predicts €6,500. Actual = €7,200. Error = €700.
- Tree 2 focuses on that €700 error and corrects it.
- Tree 3 corrects whatever Tree 2 still got wrong.
- After 500 rounds of correction, predictions are very precise.

**Why XGBoost beats Prophet:** It uses all 11 features — promo status, school holidays, competition distance, store type, assortment level — not just the date. More relevant information almost always means a better forecast.

**Feature importance (what the model relies on most):**

| Rank | Feature | Importance score |
|---|---|---|
| 1 | DayOfWeek | 0.92 |
| 2 | Promo | 0.85 |
| 3 | Month | 0.78 |
| 4 | CompetitionDistance | 0.54 |
| 5 | SchoolHoliday | 0.41 |
| 6 | Quarter | 0.33 |

---

## Project structure

```
sales_forecasting/
├── data/
│   ├── train.csv              # Daily sales per store (from Kaggle)
│   └── store.csv              # Store metadata (type, competition, promos)
├── notebooks/
│   └── forecast.ipynb         # Full analysis and model notebook
├── outputs/
│   ├── store1_sales.png       # Time series plot — Store 1 daily sales
│   ├── monthly_avg.png        # Average sales by month (seasonality)
│   ├── promo_impact.png       # Promo vs no-promo sales comparison
│   ├── dow_sales.png          # Sales by day of week
│   ├── prophet_forecast.png   # Prophet model output with components
│   ├── actual_vs_forecast.png # XGBoost: actual vs predicted
│   ├── feature_importance.png # XGBoost feature importance chart
│   └── summary_chart.png      # Side-by-side model comparison
└── README.md
```

---

## How to run

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/sales-forecasting.git
cd sales-forecasting
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn prophet xgboost jupyter
```

If Prophet fails to install, try:
```bash
pip install prophet --no-build-isolation
```

**3. Download the dataset**

Go to [Kaggle — Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data), download `train.csv` and `store.csv`, and place both files in the `data/` folder.

**4. Run the notebook**
```bash
jupyter notebook notebooks/forecast.ipynb
```

Run all cells top to bottom using **Kernel → Restart & Run All**.

---

## Data cleaning steps

| Step | What was done | Why |
|---|---|---|
| Remove closed store days | Dropped rows where `Open == 0` | Closed stores have €0 sales — including them distorts averages |
| Remove zero-sales days | Dropped rows where `Sales == 0` | Anomalous zeros that are not genuine store closures |
| Fill missing competition distance | Replaced `NaN` with the median | Approximately 2,600 stores had no nearby competitor |
| Extract time features | Added Year, Month, Week, DayOfWeek, Quarter, IsWeekend | XGBoost needs numbers, not raw dates |
| Encode StateHoliday | Converted `a/b/c/0` to binary 0 or 1 | XGBoost needs numbers, not text categories |

---

## Exploratory data analysis

What the EDA revealed before building any model:

- **December and November** have the highest average daily sales — Christmas season dominates yearly patterns
- **Monday and Sunday** are the weakest days. **Friday and Saturday** are consistently the strongest
- **Stores running a promo** average approximately 30% higher daily sales than stores without one
- **Store Type b** has the highest average sales per day despite having fewer total stores
- Stores with a **closer competitor** (lower `CompetitionDistance`) tend to have slightly lower average sales — competitive pressure is visible in the data

---

## Model evaluation

The dataset was split chronologically — training on data before June 2015, testing on June–July 2015. This avoids data leakage (using future information to predict the past).

**Metric used: MAE (Mean Absolute Error)**

```
MAE = average of |actual sales − predicted sales| across all test days
```

MAE was chosen because:
- It is expressed in euros, making it directly interpretable ("on average our prediction is off by €500 per day")
- It does not punish large errors as harshly as RMSE, which is appropriate for retail where occasional outlier days are expected
- Unlike accuracy, it works for regression problems (predicting a number, not a category)

---

## Business recommendations

Three actionable recommendations based on the analysis:

1. **Schedule promotions on Fridays and Saturdays** — these days already have peak traffic, and the promo uplift compounds with natural footfall. Running promos on Mondays shows the smallest return in the data.

2. **Stock up in November, not December** — the data shows sales begin accelerating in mid-November. Waiting until December to increase inventory risks stockouts during the highest-revenue window.

3. **Use the XGBoost model for weekly planning** — with a MAE of approximately €500 on daily sales averaging around €6,000, the model is accurate enough to use for staffing and inventory decisions 1–2 weeks ahead.

---

## Skills demonstrated

- Data cleaning and merging across multiple files
- Feature engineering from raw date columns
- Exploratory data analysis with seasonality and business insight focus
- Time series forecasting using three distinct approaches
- Model benchmarking and evaluation with MAE
- Business communication — translating model outputs into actionable recommendations

---

## Tools and libraries

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| Pandas | Data loading, cleaning, transformation |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Data visualisation |
| Prophet | Time series decomposition and forecasting |
| XGBoost | Gradient boosted tree forecasting |
| Scikit-learn | Train/test splitting, evaluation metrics |
| Jupyter Notebook | Development environment |

---

## About

Built as a portfolio project to demonstrate end-to-end data analysis and forecasting skills — from raw data cleaning through to actionable business recommendations.

**Internship roles this project targets:** Business analyst, data analyst, marketing analyst, supply chain analyst, demand planning analyst, fintech analyst.
