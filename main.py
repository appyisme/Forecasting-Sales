import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

train = pd.read_csv(r'C:\Users\Himani\Documents\projects\Forecasting Sales\train.csv', parse_dates=['Date'])
store = pd.read_csv(r'C:\Users\Himani\Documents\projects\Forecasting Sales\store.csv')

df = train.merge(store, on='Store', how='left')
#print(df.shape)
#print(df.dtypes)
#print(df.head())


df = df[df['Open'] == 1]
df = df[df['Sales'] > 0]

df['CompetitionDistance'] = df['CompetitionDistance'].fillna(df['CompetitionDistance'].median())

#print(f"Rows after cleaning: {len(df):,}")
#print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")

df['Year']        = df['Date'].dt.year
df['Month']       = df['Date'].dt.month
df['Week']        = df['Date'].dt.isocalendar().week.astype(int)
df['DayOfWeek']   = df['Date'].dt.dayofweek
df['DayOfMonth']  = df['Date'].dt.day
df['IsWeekend']   = df['DayOfWeek'].isin([5,6]).astype(int)
df['Quarter']     = df['Date'].dt.quarter

#print(df[['Date','Store','Sales','Promo','SchoolHoliday']].head(10))
#print(df['Sales'].describe().round(0))



store1 = df[df['Store'] == 1].sort_values('Date')

#plt.figure(figsize=(14, 4))
#plt.plot(store1['Date'], store1['Sales'], linewidth=0.8, color='steelblue')
#plt.title('Daily sales — Store 1')
#plt.xlabel('Date')
#plt.ylabel('Sales (€)')
#plt.tight_layout()
#plt.savefig(r'C:\Users\Himani\Documents\projects\Forecasting Sales\outputs\store1_sales.png', dpi=150)
#plt.show()
#monthly = df.groupby('Month')['Sales'].mean().reset_index()
#
#plt.figure(figsize=(10, 4))
#plt.bar(monthly['Month'], monthly['Sales'], color='steelblue')
#plt.xticks(range(1,13), ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
#plt.title('Average sales by month')
#plt.ylabel('Avg daily sales (€)')
#plt.savefig(r'C:\Users\Himani\Documents\projects\Forecasting Sales\outputs\monthly_avg.png', dpi=150)

#promo_impact = df.groupby('Promo')['Sales'].mean()
#print(promo_impact)
#
#labels = ['No Promo', 'Promo Running']
#plt.figure(figsize=(6,4))
#plt.bar(labels, promo_impact.values, color=["#FFE100","#00FFAE"])
#plt.title('Average sales: promo vs no promo')
#plt.ylabel('Avg daily sales (€)')
#plt.savefig(r'C:\Users\Himani\Documents\projects\Forecasting Sales\outputs\promo_impact.png', dpi=150)
#
#
#dow = df.groupby('DayOfWeek')['Sales'].mean()
#days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
#
#plt.figure(figsize=(8,4))
#plt.bar(days, dow.values, color='steelblue')
#plt.title('Average sales by day of week')
#plt.savefig(r'C:\Users\Himani\Documents\projects\Forecasting Sales\outputs\dow_sales.png', dpi=150)


s1 = df[df['Store']==1].sort_values('Date').reset_index(drop=True)

cutoff = '2015-06-01'
train_df = s1[s1['Date'] <  cutoff]
test_df  = s1[s1['Date'] >= cutoff]
print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

#s1['MA30'] = s1['Sales'].shift(1).rolling(30).mean()
#baseline_test = s1[s1['Date'] >= cutoff].copy()
#baseline_mae = (baseline_test['Sales'] - baseline_test['MA30']).abs().mean()
#print(f"Baseline MAE: €{baseline_mae:.0f}")

from xgboost import XGBRegressor

features = ['Year','Month','Week','DayOfWeek','DayOfMonth','IsWeekend','Quarter','Promo','SchoolHoliday','StateHoliday','CompetitionDistance']

train_df['StateHoliday'] = (train_df['StateHoliday'] != '0').astype(int)
test_df['StateHoliday']  = (test_df['StateHoliday'] != '0').astype(int)

X_train = train_df[features].fillna(0)
y_train = train_df['Sales']
X_test  = test_df[features].fillna(0)
y_test  = test_df['Sales']





xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)
xgb_mae = abs(y_test.values - xgb_preds).mean()
print(f"XGBoost MAE: €{xgb_mae:.0f}")


plt.figure(figsize=(14,6))

plot_df = test_df.copy()
plot_df['Predicted'] = xgb_preds

plot_df = plot_df.sort_values('Date')

plt.plot(plot_df['Date'], plot_df['Sales'], label='Actual', linewidth=2)
plt.plot(plot_df['Date'], plot_df['Predicted'], label='XGBoost Prediction', linewidth=2)

plt.fill_between(plot_df['Date'],
                 plot_df['Sales'],
                 plot_df['Predicted'],
                 alpha=0.2)

plt.title('Sales Forecast vs Actual (XGBoost)')
plt.xlabel('Date')
plt.ylabel('Sales (€)')
plt.legend()
plt.grid(True)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(r'C:\Users\Himani\Documents\projects\Forecasting Sales\outputs\xgb_forecast.png', dpi=150)
plot_df = test_df.copy()
plot_df['Predicted'] = xgb_preds

plot_df = plot_df.sort_values('Date')

plt.figure(figsize=(12,6))

plt.plot(plot_df['Date'], plot_df['Sales'], label='Actual', linewidth=2)
plt.plot(plot_df['Date'], plot_df['Predicted'], label='Predicted', linestyle='--')

plt.title('XGBoost Forecast vs Actual')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()