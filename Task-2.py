
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')  # suppress minor warnings for clean output
print("XGBoost Home Price Prediction")
df = pd.read_csv('kc_house_data.csv')
print(f"\n✅ Data loaded: {df.shape[0]} houses, {df.shape[1]} columns")
print("\n📋 First 3 rows:")
print(df.head(3))
print(f"\n🔍 Missing values per column:")
print(df.isnull().sum())
df['date'] = pd.to_datetime(df['date'])   
df['year_sold'] = df['date'].dt.year      
df['month_sold'] = df['date'].dt.month    

df = df.drop(columns=['id', 'date'])      
df['house_age'] = df['year_sold'] - df['yr_built']
df['was_renovated'] = (df['yr_renovated'] > 0).astype(int)
df['years_since_renovation'] = df.apply(
    lambda row: row['year_sold'] - row['yr_renovated']
    if row['yr_renovated'] > 0
    else row['house_age'],
    axis=1
)
print("\n New features created: house_age, was_renovated, years_since_renovation")
print(f"   Dataset now has {df.shape[1]} columns")
X = df.drop(columns=['price', 'yr_built', 'yr_renovated'])
y = df['price']

print(f"\n✅ Features (X): {X.shape[1]} columns")
print(f"   Target  (y): price")
print(f"\n   Feature list: {list(X.columns)}")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✅ Data split:")
print(f"   Training set : {X_train.shape[0]} houses (80%)")
print(f"   Test set     : {X_test.shape[0]} houses (20%)")
#tree (adds randomness)
model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0   
)
print("\n⏳ Training XGBoost model... (this takes a few seconds)")
model.fit(X_train, y_train)
print("✅ Model trained successfully!")
y_pred = model.predict(X_test)
print("\n📊 Sample predictions vs actual prices:")
print(f"{'Actual Price':>15}  {'Predicted Price':>15}  {'Difference':>12}")
print("-" * 50)
for actual, predicted in zip(y_test[:5], y_pred[:5]):
    diff = abs(actual - predicted)
    print(f"  ${actual:>12,.0f}  ${predicted:>12,.0f}  ${diff:>10,.0f}")

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("   📈 MODEL PERFORMANCE")
print("=" * 50)
print(f"   MAE  (avg error)     : ${mae:,.0f}")
print(f"   RMSE (penalized err) : ${rmse:,.0f}")
print(f"   R²   (accuracy)      : {r2:.4f} ({r2*100:.2f}%)")
print("=" * 50)

if r2 >= 0.9:
    print("   🌟 Excellent model performance!")
elif r2 >= 0.8:
    print("   ✅ Good model performance!")
else:
    print("   ⚠️  Model could be improved with more tuning.")

importances = model.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)[::-1]

print("\n🔑 Top 10 Most Important Features:")
print("-" * 40)
for i in range(min(10, len(feature_names))):
    print(f"  {i+1:2}. {feature_names[indices[i]]:<25} {importances[indices[i]]:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('🏠 XGBoost Home Price Prediction - Analysis', fontsize=14, fontweight='bold')
ax1 = axes[0, 0]
ax1.scatter(y_test, y_pred, alpha=0.3, color='steelblue', s=10)
ax1.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Perfect Prediction')
ax1.set_xlabel('Actual Price ($)')
ax1.set_ylabel('Predicted Price ($)')
ax1.set_title('Actual vs Predicted Prices')
ax1.legend()
ax2 = axes[0, 1]
top_n = 12
top_features = [feature_names[i] for i in indices[:top_n]]
top_importances = [importances[i] for i in indices[:top_n]]
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))
bars = ax2.barh(top_features[::-1], top_importances[::-1], color=colors[::-1])
ax2.set_xlabel('Importance Score')
ax2.set_title(f'Top {top_n} Feature Importances')
ax3 = axes[1, 0]
ax3.hist(y_test / 1e6, bins=50, alpha=0.6, color='steelblue', label='Actual')
ax3.hist(y_pred / 1e6, bins=50, alpha=0.6, color='orange', label='Predicted')
ax3.set_xlabel('Price (Millions $)')
ax3.set_ylabel('Count')
ax3.set_title('Price Distribution: Actual vs Predicted')
ax3.legend()
residuals = y_test.values - y_pred
ax4 = axes[1, 1]
ax4.scatter(y_pred, residuals, alpha=0.3, color='purple', s=10)
ax4.axhline(y=0, color='red', linestyle='--', linewidth=2)
ax4.set_xlabel('Predicted Price ($)')
ax4.set_ylabel('Residual (Actual - Predicted)')
ax4.set_title('Residuals Plot')

plt.tight_layout()
plt.savefig('house_price_results.png', dpi=150, bbox_inches='tight')
print("\n Plots saved as 'house_price_results.png'")
plt.show()
print("\n" + "=" * 60)
print("   PREDICT YOUR OWN HOUSE PRICE")
print("=" * 60)

sample_house = pd.DataFrame({
    'bedrooms':             [3],
    'bathrooms':            [2.0],
    'sqft_living':          [1800],
    'sqft_lot':             [5000],
    'floors':               [2],
    'waterfront':           [0],      
    'view':                 [0],       
    'condition':            [3],      
    'grade':                [7],     
    'sqft_above':           [1800],
    'sqft_basement':        [0],
    'zipcode':              [98103],
    'lat':                  [47.6],
    'long':                 [-122.3],
    'sqft_living15':        [1800],
    'sqft_lot15':           [5000],
    'year_sold':            [2015],
    'month_sold':           [6],
    'house_age':            [20],      
    'was_renovated':        [0],
    'years_since_renovation': [20]
})

predicted_price = model.predict(sample_house)[0]
print(f"\n    Sample House Details:")
print(f"      Bedrooms     : 3")
print(f"      Bathrooms    : 2")
print(f"      Living area  : 1,800 sqft")
print(f"      Grade        : 7/13")
print(f"      Waterfront   : No")
print(f"\n   Predicted Price: ${predicted_price:,.0f}")
