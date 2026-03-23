# ============================================================
#  COGNIFYZ ML INTERNSHIP — TASK 1
#  Predict Restaurant Ratings
#  Author: Ankita Laha
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("All libraries loaded successfully!")

# ── LOAD DATA ────────────────────────────────────────────────
df = pd.read_csv(r'C:\Users\Ankita\Desktop\cognifyz_task1\Dataset .csv', encoding='latin-1')
print(f"\nDataset loaded! Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ── EXPLORE ──────────────────────────────────────────────────
print("\nMissing values:")
print(df.isnull().sum())

# ── CLEAN DATA ───────────────────────────────────────────────
# Drop useless columns
drop_cols = ['Restaurant ID', 'Restaurant Name', 'Address',
             'Locality', 'Locality Verbose', 'Rating color',
             'Rating text', 'Switch to order menu']

# Only drop columns that actually exist in the dataset
drop_cols = [c for c in drop_cols if c in df.columns]
df.drop(drop_cols, axis=1, inplace=True)

# Fix missing Cuisines
df['Cuisines'].fillna('Unknown', inplace=True)

# Encode Yes/No columns
for col in ['Has Table booking', 'Has Online delivery', 'Is delivering now']:
    if col in df.columns:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

# Encode City and Currency
le = LabelEncoder()
if 'City' in df.columns:
    df['City'] = le.fit_transform(df['City'])
if 'Currency' in df.columns:
    df['Currency'] = le.fit_transform(df['Currency'])

# Extract cuisine count
df['Cuisine_count'] = df['Cuisines'].apply(lambda x: len(str(x).split(',')))
df.drop('Cuisines', axis=1, inplace=True)

print("\nData after cleaning:")
print(df.head())
print(f"Shape after cleaning: {df.shape}")

# ── SEPARATE FEATURES AND TARGET ─────────────────────────────
X = df.drop('Aggregate rating', axis=1)
y = df['Aggregate rating']

# Remove unrated restaurants (rating = 0)
mask = y > 0
X = X[mask]
y = y[mask]

print(f"\nSamples after removing unrated restaurants: {len(X)}")

# ── TRAIN TEST SPLIT ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training rows: {len(X_train)}")
print(f"Testing rows:  {len(X_test)}")

# ── TRAIN ALL 3 MODELS ───────────────────────────────────────
print("\nTraining models...")

lr = LinearRegression()
lr.fit(X_train, y_train)
print("Linear Regression done!")

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
print("Decision Tree done!")

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print("Random Forest done!")

# ── EVALUATE ─────────────────────────────────────────────────
print("\n" + "="*50)
print(f"{'Model':<25} {'MSE':>8} {'R² Score':>10}")
print("="*50)

for name, model in [('Linear Regression', lr),
                     ('Decision Tree', dt),
                     ('Random Forest', rf)]:
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)
    print(f"{name:<25} {mse:>8.4f} {r2:>10.4f}")

print("="*50)
print("Lower MSE = better  |  Higher R² = better")

# ── FEATURE IMPORTANCE CHART ─────────────────────────────────
importances = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values()

plt.figure(figsize=(8, 6))
importances.plot(kind='barh', color='steelblue')
plt.title('Which features affect restaurant rating the most?')
plt.xlabel('Importance score')
plt.tight_layout()
plt.show()

print("\nTask 1 complete!")
