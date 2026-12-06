import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
pd.options.display.float_format = '{:,.2f}'.format

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "houses.csv")



def create_sample_dataset(n=1000, path=CSV_FILE):
    locations = ["Downtown", "Suburb", "Rural", "Lakeside", "Industrial"]
    loc_rate = {"Downtown": 9000, "Suburb": 6500, "Rural": 3500,
                "Lakeside": 8000, "Industrial": 4500}  # price per sq ft (INR)

    area = np.random.randint(500, 4000, n)
    bedrooms = np.clip(np.round(area / 900 + np.random.normal(0, 0.7, n)), 1, 6).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.75 + np.random.normal(0, 0.5, n)), 1, 5).astype(int)
    location = np.random.choice(locations, n)

    base = area * np.array([loc_rate[l] for l in location])
    price = base + bedrooms * 150000 + bathrooms * 100000
    price = price * np.random.normal(1, 0.05, n)  # market noise

    df = pd.DataFrame({
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location": location,
        "price": price.round(0),
    })



    for col in ["area_sqft", "bedrooms", "bathrooms", "location"]:
        idx = df.sample(frac=0.05, random_state=sum(map(ord, col))).index
        df.loc[idx, col] = np.nan

    df.to_csv(path, index=False)
    print(f"[info] Sample dataset created -> {path}")


if not os.path.exists(CSV_FILE):
    create_sample_dataset()




    df = pd.read_csv(CSV_FILE)

print("\n" + "=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

if not os. path.exists(CSV_FILE):
    create_sample_dataset()
df=pd.read_csv(CSV_FILE)    
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nData types / info:")
df.info()
print("\nStatistical summary:\n", df.describe())
print("\nMissing values per column:\n", df.isnull().sum())
print("\nAverage price by location:\n",
      df.groupby("location")["price"].mean().round(0).sort_values(ascending=False))

# Plots for data analysis (close the window to continue)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

axes[0].hist(df["price"], bins=30, color="steelblue", edgecolor="white")
axes[0].set_title("Distribution of House Prices")
axes[0].set_xlabel("Price (INR)")
axes[0].set_ylabel("Count")

axes[1].scatter(df["area_sqft"], df["price"], alpha=0.4, color="teal")
axes[1].set_title("Area vs Price")
axes[1].set_xlabel("Area (sq ft)")
axes[1].set_ylabel("Price (INR)")

df.groupby("location")["price"].mean().sort_values().plot(
    kind="barh", ax=axes[2], color="darkorange")
axes[2].set_title("Average Price by Location")
axes[2].set_xlabel("Average Price (INR)")

plt.tight_layout()
plt.show()

df = df.dropna(subset=["price"])
df = df.drop_duplicates()
df = df[(df["area_sqft"].isna()) | (df["area_sqft"] > 0)]
print("\nRows after cleaning:", len(df))




print("\nCorrelation with price (numeric features):")
print(df[["area_sqft", "bedrooms", "bathrooms", "price"]].corr()["price"].round(3))

numeric_features = ["area_sqft", "bedrooms", "bathrooms"]
categorical_features = ["location"]
features = numeric_features + categorical_features
target = "price"

X = df[features]
y = df[target]

# Missing numeric -> median + scaling | Missing location -> most frequent + one-hot
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])




X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

print("\n" + "=" * 60)
print("MODEL EVALUATION (test set)")
print("=" * 60)

results = {}
for name, reg in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", reg)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    results[name] = (pipe, pred, r2)
    print(f"{name:18s} | MAE: {mae:>12,.0f} | RMSE: {rmse:>12,.0f} | R2: {r2:.4f}")

best_name = max(results, key=lambda k: results[k][2])
best_model, best_pred, _ = results[best_name]
print(f"\nBest model: {best_name}")

# Actual vs Predicted plot
plt.figure(figsize=(6, 5))
plt.scatter(y_test, best_pred, alpha=0.5, color="darkorange")
lims = [y_test.min(), y_test.max()]
plt.plot(lims, lims, "k--", label="Perfect prediction")
plt.title(f"Actual vs Predicted ({best_name})")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.legend()
plt.tight_layout()
plt.show()



new_houses = pd.DataFrame({
    "area_sqft": [1500, 2400, 900],
    "bedrooms": [3, 4, 2],
    "bathrooms": [2, 3, 1],
    "location": ["Suburb", "Downtown", "Rural"],
})

predicted = best_model.predict(new_houses)

print("\n" + "=" * 60)
print("PREDICTIONS FOR NEW HOUSES")
print("=" * 60)
for i, row in new_houses.iterrows():
    print(f"House {i + 1}: {row['area_sqft']} sq ft, {row['bedrooms']} BHK, "
          f"{row['bathrooms']} bath, {row['location']}")
    print(f"   -> Predicted Price: Rs. {predicted[i]:,.0f} "
          f"(= Rs. {predicted[i] / 1e7:.2f} crore)\n")







print("=" * 60)
print("PREDICT YOUR OWN HOUSE")
print("=" * 60)
try:
    area = float(input("Area (sq ft): "))
    beds = int(input("Number of bedrooms: "))
    baths = int(input("Number of bathrooms: "))
    loc = input("Location (Downtown/Suburb/Rural/Lakeside/Industrial): ").strip().title()

    my_house = pd.DataFrame({
        "area_sqft": [area], "bedrooms": [beds],
        "bathrooms": [baths], "location": [loc],
    })
    my_price = best_model.predict(my_house)[0]
    print(f"\nPredicted House Price: Rs. {my_price:,.0f} (= Rs. {my_price / 1e7:.2f} crore)")
except ValueError:
    print("Invalid input. Please enter numbers for area, bedrooms and bathrooms.")
