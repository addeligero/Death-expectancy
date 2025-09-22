import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder


file = "Life Expectancy Data.csv"  
df = pd.read_csv(file)

# Drop rows nga way values
df = df.dropna()

# Encode categorical column "Status"
le = LabelEncoder()
df["Status"] = le.fit_transform(df["Status"])  

# Features (X) and Target (y)
X = df.drop(["Country", "Year", "Life expectancy "], axis=1)  # remove non-numeric and target
y = df["Life expectancy "]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train dayon baby
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse}")
print(f"R² Score (Accuracy): {r2}")

# Plot actual vs predicted
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual Life Expectancy")
plt.ylabel("Predicted Life Expectancy")
plt.title("Actual vs Predicted Life Expectancy (Linear Regression)")
plt.plot([40, 90], [40, 90], color="red", linestyle="--")  
plt.savefig("life_expectancy_plot.png", dpi=300)
