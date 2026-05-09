from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = load_diabetes()

# Create dataframe
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add target column
df['target'] = data.target

# Features and target
X = df.drop('target', axis=1)
y = df['target']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Linear Regression
# -------------------------------

lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

# -------------------------------
# Decision Tree Regressor
# -------------------------------

dt = DecisionTreeRegressor()

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------

print("LINEAR REGRESSION RESULTS")
print("MSE:", mean_squared_error(y_test, lr_pred))
print("R2 Score:", r2_score(y_test, lr_pred))

print("\nDECISION TREE RESULTS")
print("MSE:", mean_squared_error(y_test, dt_pred))
print("R2 Score:", r2_score(y_test, dt_pred))

# -------------------------------
# Graph
# -------------------------------

models = ['Linear Regression', 'Decision Tree']

scores = [
    r2_score(y_test, lr_pred),
    r2_score(y_test, dt_pred)
]

plt.bar(models, scores)

plt.title("Model Comparison")
plt.ylabel("R2 Score")
# Save Results

results = pd.DataFrame({
    'Actual Values': y_test,
    'Linear Regression Prediction': lr_pred,
    'Decision Tree Prediction': dt_pred
})

results.to_csv("results/output.csv", index=False)

print("Results saved successfully!")
plt.show()