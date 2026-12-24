Bash
pip install pandas scikit-learn


Code (sales_ai.py)

Python


import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Sample dataset (ad spend in USD and sales in units)
data = {
    "ads_spend": [100, 150, 200, 250, 300, 400, 500, 650, 800, 1000],
    "sales": [22, 30, 41, 49, 62, 79, 98, 128, 155, 195],
}
df = pd.DataFrame(data)

# 2. Quick exploratory data analysis (EDA)
print("Data Summary:")
print(df.describe(), "\n")
print(f"Correlation between Ad Spend and Sales: {df['ads_spend'].corr(df['sales']):.2f}\n")

# 3. Prepare data and train the Linear Regression model
X = df[["ads_spend"]]
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate the model
predictions = model.predict(X_test)
print(f"Model Accuracy (R2 Score): {r2_score(y_test, predictions):.2f}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, predictions):.2f}\n")

# 5. Predict sales for a new ad spend value
new_spend = pd.DataFrame({"ads_spend": [720]})
predicted_sales = model.predict(new_spend)[0]
print(f"Predicted sales for $720 ad spend: {predicted_sales:.1f} units")
