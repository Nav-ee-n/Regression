
# Regression in Machine Learning

## 1. What is Regression?

Regression is a supervised Machine Learning technique used to predict continuous numerical values based on input features.

It learns the relationship between independent variables (features) and a dependent variable (target).

Examples:
- Predicting house prices
- Estimating salaries based on experience
- Forecasting sales and revenue
- Predicting temperature or demand

## 2. Types of Regression

| Type | Description |
|---|---|
| Simple Linear Regression | Predicts a numerical target using one feature |
| Multiple Linear Regression | Uses multiple features to predict a target |
| Polynomial Regression | Models non-linear relationships using polynomial features |
| Ridge Regression | Uses L2 regularization to reduce overfitting |
| Lasso Regression | Uses L1 regularization and can eliminate less important features |
| Elastic Net Regression | Combines L1 and L2 regularization |

## 3. Linear Regression

Linear Regression models the relationship between input features and a continuous target using a linear equation.

### Simple Linear Regression

Uses one independent variable to predict the target.

The equation is:

y = b0 + b1x

Where:
- y: Predicted target value
- x: Input feature
- b0: Intercept
- b1: Slope or coefficient

### Multiple Linear Regression

Uses multiple independent variables.

y = b0 + b1x1 + b2x2 + ... + bnxn

For example, house prices can be predicted using area, number of bedrooms, location, and age of the property.

## 4. How Linear Regression Works

1. Collect and preprocess the dataset.
2. Separate input features (X) and target values (y).
3. Split the data into training and testing sets.
4. Fit a linear model to the training data.
5. Calculate predictions for the test data.
6. Evaluate the model using regression metrics.

### Least Squares Method

Linear Regression commonly uses the Ordinary Least Squares (OLS) method.

It finds the coefficients that minimize the sum of squared differences between actual and predicted values.

These differences are called residuals.

## 5. Important Regression Concepts

| Concept | Description |
|---|---|
| Coefficient | Indicates how the target changes with a feature, holding other features constant |
| Intercept | Predicted target when all features are zero |
| Residual | Difference between actual and predicted values |
| Loss Function | Measures the error made by the model |
| Regularization | Penalizes large coefficients to reduce overfitting |
| Multicollinearity | High correlation between independent variables |
| Heteroscedasticity | Residual variance changes across prediction levels |

## 6. Regression Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values.

Lower MAE indicates better predictions.

### Mean Squared Error (MSE)

Measures the average squared prediction error.

It penalizes large errors more heavily than MAE.

### Root Mean Squared Error (RMSE)

The square root of MSE.

It is expressed in the same units as the target variable.

### R-squared (R²)

Measures how much of the variation in the target is explained by the model relative to predicting the target mean.

- R² = 1: Perfect predictions.
- R² = 0: No improvement over the mean baseline.
- R² < 0: Worse than the mean baseline on the evaluated data.

## 7. Python Implementation

### Linear Regression using the California Housing Dataset

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np

# Load dataset
housing = fetch_california_housing()

X = housing.data
y = housing.target

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
```

Note: The California Housing dataset is downloaded when first loaded. The target is measured in units of $100,000.

## 8. Regularization

Regularization helps prevent overfitting by adding a penalty to the model's loss function.

### Ridge Regression (L2)

Penalizes the squared magnitude of coefficients.

It shrinks coefficients toward zero but generally does not make them exactly zero.

```python
from sklearn.linear_model import Ridge

model = Ridge(alpha=1.0)
```

### Lasso Regression (L1)

Penalizes the absolute magnitude of coefficients.

It can shrink some coefficients to exactly zero, which can help with feature selection.

```python
from sklearn.linear_model import Lasso

model = Lasso(alpha=0.1)
```

### Elastic Net

Combines L1 and L2 regularization.

```python
from sklearn.linear_model import ElasticNet

model = ElasticNet(alpha=0.1, l1_ratio=0.5)
```

## 9. Advantages and Disadvantages

### Advantages

- Simple and easy to interpret.
- Fast to train and predict.
- Provides a useful baseline for regression problems.
- Coefficients can help explain relationships between features and the target.

### Disadvantages

- Basic Linear Regression assumes a linear relationship.
- Sensitive to outliers.
- Multicollinearity can make coefficients unstable.
- May underfit complex, non-linear relationships.

## 10. Key Takeaways

- Regression predicts continuous numerical values.
- Linear Regression models relationships using a linear equation.
- OLS minimizes the sum of squared residuals.
- MAE, MSE, RMSE, and R² are common evaluation metrics.
- Ridge and Lasso help control overfitting.
- Train-test splitting is essential for evaluating performance on unseen data.

---

**Next:** Practice Simple Linear Regression, Multiple Linear Regression, and Ridge and Lasso Regression using different datasets.
