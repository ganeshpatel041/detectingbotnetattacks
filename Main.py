import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Step 1: Create dataset
X = np.linspace(0, 1, 10).reshape(-1, 1)
y = np.sin(2 * np.pi * X) + np.random.randn(10, 1) * 0.2

# Step 2: Create polynomial model (high degree = overfitting)
poly = PolynomialFeatures(degree=10)
X_poly = poly.fit_transform(X)

# Step 3: Train model
model = LinearRegression()
model.fit(X_poly, y)

# Step 4: Test data
X_test = np.linspace(0, 1, 100).reshape(-1, 1)
X_test_poly = poly.transform(X_test)

# Step 5: Predict
y_pred = model.predict(X_test_poly)

# Step 6: Plot graph
plt.scatter(X, y, label="Training Data")
plt.plot(X_test, y_pred, label="Overfitted Curve")
plt.legend()
plt.title("Overfitting Example (Degree = 10)")
plt.show()