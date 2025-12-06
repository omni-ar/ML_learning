import numpy as np
import matplotlib.pyplot as plt

# Feature Normalization Function (if needed)
def zscore_normalize_features(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    return (X - mean) / std

# Gradient Descent Function
def run_gradient_descent(X, y, iterations=10000, alpha=1e-2):
    m, n = X.shape
    w = np.zeros((n, 1))
    b = 0

    for i in range(iterations):
        predictions = X @ w + b
        errors = predictions - y.reshape(-1, 1)
        dw = (1 / m) * X.T @ errors
        db = np.mean(errors)

        w -= alpha * dw
        b -= alpha * db

        if i % 1000 == 0:
            cost = np.mean(errors ** 2)
            print(f"Iteration {i}, Cost: {cost:.5f}")

    print(f"\nw,b found by gradient descent: w: {w.ravel()}, b: {b}")
    return w, b

# Create Dataset
x = np.arange(0, 20, 1)
y = 1 + x**2  # Quadratic function

# Feature Engineering
X = np.c_[x, x**2, x**3]  # Adding polynomial features

# Normalize Features
X = zscore_normalize_features(X)

# Train Model
model_w, model_b = run_gradient_descent(X, y, iterations=10000, alpha=1e-1)

# Plot Results
plt.scatter(x, y, marker='x', c='r', label="Actual Value")
plt.plot(x, X @ model_w + model_b, label="Predicted Value")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.title("Polynomial Regression with Feature Engineering")
plt.show()
