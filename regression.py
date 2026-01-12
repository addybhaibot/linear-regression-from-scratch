# ============================================================
# Imports
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools


# ============================================================
# Data Preprocessing Utilities
# ============================================================

def normalize_input_data(data, eps=1e-8):
    """
    Normalize input features using mean and standard deviation.
    The target variable (last column) is left unchanged.

    Returns:
    - normalized data
    - feature-wise mean
    - feature-wise standard deviation
    """
    data = data.astype(float, copy=True)

    X = data[:, :-1]
    y = data[:, -1]

    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)

    X = (X - mean) / (std + eps)

    data[:, :-1] = X
    data[:, -1] = y

    return data, mean, std


def add_polynomial_features(data, degree):
    """
    Generate polynomial feature expansion up to the given degree.
    Uses combinations with replacement to include interaction terms.

    The target variable (last column) is preserved.
    """
    X = data[:, :-1]
    y = data[:, -1:]

    n_samples, n_features = X.shape

    feature_list = []
    feature_list.append(X)

    for d in range(2, degree + 1):
        for combo in itertools.combinations_with_replacement(range(n_features), d):
            prod = np.ones(n_samples)
            for idx in combo:
                prod *= X[:, idx]
            feature_list.append(prod.reshape(-1, 1))

    X_poly = np.hstack(feature_list)

    return np.hstack([X_poly, y])


# ============================================================
# Loss Function
# ============================================================

def compute_loss(y, y_hat, w, lambda1, lambda2):
    """
    Compute total loss consisting of:
    - Mean squared error
    - L1 regularization
    - L2 regularization
    """
    mse = np.mean((y_hat - y) ** 2) / 2
    l1 = lambda1 * np.sum(np.abs(w))
    l2 = (lambda2 / 2) * np.sum(w ** 2)

    return mse + l1 + l2


# ============================================================
# Regression Model (Training with Gradient Descent)
# ============================================================

def regression(
    data,
    learning_rate=0.001,
    lambda1=0,
    lambda2=0,
    tolerance=1e-6,
    max_iterations=30000,
    polynomial=False,
    degree=1,
    store_history=False
):
    """
    Train a linear or polynomial regression model using gradient descent.
    Supports L1 and L2 regularization and optional history tracking.
    """

    mean = std = None

    if polynomial:
        data = add_polynomial_features(data, degree)
        data, mean, std = normalize_input_data(data)

    data = data.T

    r, c = data.shape
    x = data[:-1, :]
    y = data[-1, :]

    w = np.zeros(r - 1)
    b = 0

    history = {
        "loss": [],
        "w": [],
        "b": []
    } if store_history else None

    for iteration in range(max_iterations):
        y_hat = w @ x + b
        error = y_hat - y

        w_temp = w - learning_rate * (
            (1 / c) * (x @ error)
            + lambda2 * w
            + lambda1 * np.sign(w)
        )

        b_temp = b - learning_rate * (1 / c) * np.sum(error)

        if store_history:
            loss = compute_loss(y, y_hat, w, lambda1, lambda2)
            history["loss"].append(loss)
            history["w"].append(w.copy())
            history["b"].append(b)

        if np.linalg.norm(w_temp - w) < tolerance and abs(b_temp - b) < tolerance:
            break

        w, b = w_temp, b_temp

    return w, b, mean, std, history


# ============================================================
# Prediction Utility
# ============================================================

def predict(data, w, b, mean=None, std=None, polynomial=False, degree=1):
    """
    Generate predictions on raw input data using a trained model.
    Applies the same preprocessing steps used during training.
    """
    X = data[:, :-1]

    if polynomial:
        dummy_y = np.zeros((X.shape[0], 1))
        temp = np.hstack([X, dummy_y])
        temp = add_polynomial_features(temp, degree)
        X = temp[:, :-1]

    if mean is not None and std is not None:
        X = (X - mean) / (std + 1e-8)

    return X @ w + b


# ============================================================
# Train / Test Split Utility
# ============================================================

def train_test_split(data, test_ratio=0.2, shuffle=True, seed=None):
    """
    Split dataset into training and test sets.
    """
    if seed is not None:
        np.random.seed(seed)

    if shuffle:
        data = data.copy()
        np.random.shuffle(data)

    n_test = int(len(data) * test_ratio)

    test_data = data[:n_test]
    train_data = data[n_test:]

    return train_data, test_data


# ============================================================
# Visualization Utilities (Line Plots)
# ============================================================

def plot_loss(history):
    """Plot loss versus training iterations."""
    plt.plot(history["loss"])
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Loss vs Iteration")
    plt.grid(True)
    plt.show()


def plot_weights(history):
    """Plot weight values versus training iterations."""
    W = np.array(history["w"])

    for i in range(W.shape[1]):
        plt.plot(W[:, i], label=f"w{i}")

    plt.xlabel("Iteration")
    plt.ylabel("Weight Value")
    plt.title("Weights vs Iteration")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_loss_vs_weights(history):
    """Plot loss versus each weight value."""
    W = np.array(history["w"])
    L = np.array(history["loss"])

    for i in range(W.shape[1]):
        idx = np.argsort(W[:, i])
        plt.plot(W[idx, i], L[idx], label=f"w{i}")

    plt.xlabel("Weight Value")
    plt.ylabel("Loss")
    plt.title("Loss vs Weights")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_bias(history):
    """Plot bias versus training iterations."""
    plt.plot(history["b"])
    plt.xlabel("Iteration")
    plt.ylabel("Bias")
    plt.title("Bias vs Iteration")
    plt.grid(True)
    plt.show()


def plot_loss_vs_bias(history):
    """Plot loss versus bias."""
    b_vals = np.array(history["b"])
    loss_vals = np.array(history["loss"])

    idx = np.argsort(b_vals)
    plt.plot(b_vals[idx], loss_vals[idx])

    plt.xlabel("Bias")
    plt.ylabel("Loss")
    plt.title("Loss vs Bias")
    plt.grid(True)
    plt.show()


def plot_predictions(data, w, b, mean=None, std=None, polynomial=False, degree=1):
    """
    Plot actual vs predicted values against each original feature.
    """
    X_raw = data[:, :-1]
    y = data[:, -1]

    X = X_raw.copy()

    if polynomial:
        temp = np.hstack([X, y.reshape(-1, 1)])
        temp = add_polynomial_features(temp, degree)
        X = temp[:, :-1]

    if mean is not None and std is not None:
        X = (X - mean) / (std + 1e-8)

    y_pred = X @ w + b

    for i in range(X_raw.shape[1]):
        idx = np.argsort(X_raw[:, i])

        plt.plot(X_raw[idx, i], y[idx], label="Actual")
        plt.plot(X_raw[idx, i], y_pred[idx], label="Predicted")

        plt.xlabel(f"Feature {i}")
        plt.ylabel("y")
        plt.title(f"y vs Feature {i}")
        plt.legend()
        plt.grid(True)
        plt.show()