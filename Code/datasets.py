
import numpy as np

from sklearn.datasets import (
    load_digits,
    load_breast_cancer,
    load_wine
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_dataset(X, y):
    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Standardization
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Add bias column
    X_train = np.column_stack(
        (X_train, np.ones(X_train.shape[0]))
    )

    X_test = np.column_stack(
        (X_test, np.ones(X_test.shape[0]))
    )

    return X_train, y_train, X_test, y_test


def prepare_binary_digits():
    X, y = load_digits(return_X_y=True)

    mask = (y == 0) | (y == 1)

    return preprocess_dataset(X[mask], y[mask])


def prepare_breast_cancer():
    X, y = load_breast_cancer(return_X_y=True)

    return preprocess_dataset(X, y)


def prepare_multiclass_digits():
    X, y = load_digits(return_X_y=True)

    return preprocess_dataset(X, y)


def prepare_wine():
    X, y = load_wine(return_X_y=True)

    return preprocess_dataset(X, y)
