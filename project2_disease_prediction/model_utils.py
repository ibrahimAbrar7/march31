"""Shared model configuration for the diabetes progression project."""

from sklearn.ensemble import RandomForestRegressor


def build_model():
    return RandomForestRegressor(
        n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=42
    )
