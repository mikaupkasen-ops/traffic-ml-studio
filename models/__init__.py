"""Models package for Traffic Intersection Prediction."""
from .random_forest import TrafficRandomForest
from .xgboost_model import TrafficXGBoost

__all__ = ["TrafficRandomForest", "TrafficXGBoost"]
