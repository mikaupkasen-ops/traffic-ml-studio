"""Optimization Package for Traffic Intersection Prediction (v1.4.0).

Provides:
- Hyperparameter Optimization (GridSearchCV & RandomizedSearchCV) for Random Forest and XGBoost.
- Traffic Signal Optimization (multi-approach green time allocation & delay/queue evaluation).
- Optimization Constraints and Objective Functions.
"""

from .hyperparameter_optimizer import HyperparameterOptimizer
from .optimization_constraints import SignalConstraints, ApproachConfig
from .objective_functions import (
    evaluate_delay_objective,
    evaluate_queue_objective,
    evaluate_multi_objective,
    compute_pareto_front,
)
from .signal_optimizer import TrafficSignalOptimizer

__all__ = [
    "HyperparameterOptimizer",
    "SignalConstraints",
    "ApproachConfig",
    "evaluate_delay_objective",
    "evaluate_queue_objective",
    "evaluate_multi_objective",
    "compute_pareto_front",
    "TrafficSignalOptimizer",
]
