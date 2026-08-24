"""
quant-stat-lab
==============

An advanced statistics calculator for financial and other noisy series:
L-moments, higher-order moments, robust statistics, order statistics,
bootstrap analysis, multivariate and extreme-value analysis, nonparametric
tests, and a Bayesian inference block (normal-model posterior, change-point
detection, Bayes-factor model comparison, credible intervals, posterior
predictive checks).
"""

from .base import MathCalculator, ValidationError
from .stats import AdvancedStatisticalCalculator

__all__ = ["AdvancedStatisticalCalculator", "MathCalculator", "ValidationError"]
__version__ = "0.1.0"
