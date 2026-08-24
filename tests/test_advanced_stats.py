"""Tests for AdvancedStatisticalCalculator."""

import numpy as np
import pytest
from unittest.mock import Mock, patch

from quant_stat_lab import AdvancedStatisticalCalculator


@pytest.fixture
def sample_data():
    """Generate sample financial data for testing."""
    np.random.seed(42)
    # Generate trending data with some noise
    t = np.linspace(0, 10, 500)
    trend = 100 + 2 * t
    noise = np.random.normal(0, 1, 500)
    seasonal = 5 * np.sin(2 * np.pi * t / 10)
    return trend + noise + seasonal


@pytest.fixture
def volatile_data():
    """Generate volatile financial data."""
    np.random.seed(123)
    # Generate high-volatility data
    base = 100
    returns = np.random.normal(0, 0.02, 500)  # 2% daily volatility
    data = base * np.exp(np.cumsum(returns))
    return data


@pytest.fixture
def constant_data():
    """Generate constant data for edge case testing."""
    return np.full(100, 100.0)


@pytest.fixture
def small_data():
    """Generate small dataset for minimum requirements testing."""
    return np.array([100, 101, 99, 102, 98])


class TestAdvancedStatisticalCalculator:
    """Comprehensive tests for AdvancedStatisticalCalculator."""

    def test_calculator_initialization(self):
        """Test calculator initialization."""
        calc = AdvancedStatisticalCalculator()
        assert calc is not None
        assert hasattr(calc, 'statistical_settings')

    def test_basic_calculation(self, sample_data):
        """Test basic statistical calculation."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate(sample_data)

        assert isinstance(result, dict)
        assert "l_moments" in result
        assert "higher_order_moments" in result
        assert "distribution_analysis" in result
        assert "robust_statistics" in result

    def test_l_moments_calculation(self, sample_data):
        """Test L-moments calculation."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_l_moments(sample_data)

        assert "l_moments" in result
        assert "l_location" in result
        assert "l_scale" in result
        assert "l_skewness" in result
        assert "l_kurtosis" in result
        assert isinstance(result["l_moments"], list)

    def test_higher_order_moments(self, sample_data):
        """Test higher-order moments calculation."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_higher_order_moments(sample_data)

        assert "moments" in result
        assert "standardized_moments" in result
        assert "moment_ratios" in result
        assert "skewness" in result["moment_ratios"]
        assert "kurtosis" in result["moment_ratios"]

    def test_distribution_analysis(self, sample_data):
        """Test distribution analysis."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_distribution_analysis(sample_data)

        assert "distribution_fits" in result
        assert "best_distribution" in result
        assert "normality_tests" in result
        assert "kolmogorov_smirnov" in result["normality_tests"]

    def test_robust_statistics(self, sample_data):
        """Test robust statistics calculation."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_robust_statistics(sample_data)

        assert "location_estimators" in result
        assert "scale_estimators" in result
        assert "median" in result["location_estimators"]
        assert "mad" in result["scale_estimators"]

    def test_bootstrap_analysis(self, sample_data):
        """Test bootstrap analysis."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_bootstrap_analysis(sample_data)

        assert "bootstrap_distributions" in result
        assert "confidence_intervals" in result
        assert "bias_estimation" in result

    def test_extreme_value_analysis(self, volatile_data):
        """Test extreme value analysis."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_extreme_value_analysis(volatile_data)

        assert "block_maxima" in result
        assert "peaks_over_threshold" in result
        assert "return_levels" in result

    def test_nonparametric_tests(self, sample_data):
        """Test nonparametric statistical tests."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_nonparametric_tests(sample_data)

        assert "randomness_tests" in result
        assert "trend_tests" in result
        assert "runs_test" in result["randomness_tests"]

    def test_bayesian_inference(self, sample_data):
        """Test Bayesian inference."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_bayesian_inference(sample_data)

        assert "normal_distribution_inference" in result
        assert "credible_intervals" in result

    def test_constant_data_handling(self, constant_data):
        """Test handling of constant data."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate(constant_data)

        # Should handle constant data without errors
        assert isinstance(result, dict)
        assert "l_moments" in result

    def test_small_data_handling(self, small_data):
        """Test handling of small datasets."""
        from quant_stat_lab import ValidationError

        calc = AdvancedStatisticalCalculator()

        # Should raise ValidationError for insufficient data
        with pytest.raises(ValidationError):
            result = calc.calculate(small_data)

