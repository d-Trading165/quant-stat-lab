"""Tests for AdvancedStatisticalCalculator."""

from itertools import combinations

import numpy as np
import pytest
from unittest.mock import Mock, patch

from quant_stat_lab import AdvancedStatisticalCalculator


# Population L-moments (l1, l2, tau3, tau4) from Hosking (1990), Table 1.
NORMAL_TAU4 = 30 / np.pi * np.arctan(np.sqrt(2)) - 9  # 0.1226
L_MOMENT_THEORY = {
    "normal": (0.0, 1 / np.sqrt(np.pi), 0.0, NORMAL_TAU4),  # N(0, 1)
    "exponential": (1.0, 1 / 2, 1 / 3, 1 / 6),  # Exp(1)
    "uniform": (1 / 2, 1 / 6, 0.0, 0.0),  # U(0, 1)
}

# The standard error at n = 100,000 is at most about 0.003 for the quantities
# below, so 0.01 is three standard errors or more, and far tighter than the
# errors this guards against (the previous estimator was out by 0.5 or more).
L_MOMENT_SAMPLE_SIZE = 100_000
L_MOMENT_TOLERANCE = 0.01


def draw_sample(distribution, size=L_MOMENT_SAMPLE_SIZE, seed=20261229):
    """Fixed-seed sample; RandomState streams are frozen across NumPy versions."""
    rng = np.random.RandomState(seed)
    if distribution == "normal":
        return rng.normal(0.0, 1.0, size)
    if distribution == "exponential":
        return rng.exponential(1.0, size)
    if distribution == "uniform":
        return rng.uniform(0.0, 1.0, size)
    raise ValueError(distribution)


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


class TestLMomentsAgainstTheory:
    """L-moments checked against known values, not just for the right keys."""

    @pytest.mark.parametrize("distribution", ["normal", "exponential", "uniform"])
    def test_l_moments_match_theory(self, distribution):
        """Location, scale, L-skewness and L-kurtosis match the textbook values."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_l_moments(draw_sample(distribution))
        l1, l2, tau3, tau4 = L_MOMENT_THEORY[distribution]

        assert result["l_location"] == pytest.approx(l1, abs=L_MOMENT_TOLERANCE)
        assert result["l_scale"] == pytest.approx(l2, abs=L_MOMENT_TOLERANCE)
        assert result["l_skewness"] == pytest.approx(tau3, abs=L_MOMENT_TOLERANCE)
        assert result["l_kurtosis"] == pytest.approx(tau4, abs=L_MOMENT_TOLERANCE)

        # The list forms carry the same numbers
        assert result["l_moments"][:2] == [result["l_location"], result["l_scale"]]
        assert result["l_moment_ratios"][:2] == [
            result["l_skewness"],
            result["l_kurtosis"],
        ]

    def test_higher_order_ratios_match_theory(self):
        """Orders 5 and 6: Exp(1) has tau_r = 2 / (r (r - 1)), U(0, 1) has 0."""
        calc = AdvancedStatisticalCalculator()

        exponential = calc.calculate_l_moments(draw_sample("exponential"))
        assert len(exponential["l_moments"]) == 6
        assert exponential["l_moment_ratios"] == pytest.approx(
            [2 / (r * (r - 1)) for r in (3, 4, 5, 6)], abs=L_MOMENT_TOLERANCE
        )

        uniform = calc.calculate_l_moments(draw_sample("uniform"))
        assert uniform["l_moment_ratios"] == pytest.approx(
            [0, 0, 0, 0], abs=L_MOMENT_TOLERANCE
        )

    def test_l_moments_match_definition_by_enumeration(self):
        """
        The estimator equals the definition averaged over every subsample:
        l2 = E[x(2:2) - x(1:2)] / 2, l3 = E[x(3:3) - 2 x(2:3) + x(1:3)] / 3,
        l4 = E[x(4:4) - 3 x(3:4) + 3 x(2:4) - x(1:4)] / 4.
        """
        data = np.sort(draw_sample("exponential", size=40))

        def subsample_mean(size, contrast):
            return np.mean([contrast(c) for c in combinations(data, size)])

        expected = [
            np.mean(data),
            subsample_mean(2, lambda c: c[1] - c[0]) / 2,
            subsample_mean(3, lambda c: c[2] - 2 * c[1] + c[0]) / 3,
            subsample_mean(4, lambda c: c[3] - 3 * c[2] + 3 * c[1] - c[0]) / 4,
        ]

        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_l_moments(data, l_moments_max_order=4)

        assert result["l_moments"] == pytest.approx(expected, rel=1e-10)

    def test_l_moments_under_shift_and_rescale(self):
        """a + b x moves l1 to a + b l1, scales l2 by b, and leaves the ratios."""
        calc = AdvancedStatisticalCalculator()
        data = draw_sample("exponential", size=5_000)
        base = calc.calculate_l_moments(data)
        moved = calc.calculate_l_moments(1_000.0 + 4.0 * data)

        assert moved["l_location"] == pytest.approx(1_000.0 + 4.0 * base["l_location"])
        assert moved["l_scale"] == pytest.approx(4.0 * base["l_scale"])
        assert moved["l_moment_ratios"] == pytest.approx(base["l_moment_ratios"])

    def test_constant_series_has_zero_l_scale(self):
        """A constant series has no spread, so no ratios are reported."""
        calc = AdvancedStatisticalCalculator()
        result = calc.calculate_l_moments(np.full(100, 0.1))

        assert result["l_location"] == pytest.approx(0.1)
        assert result["l_scale"] == 0
        assert result["l_moment_ratios"] == []
        assert result["l_skewness"] == 0
        assert result["l_kurtosis"] == 0

    def test_distribution_parameters_recover_the_generating_distribution(self):
        """Each L-moment fit recovers the parameters its own family was drawn with."""
        calc = AdvancedStatisticalCalculator()

        def fitted(distribution):
            result = calc.calculate_l_moments(draw_sample(distribution))
            return result["distribution_parameters"][distribution]

        normal = fitted("normal")
        assert normal["location"] == pytest.approx(0.0, abs=L_MOMENT_TOLERANCE)
        assert normal["scale"] == pytest.approx(1.0, abs=2 * L_MOMENT_TOLERANCE)

        exponential = fitted("exponential")
        assert exponential["location"] == pytest.approx(0.0, abs=2 * L_MOMENT_TOLERANCE)
        assert exponential["scale"] == pytest.approx(1.0, abs=2 * L_MOMENT_TOLERANCE)

        uniform = fitted("uniform")
        assert uniform["lower"] == pytest.approx(0.0, abs=L_MOMENT_TOLERANCE)
        assert uniform["upper"] == pytest.approx(1.0, abs=L_MOMENT_TOLERANCE)

    def test_l_moment_diagram_distance_from_normal(self):
        """Normal data sits on the normal point; uniform data sits tau4 away."""
        calc = AdvancedStatisticalCalculator()

        normal = calc.calculate_l_moments(draw_sample("normal"))["l_moment_diagram"]
        assert normal["distance_from_normal"] == pytest.approx(
            0.0, abs=L_MOMENT_TOLERANCE
        )

        uniform = calc.calculate_l_moments(draw_sample("uniform"))["l_moment_diagram"]
        assert uniform["distance_from_normal"] == pytest.approx(
            NORMAL_TAU4, abs=L_MOMENT_TOLERANCE
        )
        assert uniform["theoretical_bounds"]["uniform"] == {"tau3": 0, "tau4": 0}

    def test_order_statistics_l_statistics_agree_with_l_moments(self):
        """The order-statistics block reports the same first four L-moments."""
        calc = AdvancedStatisticalCalculator()
        data = draw_sample("exponential")
        l_moments = calc.calculate_l_moments(data)
        l_statistics = calc.calculate_order_statistics(data)["l_statistics"]

        assert list(l_statistics["l_moments"].values()) == pytest.approx(
            l_moments["l_moments"][:4]
        )
        assert l_statistics["l_moment_ratios"]["l_skewness"] == pytest.approx(
            1 / 3, abs=L_MOMENT_TOLERANCE
        )
        assert l_statistics["l_moment_ratios"]["l_kurtosis"] == pytest.approx(
            1 / 6, abs=L_MOMENT_TOLERANCE
        )
