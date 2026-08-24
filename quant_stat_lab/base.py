"""
Enhanced Base Mathematical Calculator Framework
==============================================

Pure mathematical calculation interfaces and validation with integrated logging.
No I/O, storage, or monitoring - just mathematical operations with logging support.
"""

from abc import ABC, abstractmethod
from typing import Union, List, Dict, Any, Optional
import numpy as np
import time
import sys
import os


try:
    from logging_framework import get_logger

    LOGGING_AVAILABLE = True
except ImportError:
    LOGGING_AVAILABLE = False


class ValidationError(Exception):
    """Exception raised for mathematical validation errors."""

    pass


class MathCalculator(ABC):
    """
    Abstract base class for all mathematical calculators with integrated logging.

    Provides standard interface for pure mathematical operations
    with optional logging for performance monitoring and debugging.
    """

    def __init__(self, enable_logging: bool = True, **kwargs):
        """
        Initialize calculator with optional parameters and logging.

        Args:
            enable_logging: Whether to enable calculation logging
            **kwargs: Calculation-specific parameters
        """
        self._params = kwargs
        self._enable_logging = enable_logging and LOGGING_AVAILABLE
        self._logger = get_logger() if self._enable_logging else None

        if self._enable_logging:
            self._logger.debug(
                f"Initialized {self.__class__.__name__}", params=list(kwargs.keys())
            )

    @abstractmethod
    def calculate(
        self, data: Union[np.ndarray, List[float]], **params
    ) -> Dict[str, Any]:
        """
        Perform mathematical calculation on input data with logging.

        Args:
            data: Input numerical data (prices, volumes, etc.)
            **params: Calculation-specific parameters

        Returns:
            Dictionary containing calculation results

        Raises:
            ValidationError: If input data is invalid
        """
        pass

    def _log_calculation(self, method_name: str, data_length: int, **params):
        """Log calculation start if logging is enabled."""
        if self._enable_logging:
            self._logger.log_calculation_start(
                self.__class__.__name__, method_name, data_length, **params
            )

    def _log_result(
        self, method_name: str, execution_time: float, result: Dict[str, Any]
    ):
        """Log calculation result if logging is enabled."""
        if self._enable_logging:
            self._logger.log_calculation_result(
                self.__class__.__name__,
                method_name,
                execution_time,
                list(result.keys()),
            )

    def _log_error(self, method_name: str, error: Exception, **context):
        """Log calculation error if logging is enabled."""
        if self._enable_logging:
            self._logger.log_calculation_error(
                self.__class__.__name__, method_name, error, **context
            )

    def validate_data(
        self, data: Union[np.ndarray, List[float]], min_length: int = 1
    ) -> np.ndarray:
        """
        Validate input data for mathematical operations.

        Args:
            data: Input data to validate
            min_length: Minimum required data length

        Returns:
            Validated numpy array

        Raises:
            ValidationError: If data is invalid
        """
        if data is None:
            error = ValidationError("Input data cannot be None")
            self._log_error("validate_data", error, min_length=min_length)
            raise error

        # Convert to numpy array
        try:
            if isinstance(data, list):
                if not data:
                    error = ValidationError("Input data cannot be empty")
                    self._log_error("validate_data", error, data_type="list", length=0)
                    raise error
                data_array = np.array(data, dtype=float)
            elif isinstance(data, np.ndarray):
                data_array = data.astype(float)
            else:
                error = ValidationError(f"Unsupported data type: {type(data)}")
                self._log_error("validate_data", error, data_type=str(type(data)))
                raise error
        except (ValueError, TypeError) as e:
            error = ValidationError(
                f"Failed to convert data to numeric array: {str(e)}"
            )
            self._log_error("validate_data", error, original_error=str(e))
            raise error

        # Check for minimum length
        if len(data_array) < min_length:
            error = ValidationError(
                f"Insufficient data: length {len(data_array)} is less than minimum required {min_length}"
            )
            self._log_error(
                "validate_data",
                error,
                actual_length=len(data_array),
                min_length=min_length,
            )
            raise error

        # Check for invalid values
        if np.any(np.isnan(data_array)):
            nan_count = np.sum(np.isnan(data_array))
            error = ValidationError(f"Input data contains {nan_count} NaN values")
            self._log_error(
                "validate_data", error, nan_count=nan_count, data_length=len(data_array)
            )
            raise error

        if np.any(np.isinf(data_array)):
            inf_count = np.sum(np.isinf(data_array))
            error = ValidationError(f"Input data contains {inf_count} infinite values")
            self._log_error(
                "validate_data", error, inf_count=inf_count, data_length=len(data_array)
            )
            raise error

        if self._enable_logging:
            self._logger.debug(
                "Data validation successful",
                data_length=len(data_array),
                min_length=min_length,
                data_range=f"{data_array.min():.4f} to {data_array.max():.4f}",
            )

        return data_array

    def validate_params(
        self,
        params: Dict[str, Any],
        required: List[str] = None,
        numeric: List[str] = None,
    ) -> Dict[str, Any]:
        """
        Validate calculation parameters.

        Args:
            params: Parameters to validate
            required: List of required parameter names
            numeric: List of parameters that must be numeric

        Returns:
            Validated parameters dictionary

        Raises:
            ValidationError: If parameters are invalid
        """
        if required:
            missing = [p for p in required if p not in params]
            if missing:
                error = ValidationError(f"Missing required parameters: {missing}")
                self._log_error(
                    "validate_params",
                    error,
                    missing_params=missing,
                    provided_params=list(params.keys()),
                )
                raise error

        if numeric:
            invalid_numeric = []
            for param in numeric:
                if param in params:
                    try:
                        float(params[param])
                    except (ValueError, TypeError):
                        invalid_numeric.append(param)

            if invalid_numeric:
                error = ValidationError(
                    f"Parameters must be numeric: {invalid_numeric}"
                )
                self._log_error(
                    "validate_params", error, invalid_numeric=invalid_numeric
                )
                raise error

        if self._enable_logging:
            self._logger.debug(
                "Parameter validation successful",
                param_count=len(params),
                required_count=len(required) if required else 0,
                numeric_count=len(numeric) if numeric else 0,
            )

        return params

    def get_param(self, name: str, default: Any = None) -> Any:
        """Get parameter value with optional default."""
        value = self._params.get(name, default)
        if self._enable_logging and name in self._params:
            self._logger.debug(f"Retrieved parameter {name}", value=value)
        return value

    def timed_calculation(self, func, *args, **kwargs):
        """
        Execute a calculation function with timing and logging.

        Args:
            func: Function to execute
            *args: Function arguments
            **kwargs: Function keyword arguments

        Returns:
            Function result
        """
        start_time = time.time()
        method_name = func.__name__ if hasattr(func, "__name__") else str(func)

        try:
            # Log start
            data_length = len(args[0]) if args and hasattr(args[0], "__len__") else 0
            self._log_calculation(method_name, data_length, **kwargs)

            # Execute function
            result = func(*args, **kwargs)

            # Log success
            execution_time = time.time() - start_time
            if isinstance(result, dict):
                self._log_result(method_name, execution_time, result)

            # Log performance metrics
            if self._enable_logging:
                self._logger.log_performance_metric(
                    f"{self.__class__.__name__}.{method_name}",
                    execution_time,
                    data_length,
                )

            return result

        except Exception as e:
            # Log error
            execution_time = time.time() - start_time
            self._log_error(
                method_name,
                e,
                execution_time=execution_time,
                args_count=len(args),
                kwargs_keys=list(kwargs.keys()),
            )
            raise


class MultiCalculator:
    """
    Utility class for combining multiple mathematical calculations with logging.

    Allows chaining and combining different mathematical operations
    with centralized logging and error handling.
    """

    def __init__(self, enable_logging: bool = True):
        """
        Initialize multi-calculator with logging support.

        Args:
            enable_logging: Whether to enable logging
        """
        self._calculators: List[MathCalculator] = []
        self._enable_logging = enable_logging and LOGGING_AVAILABLE
        self._logger = get_logger() if self._enable_logging else None

        if self._enable_logging:
            self._logger.info("MultiCalculator initialized")

    def add_calculator(self, calculator: MathCalculator) -> "MultiCalculator":
        """Add a calculator to the chain."""
        self._calculators.append(calculator)

        if self._enable_logging:
            self._logger.info(
                f"Added calculator: {calculator.__class__.__name__}",
                total_calculators=len(self._calculators),
            )

        return self

    def calculate_all(
        self, data: Union[np.ndarray, List[float]], **params
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run all calculators on the same data with comprehensive logging.

        Args:
            data: Input data
            **params: Parameters to pass to all calculators

        Returns:
            Dictionary with calculator class names as keys and results as values
        """
        start_time = time.time()
        data_length = len(data) if hasattr(data, "__len__") else 0

        if self._enable_logging:
            self._logger.info(
                f"Starting multi-calculation with {len(self._calculators)} calculators",
                data_length=data_length,
                param_keys=list(params.keys()),
            )

        results = {}
        successful_calcs = 0
        failed_calcs = 0

        for calc in self._calculators:
            calc_name = calc.__class__.__name__
            calc_start_time = time.time()

            try:
                results[calc_name] = calc.calculate(data, **params)
                successful_calcs += 1

                if self._enable_logging:
                    calc_time = time.time() - calc_start_time
                    self._logger.debug(
                        f"Calculator {calc_name} completed successfully",
                        execution_time_ms=f"{calc_time*1000:.2f}",
                    )

            except Exception as e:
                results[calc_name] = {"error": str(e), "error_type": type(e).__name__}
                failed_calcs += 1

                if self._enable_logging:
                    calc_time = time.time() - calc_start_time
                    self._logger.error(
                        f"Calculator {calc_name} failed: {str(e)}",
                        error_type=type(e).__name__,
                        execution_time_ms=f"{calc_time*1000:.2f}",
                    )

        total_time = time.time() - start_time

        if self._enable_logging:
            self._logger.info(
                "Multi-calculation completed",
                total_time_ms=f"{total_time*1000:.2f}",
                successful=successful_calcs,
                failed=failed_calcs,
                success_rate=f"{(successful_calcs/(successful_calcs+failed_calcs))*100:.1f}%",
            )

        return results


# Enhanced utility functions with logging support
def safe_divide(
    numerator: Union[float, np.ndarray],
    denominator: Union[float, np.ndarray],
    default: float = 0.0,
    log_operations: bool = False,
) -> Union[float, np.ndarray]:
    """
    Safely divide two values, handling division by zero with optional logging.

    Args:
        numerator: Value to divide
        denominator: Value to divide by
        default: Default value when division by zero occurs
        log_operations: Whether to log division by zero occurrences

    Returns:
        Result of division or default value
    """
    if isinstance(denominator, np.ndarray):
        result = np.full_like(denominator, default, dtype=float)
        mask = denominator != 0
        zero_count = np.sum(~mask)

        if zero_count > 0 and log_operations and LOGGING_AVAILABLE:
            logger = get_logger()
            logger.warning(
                f"Division by zero occurred {zero_count} times, using default value {default}"
            )

        if isinstance(numerator, np.ndarray):
            result[mask] = numerator[mask] / denominator[mask]
        else:
            result[mask] = numerator / denominator[mask]

        return result
    else:
        if denominator == 0:
            if log_operations and LOGGING_AVAILABLE:
                logger = get_logger()
                logger.warning(
                    f"Division by zero: {numerator}/{denominator}, using default {default}"
                )
            return default
        return numerator / denominator


def exponential_moving_average(
    data: np.ndarray,
    period: int,
    alpha: Optional[float] = None,
    log_performance: bool = False,
) -> np.ndarray:
    """
    Calculate exponential moving average with optional performance logging.

    Args:
        data: Input data array
        period: Period for EMA calculation
        alpha: Smoothing factor (if None, calculated as 2/(period+1))
        log_performance: Whether to log performance metrics

    Returns:
        EMA values as numpy array
    """
    start_time = time.time() if log_performance else None

    if alpha is None:
        alpha = 2.0 / (period + 1)

    ema = np.empty_like(data)
    ema[0] = data[0]

    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]

    if log_performance and LOGGING_AVAILABLE:
        execution_time = time.time() - start_time
        logger = get_logger()
        logger.log_performance_metric(
            "exponential_moving_average",
            execution_time,
            len(data),
            period=period,
            alpha=alpha,
        )

    return ema


def simple_moving_average(
    data: np.ndarray, period: int, log_performance: bool = False
) -> np.ndarray:
    """
    Calculate simple moving average with optional performance logging.

    Args:
        data: Input data array
        period: Period for SMA calculation
        log_performance: Whether to log performance metrics

    Returns:
        SMA values as numpy array
    """
    start_time = time.time() if log_performance else None

    if len(data) < period:
        error = ValidationError(f"Insufficient data for SMA calculation: length {len(data)} is less than period {period}")
        if LOGGING_AVAILABLE:
            logger = get_logger()
            logger.error(
                "SMA calculation failed",
                data_length=len(data),
                period=period,
                error=str(error),
            )
        raise error

    sma = np.full(len(data), np.nan)
    for i in range(period - 1, len(data)):
        sma[i] = np.mean(data[i - period + 1 : i + 1])

    if log_performance and LOGGING_AVAILABLE:
        execution_time = time.time() - start_time
        logger = get_logger()
        logger.log_performance_metric(
            "simple_moving_average", execution_time, len(data), period=period
        )

    return sma


# Logging initialization for the core module
if LOGGING_AVAILABLE:
    _module_logger = get_logger()
    _module_logger.debug("Core base module loaded successfully")
