# quant-stat-lab

[![tests](https://github.com/d-Trading165/quant-stat-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/d-Trading165/quant-stat-lab/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An advanced statistics calculator for financial and other noisy series:
L-moments, higher-order moments, robust statistics, order statistics,
bootstrap analysis, multivariate and extreme-value analysis, nonparametric
tests — and a Bayesian inference block with change-point detection.

Extracted from a larger private trading-research system, together with its
test coverage.

## Why this exists

Classical moment estimates fall apart exactly where market data lives: heavy
tails, outliers, regime breaks. This calculator collects the alternatives in
one place, behind one validate-then-calculate interface:

- **L-moments** — linear-combination moments that stay finite and stable
  where sample skewness/kurtosis explode.
- **Robust statistics** — median/MAD-based location and scale, trimmed and
  winsorised summaries, multiple outlier-detection methods (IQR, MAD,
  z-score) reported side by side rather than silently merged.
- **Bootstrap analysis** — resampled confidence intervals for statistics
  whose sampling distributions you would rather not assume.
- **Extreme-value analysis** — tail behaviour treated as its own object of
  study, not as points to clip.
- **Bayesian block** — normal-model posterior inference, change-point
  detection, model comparison via Bayes factors, credible intervals, and
  posterior predictive checks, so "the distribution changed at t" is a
  probability statement rather than an eyeball judgement.

## Install

Requires Python 3.9+, NumPy and SciPy.

```bash
git clone https://github.com/d-Trading165/quant-stat-lab.git
cd quant-stat-lab
pip install -e ".[dev]"
```

## Usage

```python
from quant_stat_lab import AdvancedStatisticalCalculator

calc = AdvancedStatisticalCalculator()

full = calc.calculate(series)                     # the whole battery
lmom = calc.calculate_l_moments(series)
robust = calc.calculate_robust_statistics(series)
boot = calc.calculate_bootstrap_analysis(series)
bayes = calc.calculate_bayesian_inference(series) # posterior, change points,
                                                  # Bayes factors, PPC
```

Inputs are validated up front (`ValidationError` on bad shapes/values, via
the vendored `MathCalculator` base); analysis-level failures are returned in
the result payload rather than raised, so one failed sub-analysis cannot
halt a batch.

## Testing

```bash
pytest -q
```

22 tests covering initialisation, the full `calculate` battery, L-moments,
higher-order moments, robust statistics, bootstrap, nonparametric tests, the
Bayesian block, and edge cases (constant series, minimum-length series,
input validation). The L-moment estimator is checked against the textbook
values for normal, exponential and uniform samples and against the
definition by enumeration; the other blocks are checked for structure.
Eighteen run on NumPy alone; four exercise SciPy-backed paths and run in
CI, where SciPy is installed.

## Honest notes on scope

- **The Bayesian block is conjugate-model pragmatism, not MCMC.** Posteriors
  are normal-model conjugate updates and the change-point scan is a marginal
  likelihood comparison over split points — fast and transparent, but if you
  need hierarchical models this is not that.
- **Thresholds are heuristic.** Outlier fractions, test cut-offs and
  summary labels are calibrated to the system this came from.
- **Research-code breadth.** Beyond the documented methods the class carries
  further analysis paths from its origin system; they are exercised by the
  calculate-path tests but not individually documented.
- **No data handling.** Arrays in, dictionaries out.

## License

MIT — see [LICENSE](LICENSE). Author: Daniel S. E. Hill.
