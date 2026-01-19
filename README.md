# CostaCorner

A Python package for creating beautiful corner plots (triangle plots) to visualize marginalized probability distributions.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Disclaimer: This package was vibe-coded with the use of the Claude Opus 4.5 (Thinking) AI agent integrated into the Antigravity VS Code fork. This code went through minimal responsible human review and was made for proof of concept. Primary checks were made on visual demos. Treat as a prototype quality.

## Overview

Corner plots are a powerful visualization tool for displaying multi-dimensional probability distributions. They show:

- **1D marginal histograms** along the diagonal (with mean indicators)
- **2D marginal contour plots** in the off-diagonal panels (with 1σ, 2σ, 3σ confidence regions)

This package is commonly used in:
- Bayesian parameter estimation
- MCMC analysis
- Statistical inference
- Astrophysical data analysis

## Installation

```bash
# From source
cd Corner
pip install -e .

# With development dependencies
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from costacorner import corner_plot

# Create a 3D Gaussian probability distribution
n = 30
x = np.linspace(-3, 3, n)
y = np.linspace(-3, 3, n)
z = np.linspace(-3, 3, n)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
data = np.exp(-0.5 * (X**2 + 0.5*Y**2 + 0.3*Z**2 + 0.4*X*Y))
data /= data.sum()

# Create corner plot
fig, axes = corner_plot(
    data,
    labels=['Parameter A', 'Parameter B', 'Parameter C'],
    ranges=[(-3, 3), (-3, 3), (-3, 3)],
    title='3D Gaussian Distribution'
)
plt.show()
```

## API Reference

### `corner_plot(data, **kwargs)`

Create a corner plot from an N-dimensional probability array.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | `np.ndarray` | *required* | N-dimensional probability array (N ≥ 2) |
| `corner` | `str` | `'bottom-left'` | Corner position: `'bottom-left'`, `'bottom-right'`, `'top-left'`, `'top-right'` |
| `labels` | `list[str]` | `None` | Labels for each dimension |
| `ranges` | `list[tuple]` | `None` | (min, max) ranges for each dimension |
| `figsize` | `tuple` | `(2.5*N, 2.5*N)` | Figure size in inches |
| `title` | `str` | `None` | Figure title |
| `color` | `str` | `'C0'` | Color for plots |
| `cmap` | `str` | `'Blues'` | Colormap for contours |
| `show_mean` | `bool` | `True` | Show mean lines on histograms |
| `sigmas` | `tuple` | `(1, 2, 3)` | Sigma levels for contours |
| `fill_contours` | `bool` | `True` | Fill the contours |
| `fill_alpha` | `float` | `0.5` | Alpha for filled contours |
| `mean_color` | `str` | `'red'` | Color for mean lines |

**Returns:**
- `fig`: matplotlib Figure object
- `axes`: 2D numpy array of Axes objects

### `corner(data, **kwargs)`

Shorthand alias for `corner_plot()`.

## Corner Positions

The `corner` parameter controls where the 2D contour plots appear:

- **`'bottom-left'`** (default): Contours below diagonal, histograms along diagonal
- **`'top-right'`**: Contours above diagonal, mirrored layout
- **`'bottom-right'`**: Contours below diagonal, labels on right
- **`'top-left'`**: Contours above diagonal, labels on left

## Contour Levels

The contours represent standard confidence regions:

| Sigma | Confidence | Description |
|-------|-----------|-------------|
| 1σ | 68.27% | Inner contour |
| 2σ | 95.45% | Middle contour |
| 3σ | 99.73% | Outer contour |

## Examples

### 2D Distribution

```python
import numpy as np
from costacorner import corner_plot

# Simple 2D Gaussian
x = np.linspace(-3, 3, 50)
y = np.linspace(-3, 3, 50)
X, Y = np.meshgrid(x, y)
data = np.exp(-0.5 * (X**2 + Y**2))
data /= data.sum()

fig, axes = corner_plot(data, labels=['X', 'Y'], ranges=[(-3, 3), (-3, 3)])
```

### High-Dimensional Distribution

```python
# 5D Gaussian (for demonstration)
shape = (15, 15, 15, 15, 15)
data_5d = np.random.rand(*shape)
data_5d /= data_5d.sum()

fig, axes = corner_plot(
    data_5d,
    labels=['A', 'B', 'C', 'D', 'E'],
    color='purple',
    cmap='Purples'
)
```

## Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=costacorner
```

## License

MIT License - see LICENSE file for details.

## Author

Ivan Spirov, inspired by Andrea Costa
