"""
CostaCorner: A Python package for creating corner plots.

This package provides functions to create corner plots (triangle plots) 
that visualize marginalized 1D and 2D probability distributions from 
N-dimensional arrays.

Main Functions
--------------
corner_plot : Create a full corner plot from an N-dimensional probability array
corner : Shorthand alias for corner_plot

Example
-------
>>> import numpy as np
>>> from costacorner import corner_plot
>>> 
>>> # Create a 2D Gaussian probability distribution
>>> x = np.linspace(-3, 3, 50)
>>> y = np.linspace(-3, 3, 50)
>>> X, Y = np.meshgrid(x, y)
>>> data = np.exp(-0.5 * (X**2 + Y**2))
>>> data /= data.sum()  # Normalize
>>> 
>>> # Create corner plot
>>> fig, axes = corner_plot(data)
"""

from .core import corner_plot, corner

__version__ = "0.1.0"
__author__ = "Ivan Costa"
__all__ = ["corner_plot", "corner"]
