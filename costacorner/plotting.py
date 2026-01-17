"""
Plotting functions for individual components of corner plots.

This module provides functions to create 1D histogram plots with mean indicators
and 2D contour plots with sigma level contours.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from typing import Tuple, Optional, List, Dict, Any


# Standard sigma levels for Gaussian distributions
# These represent the cumulative probability within each sigma
SIGMA_LEVELS = {
    1: 0.6827,  # 68.27% - 1 sigma
    2: 0.9545,  # 95.45% - 2 sigma  
    3: 0.9973,  # 99.73% - 3 sigma
}


def compute_sigma_levels(data_2d: np.ndarray, 
                         sigmas: Tuple[int, ...] = (1, 2, 3)) -> List[float]:
    """
    Compute contour levels corresponding to sigma confidence regions.
    
    This function calculates the density values that enclose the specified
    sigma confidence regions. For a 2D probability distribution, the 1-sigma
    region contains 68.27% of the probability, 2-sigma contains 95.45%, and
    3-sigma contains 99.73%.
    
    Parameters
    ----------
    data_2d : np.ndarray
        2D probability array (marginalized distribution).
    sigmas : tuple of int, optional
        Sigma levels to compute. Default is (1, 2, 3).
        
    Returns
    -------
    list of float
        Contour levels corresponding to each sigma, sorted from highest
        to lowest density (innermost to outermost contour).
        
    Examples
    --------
    >>> import numpy as np
    >>> # Create 2D Gaussian
    >>> x = np.linspace(-3, 3, 100)
    >>> y = np.linspace(-3, 3, 100)
    >>> X, Y = np.meshgrid(x, y)
    >>> data = np.exp(-0.5 * (X**2 + Y**2))
    >>> data /= data.sum()
    >>> 
    >>> levels = compute_sigma_levels(data)
    >>> print(len(levels))  # 3
    """
    # Flatten and sort the data in descending order
    sorted_data = np.sort(data_2d.ravel())[::-1]
    
    # Compute cumulative sum (normalized)
    cumsum = np.cumsum(sorted_data)
    cumsum /= cumsum[-1]  # Normalize to 1
    
    levels = []
    for sigma in sorted(sigmas):
        target_prob = SIGMA_LEVELS.get(sigma, 0.6827)
        # Find the level that encloses target_prob of the distribution
        idx = np.searchsorted(cumsum, target_prob)
        if idx < len(sorted_data):
            levels.append(sorted_data[idx])
        else:
            levels.append(sorted_data[-1])
    
    # Return levels from highest to lowest (1-sigma to 3-sigma)
    return levels


def plot_histogram(ax: Axes, 
                   marginal_1d: np.ndarray,
                   axis_values: np.ndarray,
                   show_mean: bool = True,
                   color: Optional[str] = None,
                   fill_color: Optional[str] = None,
                   fill_alpha: float = 0.3,
                   mean_color: str = 'red',
                   mean_linestyle: str = '--',
                   mean_linewidth: float = 1.5,
                   **kwargs) -> None:
    """
    Plot a 1D histogram with optional mean indicator.
    
    This function creates a histogram-style plot (step plot) of a 1D
    marginalized probability distribution, with an optional vertical
    line indicating the mean.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to draw the histogram.
    marginal_1d : np.ndarray
        1D marginalized probability distribution.
    axis_values : np.ndarray
        Values corresponding to each bin (x-axis values).
    show_mean : bool, optional
        Whether to show a vertical line at the mean. Default is True.
    color : str, optional
        Color for the histogram line. Default is None (uses matplotlib default).
    fill_color : str, optional
        Color for filling under the histogram. If None, uses `color`.
    fill_alpha : float, optional
        Alpha (transparency) for the fill. Default is 0.3.
    mean_color : str, optional
        Color for the mean line. Default is 'red'.
    mean_linestyle : str, optional
        Line style for the mean line. Default is '--'.
    mean_linewidth : float, optional
        Line width for the mean line. Default is 1.5.
    **kwargs
        Additional keyword arguments passed to ax.plot().
        
    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> 
    >>> fig, ax = plt.subplots()
    >>> values = np.linspace(-3, 3, 50)
    >>> marginal = np.exp(-0.5 * values**2)
    >>> marginal /= marginal.sum()
    >>> 
    >>> plot_histogram(ax, marginal, values, color='blue')
    >>> plt.show()
    """
    # Use default color if not specified
    plot_color = color if color is not None else 'C0'
    fill_col = fill_color if fill_color is not None else plot_color
    
    # Plot as step function (histogram style)
    ax.plot(axis_values, marginal_1d, color=plot_color, drawstyle='steps-mid', **kwargs)
    
    # Fill under the curve
    ax.fill_between(axis_values, marginal_1d, alpha=fill_alpha, 
                    color=fill_col, step='mid')
    
    # Add mean line
    if show_mean:
        # Compute mean
        prob = marginal_1d / marginal_1d.sum()
        mean_val = np.sum(prob * axis_values)
        ax.axvline(mean_val, color=mean_color, linestyle=mean_linestyle, 
                   linewidth=mean_linewidth, label=f'Mean: {mean_val:.3f}')
    
    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_contour(ax: Axes,
                 marginal_2d: np.ndarray,
                 x_values: np.ndarray,
                 y_values: np.ndarray,
                 sigmas: Tuple[int, ...] = (1, 2, 3),
                 colors: Optional[List[str]] = None,
                 cmap: Optional[str] = None,
                 fill: bool = True,
                 fill_alpha: float = 0.5,
                 linewidths: float = 1.0,
                 **kwargs) -> None:
    """
    Plot a 2D contour plot with sigma level contours.
    
    This function creates a contour plot of a 2D marginalized probability
    distribution with contours at 1, 2, and 3 sigma levels.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to draw the contour plot.
    marginal_2d : np.ndarray
        2D marginalized probability distribution.
    x_values : np.ndarray
        Values for the x-axis (columns of marginal_2d).
    y_values : np.ndarray
        Values for the y-axis (rows of marginal_2d).
    sigmas : tuple of int, optional
        Sigma levels for contours. Default is (1, 2, 3).
    colors : list of str, optional
        Colors for each contour level. If None, uses a colormap.
    cmap : str, optional
        Colormap name if colors is None. Default uses 'Blues'.
    fill : bool, optional
        Whether to fill the contours. Default is True.
    fill_alpha : float, optional
        Alpha for filled contours. Default is 0.5.
    linewidths : float, optional
        Width of contour lines. Default is 1.0.
    **kwargs
        Additional keyword arguments passed to ax.contour().
        
    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> 
    >>> fig, ax = plt.subplots()
    >>> x = np.linspace(-3, 3, 50)
    >>> y = np.linspace(-3, 3, 50)
    >>> X, Y = np.meshgrid(x, y)
    >>> data = np.exp(-0.5 * (X**2 + Y**2))
    >>> data /= data.sum()
    >>> 
    >>> plot_contour(ax, data, x, y)
    >>> plt.show()
    """
    # Compute contour levels (returns from 1-sigma to 3-sigma, i.e., high to low values)
    levels = compute_sigma_levels(marginal_2d, sigmas)
    
    # Sort levels in increasing order (required by matplotlib)
    # levels are already from highest (1-sigma) to lowest (3-sigma),
    # so we need to reverse to get increasing order: 3-sigma, 2-sigma, 1-sigma
    levels_sorted = sorted(levels)
    
    # Set up colors - need to match the sorted level order
    if colors is None:
        if cmap is None:
            cmap = 'Blues'
        # Get colors from colormap (lighter for outer contours, darker for inner)
        cm = plt.get_cmap(cmap)
        n_levels = len(sigmas)
        # Colors from light to dark (matching 3-sigma to 1-sigma after sorting)
        colors = [cm(0.3 + 0.6 * (i + 1) / n_levels) for i in range(n_levels)]
    
    # Create meshgrid for plotting
    X, Y = np.meshgrid(x_values, y_values)
    
    # Plot filled contours first (if requested)
    if fill:
        # For filled contours, we need levels including 0 and max
        levels_for_fill = [0] + levels_sorted + [marginal_2d.max() * 1.1]
        ax.contourf(X, Y, marginal_2d, levels=levels_for_fill, 
                    cmap=cmap, alpha=fill_alpha)
    
    # Plot contour lines
    ax.contour(X, Y, marginal_2d, levels=levels_sorted, 
               colors=['black'] * len(levels_sorted) if fill else colors,
               linewidths=linewidths, **kwargs)


def setup_axes_style(ax: Axes, 
                     hide_labels: Tuple[bool, bool] = (False, False),
                     label_x: Optional[str] = None,
                     label_y: Optional[str] = None,
                     x_label_on_top: bool = False,
                     y_label_on_right: bool = False) -> None:
    """
    Apply consistent styling to corner plot axes.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to style.
    hide_labels : tuple of bool
        (hide_x_labels, hide_y_labels) - whether to hide tick labels.
    label_x : str, optional
        Label for x-axis.
    label_y : str, optional
        Label for y-axis.
    x_label_on_top : bool, optional
        If True, place x-axis label and ticks on top. Default is False.
    y_label_on_right : bool, optional
        If True, place y-axis label and ticks on right. Default is False.
    """
    if hide_labels[0]:
        ax.tick_params(axis='x', labelbottom=False, labeltop=False)
    else:
        if x_label_on_top:
            ax.tick_params(axis='x', labelbottom=False, labeltop=True)
            ax.xaxis.set_label_position('top')
        else:
            ax.tick_params(axis='x', labelbottom=True, labeltop=False)
            ax.xaxis.set_label_position('bottom')
    
    if hide_labels[1]:
        ax.tick_params(axis='y', labelleft=False, labelright=False)
    else:
        if y_label_on_right:
            ax.tick_params(axis='y', labelleft=False, labelright=True)
            ax.yaxis.set_label_position('right')
        else:
            ax.tick_params(axis='y', labelleft=True, labelright=False)
            ax.yaxis.set_label_position('left')
    
    if label_x:
        ax.set_xlabel(label_x)
    if label_y:
        ax.set_ylabel(label_y)
