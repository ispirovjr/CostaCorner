"""
Core corner plot functionality.

This module provides the main corner_plot function and its shorthand alias
for creating corner plots from N-dimensional probability arrays.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from typing import Tuple, Optional, List, Dict, Any, Union

from .marginalize import marginalize_1d, marginalize_2d, compute_axis_values, compute_mean_from_marginal
from .plotting import plot_histogram, plot_contour, setup_axes_style


# Valid corner positions
VALID_CORNERS = ('bottom-left', 'bottom-right', 'top-left', 'top-right')


def corner_plot(
    data: np.ndarray,
    corner: str = 'bottom-left',
    labels: Optional[List[str]] = None,
    ranges: Optional[List[Tuple[float, float]]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    color: Optional[str] = None,
    cmap: Optional[str] = None,
    show_mean: bool = True,
    sigmas: Tuple[int, ...] = (1, 2, 3),
    fill_contours: bool = True,
    fill_alpha: float = 0.5,
    hist_alpha: float = 0.3,
    mean_color: str = 'red',
    show_legend: bool = True,
    fig: Optional[Figure] = None,
    axes: Optional[np.ndarray] = None,
    **kwargs
) -> Tuple[Figure, np.ndarray]:
    """
    Create a corner plot from an N-dimensional probability array.
    """
    # Validate input
    if data.ndim < 2:
        raise ValueError(f"Data must have at least 2 dimensions, got {data.ndim}")
    
    if corner not in VALID_CORNERS:
        raise ValueError(f"corner must be one of {VALID_CORNERS}, got '{corner}'")
    
    ndim = data.ndim
    
    # Set default labels
    if labels is None:
        labels = [f'Param {i}' for i in range(ndim)]
    elif len(labels) != ndim:
        raise ValueError(f"labels must have length {ndim}, got {len(labels)}")
    
    # Set default ranges
    if ranges is None:
        ranges = [(0, 1) for _ in range(ndim)]
    elif len(ranges) != ndim:
        raise ValueError(f"ranges must have length {ndim}, got {len(ranges)}")
    
    # Compute axis values for each dimension
    axis_values = [
        compute_axis_values(data, i, ranges[i][0], ranges[i][1])
        for i in range(ndim)
    ]
    
    # Set default figsize
    if figsize is None:
        figsize = (2.5 * ndim, 2.5 * ndim)
    
    # Create figure and axes grid
    if fig is None or axes is None:
        fig, axes = plt.subplots(ndim, ndim, figsize=figsize, **kwargs)
        axes = np.atleast_2d(axes)
        if axes.shape != (ndim, ndim):
            axes = axes.reshape(ndim, ndim)
    
    # Parse corner position
    is_bottom = corner.startswith('bottom')
    is_left = corner.endswith('left')
    
    # Swap top-left and top-right (fix for correct visual appearance)
    if not is_bottom:
        is_left = not is_left
    
    # Set default color
    plot_color = color if color is not None else 'C0'
    used_cmap = cmap if cmap else 'Blues'
    
    # Track empty panels for legend
    empty_panels = []
    
    # === MAIN PLOTTING LOOP ===
    # For each panel (i, j), determine:
    # 1. Is it a histogram (diagonal)?
    # 2. Is it a contour (off-diagonal in filled triangle)?
    # 3. Is it empty?
    
    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            
            # Determine what goes in this panel based on corner position
            # The key insight:
            # - bottom-left: histograms on main diagonal, contours where i > j
            # - bottom-right: histograms on anti-diagonal, contours where i > (n-1-j)
            # - top-left: histograms on main diagonal, contours where i < j
            # - top-right: histograms on anti-diagonal, contours where i < (n-1-j)
            
            if is_left:
                # Left corners: parameter index = position on main diagonal
                diag_check = (i == j)
                if is_bottom:
                    contour_check = (i > j)  # Below main diagonal
                else:
                    contour_check = (i < j)  # Above main diagonal
                param_for_hist = i
                x_param_for_contour = j
                y_param_for_contour = i
            else:
                # Right corners: parameter index = position on anti-diagonal
                diag_check = (i == (ndim - 1 - j))
                if is_bottom:
                    contour_check = (i > (ndim - 1 - j))  # Below anti-diagonal
                else:
                    contour_check = (i < (ndim - 1 - j))  # Above anti-diagonal
                param_for_hist = ndim - 1 - j
                x_param_for_contour = ndim - 1 - j
                y_param_for_contour = i
            
            # Now plot the appropriate content
            if diag_check:
                # === HISTOGRAM ===
                param = param_for_hist
                marginal = marginalize_1d(data, param)
                values = axis_values[param]
                
                plot_histogram(
                    ax, marginal, values,
                    show_mean=show_mean,
                    color=plot_color,
                    fill_alpha=hist_alpha,
                    mean_color=mean_color
                )
                
                ax.set_ylim(0, None)
                ax.set_xlim(ranges[param])
                
                # Label visibility for histograms
                # X-label: on edge row (bottom for bottom corners, top for top corners)
                if is_bottom:
                    show_x = (i == ndim - 1)
                else:
                    show_x = (i == 0)
                
                # Y-labels never on histograms
                setup_axes_style(
                    ax,
                    hide_labels=(not show_x, True),
                    label_x=labels[param] if show_x else None,
                    label_y=None,
                    x_label_on_top=not is_bottom,
                    y_label_on_right=not is_left
                )
                
            elif contour_check:
                # === CONTOUR ===
                x_p = x_param_for_contour
                y_p = y_param_for_contour
                
                marginal = marginalize_2d(data, x_p, y_p)
                
                plot_contour(
                    ax, marginal.T,
                    axis_values[x_p], axis_values[y_p],
                    sigmas=sigmas,
                    cmap=used_cmap,
                    fill=fill_contours,
                    fill_alpha=fill_alpha
                )
                
                ax.set_xlim(ranges[x_p])
                ax.set_ylim(ranges[y_p])
                
                # Label visibility for contours
                # X-label: on edge row
                if is_bottom:
                    show_x = (i == ndim - 1)
                else:
                    show_x = (i == 0)
                
                # Y-label: on edge column of CONTOUR region
                # For left corners: leftmost contour column in this row
                # For right corners: rightmost contour column in this row
                if is_left:
                    if is_bottom:
                        # bottom-left: contours at i > j, leftmost contour is at j = 0
                        show_y = (j == 0)
                    else:
                        # top-left: contours at i < j, leftmost contour is at j = i + 1
                        show_y = (j == i + 1)
                else:
                    if is_bottom:
                        # bottom-right: contours at i > (n-1-j), rightmost contour is at j = n-1
                        show_y = (j == ndim - 1)
                    else:
                        # top-right: contours at i < (n-1-j), rightmost contour is at j = n-2-i
                        show_y = (j == ndim - 2 - i)
                
                setup_axes_style(
                    ax,
                    hide_labels=(not show_x, not show_y),
                    label_x=labels[x_p] if show_x else None,
                    label_y=labels[y_p] if show_y else None,
                    x_label_on_top=not is_bottom,
                    y_label_on_right=not is_left
                )
                
            else:
                # === EMPTY ===
                ax.axis('off')
                empty_panels.append((i, j))
    
    # === ADD LEGEND ===
    if show_legend and empty_panels:
        # Pick a good empty panel for the legend
        # Prefer the one closest to the center of the empty region
        if is_bottom and is_left:
            legend_pos = empty_panels[0]  # Top-right of grid
        elif is_bottom and not is_left:
            legend_pos = empty_panels[0]  # Top-left of grid
        elif not is_bottom and is_left:
            legend_pos = empty_panels[-1]  # Bottom-right of grid
        else:
            legend_pos = empty_panels[-1]  # Bottom-left of grid
        
        legend_ax = axes[legend_pos[0], legend_pos[1]]
        legend_ax.axis('on')
        legend_ax.set_xticks([])
        legend_ax.set_yticks([])
        for spine in legend_ax.spines.values():
            spine.set_visible(False)
        
        # Create legend entries
        cm = plt.get_cmap(used_cmap)
        legend_elements = [
            Line2D([0], [0], color=mean_color, linestyle='--', linewidth=1.5, 
                   label='Mean'),
            Patch(facecolor=cm(0.8), edgecolor='black', label='1σ (68.3%)'),
            Patch(facecolor=cm(0.5), edgecolor='black', label='2σ (95.5%)'),
            Patch(facecolor=cm(0.3), edgecolor='black', label='3σ (99.7%)'),
        ]
        
        legend_ax.legend(handles=legend_elements, loc='center', 
                        frameon=True, fontsize=9)
    
    # Add title
    if title:
        fig.suptitle(title, fontsize=14)
    
    # Adjust layout
    fig.tight_layout()
    
    return fig, axes


def corner(data: np.ndarray, **kwargs) -> Tuple[Figure, np.ndarray]:
    """
    Shorthand alias for corner_plot.
    """
    return corner_plot(data, **kwargs)
