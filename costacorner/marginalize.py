"""
Marginalization functions for computing 1D and 2D marginal distributions.

This module provides functions to compute marginalized probability distributions
by summing over specified axes of an N-dimensional probability array.
"""

import numpy as np
from typing import Union, Tuple


def marginalize_1d(data: np.ndarray, keep_axis: int) -> np.ndarray:
    """
    Compute the 1D marginal distribution by keeping only one axis.
    
    This function sums over all axes except the specified one to produce
    a 1D marginalized probability distribution.
    
    Parameters
    ----------
    data : np.ndarray
        N-dimensional probability array. Should be normalized (sum to 1)
        for proper probability interpretation.
    keep_axis : int
        The axis to keep in the marginalized distribution. All other
        axes will be summed over.
        
    Returns
    -------
    np.ndarray
        1D array containing the marginalized probability distribution.
        
    Examples
    --------
    >>> import numpy as np
    >>> # 3D probability array
    >>> data = np.random.rand(10, 20, 30)
    >>> data /= data.sum()
    >>> 
    >>> # Get marginal for axis 0
    >>> marginal = marginalize_1d(data, keep_axis=0)
    >>> print(marginal.shape)  # (10,)
    >>> print(np.isclose(marginal.sum(), 1.0))  # True
    
    Raises
    ------
    ValueError
        If keep_axis is out of bounds for the array dimensions.
    """
    if keep_axis < 0 or keep_axis >= data.ndim:
        raise ValueError(
            f"keep_axis={keep_axis} is out of bounds for array with {data.ndim} dimensions"
        )
    
    # Sum over all axes except the one we want to keep
    axes_to_sum = tuple(i for i in range(data.ndim) if i != keep_axis)
    return np.sum(data, axis=axes_to_sum)


def marginalize_2d(data: np.ndarray, keep_axis1: int, keep_axis2: int) -> np.ndarray:
    """
    Compute the 2D marginal distribution by keeping two axes.
    
    This function sums over all axes except the two specified ones to produce
    a 2D marginalized probability distribution.
    
    Parameters
    ----------
    data : np.ndarray
        N-dimensional probability array. Should be normalized (sum to 1)
        for proper probability interpretation.
    keep_axis1 : int
        The first axis to keep in the marginalized distribution.
    keep_axis2 : int
        The second axis to keep in the marginalized distribution.
        
    Returns
    -------
    np.ndarray
        2D array containing the marginalized probability distribution.
        The shape will be (data.shape[keep_axis1], data.shape[keep_axis2]).
        
    Examples
    --------
    >>> import numpy as np
    >>> # 4D probability array
    >>> data = np.random.rand(10, 20, 30, 40)
    >>> data /= data.sum()
    >>> 
    >>> # Get 2D marginal for axes 1 and 3
    >>> marginal = marginalize_2d(data, keep_axis1=1, keep_axis2=3)
    >>> print(marginal.shape)  # (20, 40)
    >>> print(np.isclose(marginal.sum(), 1.0))  # True
    
    Raises
    ------
    ValueError
        If keep_axis1 or keep_axis2 is out of bounds, or if they are equal.
    """
    if keep_axis1 < 0 or keep_axis1 >= data.ndim:
        raise ValueError(
            f"keep_axis1={keep_axis1} is out of bounds for array with {data.ndim} dimensions"
        )
    if keep_axis2 < 0 or keep_axis2 >= data.ndim:
        raise ValueError(
            f"keep_axis2={keep_axis2} is out of bounds for array with {data.ndim} dimensions"
        )
    if keep_axis1 == keep_axis2:
        raise ValueError(
            f"keep_axis1 and keep_axis2 must be different, got {keep_axis1} for both"
        )
    
    # Sum over all axes except the two we want to keep
    axes_to_sum = tuple(i for i in range(data.ndim) if i not in (keep_axis1, keep_axis2))
    result = np.sum(data, axis=axes_to_sum)
    
    # Ensure the result has the correct orientation
    # The result axes correspond to the kept axes in their original order
    if keep_axis1 > keep_axis2:
        # Need to transpose to maintain consistent axis ordering
        result = result.T
        
    return result


def compute_axis_values(data: np.ndarray, axis: int, 
                        range_min: float = 0.0, 
                        range_max: float = 1.0) -> np.ndarray:
    """
    Compute the axis values (bin centers) for a given axis.
    
    This function generates evenly spaced values representing the centers
    of the bins along a given axis.
    
    Parameters
    ----------
    data : np.ndarray
        N-dimensional probability array.
    axis : int
        The axis for which to compute values.
    range_min : float, optional
        Minimum value of the axis range. Default is 0.0.
    range_max : float, optional
        Maximum value of the axis range. Default is 1.0.
        
    Returns
    -------
    np.ndarray
        1D array of axis values (bin centers).
        
    Examples
    --------
    >>> import numpy as np
    >>> data = np.random.rand(10, 20, 30)
    >>> values = compute_axis_values(data, axis=1, range_min=-5, range_max=5)
    >>> print(values.shape)  # (20,)
    >>> print(values[0], values[-1])  # Approximately -5 to 5
    """
    n_bins = data.shape[axis]
    return np.linspace(range_min, range_max, n_bins)


def compute_mean_from_marginal(marginal_1d: np.ndarray, 
                                axis_values: np.ndarray) -> float:
    """
    Compute the mean (expected value) from a 1D marginal distribution.
    
    Parameters
    ----------
    marginal_1d : np.ndarray
        1D marginalized probability distribution.
    axis_values : np.ndarray
        Values corresponding to each bin in the marginal distribution.
        
    Returns
    -------
    float
        The mean value (weighted average by probability).
        
    Examples
    --------
    >>> import numpy as np
    >>> # Symmetric distribution centered at 0
    >>> values = np.linspace(-5, 5, 100)
    >>> marginal = np.exp(-0.5 * values**2)
    >>> marginal /= marginal.sum()
    >>> mean = compute_mean_from_marginal(marginal, values)
    >>> print(np.isclose(mean, 0.0, atol=0.1))  # True
    """
    # Normalize to ensure proper probability
    prob = marginal_1d / marginal_1d.sum()
    return np.sum(prob * axis_values)
