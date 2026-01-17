"""
Unit tests for plotting functions.
"""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from costacorner.plotting import (
    compute_sigma_levels,
    plot_histogram,
    plot_contour,
    SIGMA_LEVELS
)


class TestComputeSigmaLevels:
    """Tests for compute_sigma_levels function."""
    
    def test_returns_correct_number_of_levels(self):
        """Should return one level per sigma."""
        data = np.random.rand(50, 50)
        data /= data.sum()
        
        levels = compute_sigma_levels(data, sigmas=(1, 2, 3))
        
        assert len(levels) == 3
    
    def test_levels_are_decreasing(self):
        """Levels should decrease from 1-sigma to 3-sigma."""
        x = np.linspace(-3, 3, 100)
        y = np.linspace(-3, 3, 100)
        X, Y = np.meshgrid(x, y)
        data = np.exp(-0.5 * (X**2 + Y**2))
        data /= data.sum()
        
        levels = compute_sigma_levels(data, sigmas=(1, 2, 3))
        
        # 1-sigma level should be highest (innermost)
        # 3-sigma level should be lowest (outermost)
        assert levels[0] >= levels[1] >= levels[2]
    
    def test_sigma_values_are_correct(self):
        """SIGMA_LEVELS constants should be correct."""
        assert np.isclose(SIGMA_LEVELS[1], 0.6827, atol=0.0001)
        assert np.isclose(SIGMA_LEVELS[2], 0.9545, atol=0.0001)
        assert np.isclose(SIGMA_LEVELS[3], 0.9973, atol=0.0001)
    
    def test_single_sigma(self):
        """Should work with single sigma level."""
        data = np.random.rand(30, 30)
        data /= data.sum()
        
        levels = compute_sigma_levels(data, sigmas=(2,))
        
        assert len(levels) == 1


class TestPlotHistogram:
    """Tests for plot_histogram function."""
    
    def test_creates_plot(self):
        """Should create a plot without errors."""
        fig, ax = plt.subplots()
        values = np.linspace(-3, 3, 50)
        marginal = np.exp(-0.5 * values**2)
        marginal /= marginal.sum()
        
        plot_histogram(ax, marginal, values)
        
        # Check that something was plotted
        assert len(ax.lines) > 0
        
        plt.close(fig)
    
    def test_shows_mean_line(self):
        """Should show mean line when show_mean=True."""
        fig, ax = plt.subplots()
        values = np.linspace(-3, 3, 50)
        marginal = np.exp(-0.5 * values**2)
        marginal /= marginal.sum()
        
        plot_histogram(ax, marginal, values, show_mean=True)
        
        # Should have at least one axvline (the mean)
        # Check for vertical lines
        assert len(ax.lines) >= 2  # histogram line + mean line
        
        plt.close(fig)
    
    def test_no_mean_line(self):
        """Should not show mean line when show_mean=False."""
        fig, ax = plt.subplots()
        values = np.linspace(-3, 3, 50)
        marginal = np.exp(-0.5 * values**2)
        marginal /= marginal.sum()
        
        plot_histogram(ax, marginal, values, show_mean=False)
        
        # Should only have the histogram line
        assert len(ax.lines) == 1
        
        plt.close(fig)
    
    def test_custom_colors(self):
        """Should accept custom colors."""
        fig, ax = plt.subplots()
        values = np.linspace(-3, 3, 50)
        marginal = np.exp(-0.5 * values**2)
        marginal /= marginal.sum()
        
        # Should not raise any errors
        plot_histogram(ax, marginal, values, color='purple', mean_color='green')
        
        plt.close(fig)


class TestPlotContour:
    """Tests for plot_contour function."""
    
    def test_creates_plot(self):
        """Should create a contour plot without errors."""
        fig, ax = plt.subplots()
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x, y)
        data = np.exp(-0.5 * (X**2 + Y**2))
        data /= data.sum()
        
        plot_contour(ax, data, x, y)
        
        # Check that contours were created
        assert len(ax.collections) > 0
        
        plt.close(fig)
    
    def test_custom_sigmas(self):
        """Should work with custom sigma levels."""
        fig, ax = plt.subplots()
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x, y)
        data = np.exp(-0.5 * (X**2 + Y**2))
        data /= data.sum()
        
        # Only 1 and 2 sigma
        plot_contour(ax, data, x, y, sigmas=(1, 2))
        
        plt.close(fig)
    
    def test_no_fill(self):
        """Should work without filled contours."""
        fig, ax = plt.subplots()
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x, y)
        data = np.exp(-0.5 * (X**2 + Y**2))
        data /= data.sum()
        
        plot_contour(ax, data, x, y, fill=False)
        
        plt.close(fig)
    
    def test_custom_colormap(self):
        """Should accept custom colormap."""
        fig, ax = plt.subplots()
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x, y)
        data = np.exp(-0.5 * (X**2 + Y**2))
        data /= data.sum()
        
        # Should not raise errors
        plot_contour(ax, data, x, y, cmap='Reds')
        
        plt.close(fig)
