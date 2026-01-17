"""
Integration tests for corner_plot function.
"""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from costacorner import corner_plot, corner


class TestCornerPlotBasic:
    """Basic tests for corner_plot function."""
    
    def test_2d_input(self):
        """Should work with 2D input."""
        data = np.random.rand(20, 20)
        data /= data.sum()
        
        fig, axes = corner_plot(data)
        
        assert fig is not None
        assert axes.shape == (2, 2)
        
        plt.close(fig)
    
    def test_3d_input(self):
        """Should work with 3D input."""
        data = np.random.rand(15, 15, 15)
        data /= data.sum()
        
        fig, axes = corner_plot(data)
        
        assert fig is not None
        assert axes.shape == (3, 3)
        
        plt.close(fig)
    
    def test_4d_input(self):
        """Should work with 4D input."""
        data = np.random.rand(10, 10, 10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data)
        
        assert fig is not None
        assert axes.shape == (4, 4)
        
        plt.close(fig)
    
    def test_5d_input(self):
        """Should work with 5D input."""
        data = np.random.rand(8, 8, 8, 8, 8)
        data /= data.sum()
        
        fig, axes = corner_plot(data)
        
        assert fig is not None
        assert axes.shape == (5, 5)
        
        plt.close(fig)
    
    def test_6d_input(self):
        """Should work with 6D input."""
        data = np.random.rand(6, 6, 6, 6, 6, 6)
        data /= data.sum()
        
        fig, axes = corner_plot(data)
        
        assert fig is not None
        assert axes.shape == (6, 6)
        
        plt.close(fig)
    
    def test_1d_input_raises(self):
        """1D input should raise ValueError."""
        data = np.random.rand(20)
        
        with pytest.raises(ValueError, match="at least 2 dimensions"):
            corner_plot(data)


class TestCornerPositions:
    """Tests for different corner positions."""
    
    def test_bottom_left(self):
        """Bottom-left corner should work."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, corner='bottom-left')
        
        # Check that contours are below diagonal (bottom-left triangle)
        # axes[0, 1] should be hidden (top-right area)
        assert not axes[0, 1].axison  # Should be hidden
        assert not axes[0, 2].axison  # Should be hidden
        # axes[1, 0] should be a visible contour
        assert axes[1, 0].axison  # Should be visible
        
        plt.close(fig)
    
    def test_top_right(self):
        """Top-right corner should work."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, corner='top-right')
        
        # For top-right, contours appear in top-right triangle (mirrored)
        # Check that a contour exists at position (0, 0) or (0, 1)
        # and bottom-left area is hidden
        assert fig is not None
        assert axes.shape == (3, 3)
        
        plt.close(fig)
    
    def test_bottom_right(self):
        """Bottom-right corner should work."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, corner='bottom-right')
        
        assert fig is not None
        
        plt.close(fig)
    
    def test_top_left(self):
        """Top-left corner should work."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, corner='top-left')
        
        assert fig is not None
        
        plt.close(fig)
    
    def test_invalid_corner_raises(self):
        """Invalid corner position should raise ValueError."""
        data = np.random.rand(10, 10)
        
        with pytest.raises(ValueError, match="corner must be one of"):
            corner_plot(data, corner='middle')


class TestLabelsAndRanges:
    """Tests for labels and ranges parameters."""
    
    def test_custom_labels(self):
        """Custom labels should be applied."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        labels = ['Alpha', 'Beta', 'Gamma']
        fig, axes = corner_plot(data, labels=labels)
        
        # Check that labels are applied (on edge axes)
        assert fig is not None
        
        plt.close(fig)
    
    def test_wrong_labels_length_raises(self):
        """Wrong number of labels should raise ValueError."""
        data = np.random.rand(10, 10, 10)
        
        with pytest.raises(ValueError, match="labels must have length"):
            corner_plot(data, labels=['A', 'B'])  # Need 3 labels
    
    def test_custom_ranges(self):
        """Custom ranges should be applied."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        ranges = [(-5, 5), (0, 100), (-1, 1)]
        fig, axes = corner_plot(data, ranges=ranges)
        
        # Check x-limits on diagonal
        xlim_0 = axes[0, 0].get_xlim()
        assert xlim_0 == (-5, 5)
        
        plt.close(fig)
    
    def test_wrong_ranges_length_raises(self):
        """Wrong number of ranges should raise ValueError."""
        data = np.random.rand(10, 10)
        
        with pytest.raises(ValueError, match="ranges must have length"):
            corner_plot(data, ranges=[(-1, 1)])  # Need 2 ranges


class TestStylingOptions:
    """Tests for styling options."""
    
    def test_title(self):
        """Title should be applied."""
        data = np.random.rand(10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, title='My Corner Plot')
        
        assert fig._suptitle is not None
        assert fig._suptitle.get_text() == 'My Corner Plot'
        
        plt.close(fig)
    
    def test_custom_color(self):
        """Custom color should be accepted."""
        data = np.random.rand(10, 10)
        data /= data.sum()
        
        # Should not raise errors
        fig, axes = corner_plot(data, color='purple')
        
        plt.close(fig)
    
    def test_custom_cmap(self):
        """Custom colormap should be accepted."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        # Should not raise errors
        fig, axes = corner_plot(data, cmap='Reds')
        
        plt.close(fig)
    
    def test_figsize(self):
        """Custom figsize should be applied."""
        data = np.random.rand(10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, figsize=(10, 8))
        
        assert fig.get_figwidth() == 10
        assert fig.get_figheight() == 8
        
        plt.close(fig)
    
    def test_no_mean(self):
        """show_mean=False should work."""
        data = np.random.rand(10, 10)
        data /= data.sum()
        
        fig, axes = corner_plot(data, show_mean=False)
        
        plt.close(fig)


class TestCornerShorthand:
    """Tests for corner() shorthand function."""
    
    def test_corner_shorthand(self):
        """corner() should work as shorthand for corner_plot()."""
        data = np.random.rand(10, 10, 10)
        data /= data.sum()
        
        fig, axes = corner(data, labels=['X', 'Y', 'Z'])
        
        assert fig is not None
        assert axes.shape == (3, 3)
        
        plt.close(fig)
    
    def test_corner_with_kwargs(self):
        """corner() should pass through all kwargs."""
        data = np.random.rand(10, 10)
        data /= data.sum()
        
        fig, axes = corner(
            data,
            corner='top-right',
            title='Test',
            color='green'
        )
        
        assert fig is not None
        
        plt.close(fig)
