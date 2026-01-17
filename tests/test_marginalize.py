"""
Unit tests for marginalization functions.
"""

import numpy as np
import pytest
from costacorner.marginalize import (
    marginalize_1d, 
    marginalize_2d, 
    compute_axis_values,
    compute_mean_from_marginal
)


class TestMarginalize1D:
    """Tests for marginalize_1d function."""
    
    def test_preserves_normalization(self):
        """Marginalization should preserve normalization."""
        data = np.random.rand(10, 20, 30)
        data /= data.sum()
        
        marginal = marginalize_1d(data, keep_axis=1)
        
        assert np.isclose(marginal.sum(), 1.0, atol=1e-10)
    
    def test_correct_shape(self):
        """Marginal should have correct shape."""
        data = np.random.rand(10, 20, 30)
        
        marginal = marginalize_1d(data, keep_axis=0)
        assert marginal.shape == (10,)
        
        marginal = marginalize_1d(data, keep_axis=1)
        assert marginal.shape == (20,)
        
        marginal = marginalize_1d(data, keep_axis=2)
        assert marginal.shape == (30,)
    
    def test_2d_input(self):
        """Should work with 2D input."""
        data = np.random.rand(15, 25)
        data /= data.sum()
        
        marginal_0 = marginalize_1d(data, keep_axis=0)
        marginal_1 = marginalize_1d(data, keep_axis=1)
        
        assert marginal_0.shape == (15,)
        assert marginal_1.shape == (25,)
        assert np.isclose(marginal_0.sum(), 1.0)
        assert np.isclose(marginal_1.sum(), 1.0)
    
    def test_invalid_axis_raises(self):
        """Invalid axis should raise ValueError."""
        data = np.random.rand(10, 20)
        
        with pytest.raises(ValueError):
            marginalize_1d(data, keep_axis=2)
        
        with pytest.raises(ValueError):
            marginalize_1d(data, keep_axis=-1)
    
    def test_known_distribution(self):
        """Test with known separable distribution."""
        # Create separable distribution: P(x,y) = P(x) * P(y)
        x_prob = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        y_prob = np.array([0.25, 0.5, 0.25])
        
        data = np.outer(x_prob, y_prob)
        
        marginal_x = marginalize_1d(data, keep_axis=0)
        marginal_y = marginalize_1d(data, keep_axis=1)
        
        np.testing.assert_array_almost_equal(marginal_x, x_prob)
        np.testing.assert_array_almost_equal(marginal_y, y_prob)


class TestMarginalize2D:
    """Tests for marginalize_2d function."""
    
    def test_preserves_normalization(self):
        """Marginalization should preserve normalization."""
        data = np.random.rand(10, 15, 20, 25)
        data /= data.sum()
        
        marginal = marginalize_2d(data, keep_axis1=1, keep_axis2=3)
        
        assert np.isclose(marginal.sum(), 1.0, atol=1e-10)
    
    def test_correct_shape(self):
        """Marginal should have correct shape."""
        data = np.random.rand(10, 15, 20, 25)
        
        marginal = marginalize_2d(data, keep_axis1=0, keep_axis2=2)
        assert marginal.shape == (10, 20)
        
        marginal = marginalize_2d(data, keep_axis1=1, keep_axis2=3)
        assert marginal.shape == (15, 25)
    
    def test_3d_input(self):
        """Should work with 3D input."""
        data = np.random.rand(10, 15, 20)
        data /= data.sum()
        
        marginal = marginalize_2d(data, keep_axis1=0, keep_axis2=1)
        assert marginal.shape == (10, 15)
        assert np.isclose(marginal.sum(), 1.0)
    
    def test_invalid_axis_raises(self):
        """Invalid axis should raise ValueError."""
        data = np.random.rand(10, 20, 30)
        
        with pytest.raises(ValueError):
            marginalize_2d(data, keep_axis1=3, keep_axis2=1)
        
        with pytest.raises(ValueError):
            marginalize_2d(data, keep_axis1=0, keep_axis2=3)
    
    def test_same_axis_raises(self):
        """Same axis for both should raise ValueError."""
        data = np.random.rand(10, 20)
        
        with pytest.raises(ValueError):
            marginalize_2d(data, keep_axis1=1, keep_axis2=1)


class TestComputeAxisValues:
    """Tests for compute_axis_values function."""
    
    def test_default_range(self):
        """Default range should be 0 to 1."""
        data = np.random.rand(10, 20)
        
        values = compute_axis_values(data, axis=0)
        
        assert len(values) == 10
        assert values[0] == 0.0
        assert values[-1] == 1.0
    
    def test_custom_range(self):
        """Custom range should be honored."""
        data = np.random.rand(50, 100)
        
        values = compute_axis_values(data, axis=1, range_min=-5, range_max=5)
        
        assert len(values) == 100
        assert values[0] == -5.0
        assert values[-1] == 5.0


class TestComputeMeanFromMarginal:
    """Tests for compute_mean_from_marginal function."""
    
    def test_symmetric_distribution(self):
        """Symmetric distribution should have mean at center."""
        values = np.linspace(-5, 5, 101)
        marginal = np.exp(-0.5 * values**2)  # Gaussian centered at 0
        
        mean = compute_mean_from_marginal(marginal, values)
        
        assert np.isclose(mean, 0.0, atol=0.01)
    
    def test_shifted_distribution(self):
        """Shifted distribution should have shifted mean."""
        values = np.linspace(-5, 5, 101)
        center = 2.0
        marginal = np.exp(-0.5 * (values - center)**2)
        
        mean = compute_mean_from_marginal(marginal, values)
        
        assert np.isclose(mean, center, atol=0.1)
    
    def test_uniform_distribution(self):
        """Uniform distribution mean should be at center of range."""
        values = np.linspace(0, 10, 100)
        marginal = np.ones(100)
        
        mean = compute_mean_from_marginal(marginal, values)
        
        assert np.isclose(mean, 5.0, atol=0.1)
