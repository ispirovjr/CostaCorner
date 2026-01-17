"""
Demo script for CostaCorner package.

This script generates example corner plots to demonstrate the package functionality
and provides visual verification of the implementation.

Run this script from the Corner directory:
    python demo/demo_corner.py
"""

# Use Agg backend to avoid Tkinter issues
import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add parent directory to path for development
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from costacorner import corner_plot, corner


def create_output_dir():
    """Create output directory if it doesn't exist."""
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def create_2d_gaussian():
    """Create a 2D Gaussian probability distribution."""
    n = 50
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    # 2D Gaussian with correlation
    rho = 0.5  # Correlation coefficient
    data = np.exp(-0.5 / (1 - rho**2) * (X**2 + Y**2 - 2*rho*X*Y))
    data /= data.sum()
    
    return data, [(-3, 3), (-3, 3)]


def create_3d_gaussian():
    """Create a 3D Gaussian probability distribution."""
    n = 30
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    z = np.linspace(-3, 3, n)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    # 3D Gaussian with different widths and some correlation
    data = np.exp(-0.5 * (X**2 + 0.5*Y**2 + 0.3*Z**2 + 0.3*X*Y))
    data /= data.sum()
    
    return data, [(-3, 3), (-3, 3), (-3, 3)]


def create_5d_gaussian():
    """Create a 5D Gaussian probability distribution."""
    n = 12  # Smaller size for 5D to keep memory reasonable
    x = np.linspace(-3, 3, n)
    grids = np.meshgrid(*[x]*5, indexing='ij')
    
    # Simple 5D Gaussian (uncorrelated for simplicity)
    data = np.exp(-0.5 * sum(g**2 for g in grids))
    data /= data.sum()
    
    return data, [(-3, 3)] * 5


def create_4d_multimodal():
    """Create a 4D bimodal distribution for more interesting visualization."""
    n = 15
    x = np.linspace(-4, 4, n)
    grids = np.meshgrid(*[x]*4, indexing='ij')
    X, Y, Z, W = grids
    
    # Bimodal: two Gaussian peaks
    mode1 = np.exp(-0.5 * ((X-1.5)**2 + (Y-1)**2 + Z**2 + W**2))
    mode2 = np.exp(-0.5 * ((X+1.5)**2 + (Y+1)**2 + Z**2 + W**2))
    data = mode1 + 0.7 * mode2
    data /= data.sum()
    
    return data, [(-4, 4)] * 4


def demo_2d():
    """Generate 2D corner plot demo."""
    print("Generating 2D corner plot...")
    
    data, ranges = create_2d_gaussian()
    
    fig, axes = corner_plot(
        data,
        labels=['Parameter X', 'Parameter Y'],
        ranges=ranges,
        title='2D Gaussian Distribution (ρ=0.5)',
        color='steelblue',
        cmap='Blues'
    )
    
    return fig, 'corner_2d.png'


def demo_3d():
    """Generate 3D corner plot demo."""
    print("Generating 3D corner plot...")
    
    data, ranges = create_3d_gaussian()
    
    fig, axes = corner_plot(
        data,
        labels=['α', 'β', 'γ'],
        ranges=ranges,
        title='3D Gaussian Distribution',
        color='darkgreen',
        cmap='Greens'
    )
    
    return fig, 'corner_3d.png'


def demo_5d():
    """Generate 5D corner plot demo."""
    print("Generating 5D corner plot...")
    
    data, ranges = create_5d_gaussian()
    
    fig, axes = corner_plot(
        data,
        labels=['A', 'B', 'C', 'D', 'E'],
        ranges=ranges,
        title='5D Gaussian Distribution',
        color='darkred',
        cmap='Reds',
        figsize=(12, 12)
    )
    
    return fig, 'corner_5d.png'


def demo_4d_multimodal():
    """Generate 4D multimodal corner plot demo."""
    print("Generating 4D multimodal corner plot...")
    
    data, ranges = create_4d_multimodal()
    
    fig, axes = corner_plot(
        data,
        labels=['Mass', 'Velocity', 'Distance', 'Time'],
        ranges=ranges,
        title='4D Bimodal Distribution',
        color='purple',
        cmap='Purples',
        figsize=(10, 10)
    )
    
    return fig, 'corner_4d_multimodal.png'


def demo_corner_positions():
    """Demonstrate different corner positions."""
    print("Generating corner position comparison...")
    
    data, ranges = create_3d_gaussian()
    labels = ['X', 'Y', 'Z']
    
    positions = ['bottom-left', 'bottom-right', 'top-left', 'top-right']
    figs = []
    
    for pos in positions:
        fig, axes = corner_plot(
            data,
            corner=pos,
            labels=labels,
            ranges=ranges,
            title=f'Corner Position: {pos}',
            color='teal',
            cmap='GnBu',
            figsize=(8, 8)
        )
        figs.append((fig, f'corner_position_{pos.replace("-", "_")}.png'))
    
    return figs


def main():
    """Run all demos and save output."""
    output_dir = create_output_dir()
    
    print("=" * 50)
    print("CostaCorner Demo")
    print("=" * 50)
    print()
    
    # Run individual demos
    demos = [
        demo_2d,
        demo_3d,
        demo_5d,
        demo_4d_multimodal,
    ]
    
    for demo_func in demos:
        fig, filename = demo_func()
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"  Saved: {filepath}")
        plt.close(fig)
    
    # Corner positions demo (returns multiple figures)
    print("\nGenerating corner position demos...")
    position_figs = demo_corner_positions()
    for fig, filename in position_figs:
        filepath = os.path.join(output_dir, filename)
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"  Saved: {filepath}")
        plt.close(fig)
    
    print()
    print("=" * 50)
    print("All demos completed successfully!")
    print(f"Output files saved to: {output_dir}")
    print("=" * 50)


if __name__ == '__main__':
    main()
