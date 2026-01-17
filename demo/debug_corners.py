"""
Debug script to analyze corner plot panel positions.
This will help identify where histograms, contours, and empty panels should be.
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import os

# Expected behavior for a 3D corner plot:
# 
# For BOTTOM-LEFT (standard):
#   - Row 0: [Hist_0,  Empty,   Empty  ]
#   - Row 1: [Cont_01, Hist_1,  Empty  ]
#   - Row 2: [Cont_02, Cont_12, Hist_2 ]
#   X-labels on bottom row, Y-labels on left column
#
# For BOTTOM-RIGHT (mirrored horizontally):
#   - Row 0: [Empty,   Empty,   Hist_0 ]
#   - Row 1: [Empty,   Hist_1,  Cont_01]
#   - Row 2: [Hist_2,  Cont_12, Cont_02]
#   X-labels on bottom row, Y-labels on right column
#
# For TOP-LEFT:
#   - Row 0: [Hist_0,  Cont_01, Cont_02]
#   - Row 1: [Empty,   Hist_1,  Cont_12]
#   - Row 2: [Empty,   Empty,   Hist_2 ]
#   X-labels on top row, Y-labels on left column
#
# For TOP-RIGHT:
#   - Row 0: [Cont_02, Cont_01, Hist_0 ]
#   - Row 1: [Cont_12, Hist_1,  Empty  ]
#   - Row 2: [Hist_2,  Empty,   Empty  ]
#   X-labels on top row, Y-labels on right column

def debug_corner_positions(corner='bottom-left', ndim=3):
    """Print expected panel layout for debugging."""
    
    print(f"\n{'='*50}")
    print(f"Expected layout for corner='{corner}' with ndim={ndim}")
    print(f"{'='*50}")
    
    is_bottom = corner.startswith('bottom')
    is_left = corner.endswith('left')
    
    # Create matrix to show what each panel should be
    layout = []
    for i in range(ndim):
        row = []
        for j in range(ndim):
            if i == j:
                # Diagonal = histogram
                if is_left:
                    param = i
                else:
                    param = ndim - 1 - i  # Reversed for right
                row.append(f"H{param}")
            else:
                # Check if this is a contour panel
                if is_bottom:
                    is_contour = (i > j) if is_left else (i > j)  # Below diagonal
                else:
                    is_contour = (i < j) if is_left else (i < j)  # Above diagonal
                
                if is_contour:
                    if is_left:
                        x_param, y_param = j, i
                    else:
                        x_param, y_param = ndim - 1 - j, i
                    row.append(f"C{x_param}{y_param}")
                else:
                    row.append("---")
        layout.append(row)
    
    # Print grid
    print("\nPanel layout (H=histogram, C=contour, ---=empty):")
    for i, row in enumerate(layout):
        print(f"  Row {i}: {row}")
    
    # Label positions
    if is_bottom:
        x_label_row = ndim - 1
    else:
        x_label_row = 0
    
    if is_left:
        y_label_col = 0
    else:
        y_label_col = ndim - 1
    
    print(f"\nX-labels on: row {x_label_row} ({'bottom' if is_bottom else 'top'})")
    print(f"Y-labels on: col {y_label_col} ({'left' if is_left else 'right'})")
    
    # Count plots
    n_hist = ndim
    n_contour = sum(1 for row in layout for cell in row if cell.startswith('C'))
    n_empty = sum(1 for row in layout for cell in row if cell == '---')
    
    print(f"\nTotal: {n_hist} histograms + {n_contour} contours + {n_empty} empty = {ndim*ndim}")
    
    return layout


def generate_debug_plot(corner='bottom-left'):
    """Generate a debug plot showing panel indices."""
    ndim = 3
    fig, axes = plt.subplots(ndim, ndim, figsize=(8, 8))
    
    is_bottom = corner.startswith('bottom')
    is_left = corner.endswith('left')
    
    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            
            # What should this panel be?
            if i == j:
                panel_type = "HIST"
                color = 'lightblue'
                if is_left:
                    param = i
                else:
                    param = ndim - 1 - i
                text = f"Hist\nParam {param}"
            else:
                # Check contour position
                if is_bottom:
                    is_contour = (i > j) if is_left else (i > j)
                else:
                    is_contour = (i < j) if is_left else (i < j)
                
                if is_contour:
                    panel_type = "CONTOUR"
                    color = 'lightgreen'
                    if is_left:
                        x_p, y_p = j, i
                    else:
                        x_p, y_p = ndim - 1 - j, i
                    text = f"Contour\nX:{x_p} Y:{y_p}"
                else:
                    panel_type = "EMPTY"
                    color = 'lightgray'
                    text = "Empty\n(legend?)"
            
            ax.set_facecolor(color)
            ax.text(0.5, 0.5, f"({i},{j})\n{text}", 
                    ha='center', va='center', fontsize=8,
                    transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            
            # Add labels on edge
            if is_bottom and i == ndim - 1:
                ax.set_xlabel(f'Label {j if is_left else ndim-1-j}', fontsize=10)
            elif not is_bottom and i == 0:
                ax.xaxis.set_label_position('top')
                ax.set_xlabel(f'Label {j if is_left else ndim-1-j}', fontsize=10)
            
            if is_left and j == 0 and panel_type == "CONTOUR":
                ax.set_ylabel(f'Label {i}', fontsize=10)
            elif not is_left and j == ndim - 1 and panel_type == "CONTOUR":
                ax.yaxis.set_label_position('right')
                ax.set_ylabel(f'Label {i}', fontsize=10)
    
    fig.suptitle(f"Debug: corner='{corner}'", fontsize=14)
    fig.tight_layout()
    
    return fig


if __name__ == '__main__':
    # Print expected layouts
    corners = ['bottom-left', 'bottom-right', 'top-left', 'top-right']
    
    for corner in corners:
        debug_corner_positions(corner, ndim=3)
    
    # Generate debug plots
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n\nGenerating debug plots...")
    for corner in corners:
        fig = generate_debug_plot(corner)
        filepath = os.path.join(output_dir, f'debug_{corner.replace("-", "_")}.png')
        fig.savefig(filepath, dpi=100, bbox_inches='tight')
        print(f"  Saved: {filepath}")
        plt.close(fig)
