"""Visualization functions for signal plotting."""

import matplotlib.pyplot as plt

def plot_signals_with_gradients(time, signal1, signal2, grad_points1, grad_points2, labels):
    """Plot two signals with gradient lines."""
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Plot first signal
    ax1.plot(time, signal1, color='tab:blue', lw=2.5, label=labels[0])
    ax1.plot([grad_points1[1], grad_points1[2]], [grad_points1[3], grad_points1[4]], 
             color='black', ls='--', lw=3, alpha=0.7, label=f'{labels[0]} gradient')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel(labels[0])
    ax1.set_ylim(bottom=0)
    
    # Plot second signal on twin axis
    ax2 = ax1.twinx()
    ax2.plot(time, signal2, color='tab:red', ls='--', lw=2, label=labels[1])
    ax2.plot([grad_points2[1], grad_points2[2]], [grad_points2[3], grad_points2[4]], 
             color='black', ls=':', lw=3, alpha=0.7, label=f'{labels[1]} gradient')
    ax2.set_ylabel(labels[1])
    ax2.set_ylim(bottom=0)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    return fig