import os
def save_plot(fig, filename, folder=".\\plots", dpi=300):
    """
    Save a matplotlib figure to the specified folder with the given filename.
    """
    os.makedirs(folder, exist_ok=True)
    plot_path = os.path.join(folder, filename)
    fig.savefig(plot_path, dpi=dpi, bbox_inches='tight')
    print(f"✅ Plot saved at: {plot_path}")
