import os
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv

load_dotenv()
ARTIFACTS_DIR = os.path.abspath(os.getenv("ARTIFACTS_DIR", "artifacts"))


def build_artifact(grid_dbm, x_min, y_min, cell_size, transmitters, title="Coverage map"):
    """Render a [y, x] dBm grid as a coverage map PNG in meters. Returns the artifact ID.

    x_min, y_min : left and bottom edge of the map, in meters
    cell_size    : (width, height) of one cell, in meters
    transmitters : list of (name, x, y) in meters
    """
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    artifact_id = uuid.uuid4().hex
    path = os.path.join(ARTIFACTS_DIR, f"{artifact_id}.png")

    ny, nx = grid_dbm.shape
    x_max = x_min + nx * cell_size[0]
    y_max = y_min + ny * cell_size[1]

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")                            

    fig, ax = plt.subplots(figsize=(9, 6))
    try:
        im = ax.imshow(
            np.ma.masked_invalid(grid_dbm),              
            origin="lower",                              
            extent=[x_min, x_max, y_min, y_max],         
            cmap=cmap, vmin=-120, vmax=-20,              
            interpolation="nearest",
        )
        fig.colorbar(im, ax=ax).set_label("Signal strength (dBm)")

        for name, x, y in transmitters:
            ax.scatter(x, y, marker="*", s=250, c="white", edgecolors="black", linewidths=1.2, zorder=3)
            ax.annotate(name, (x, y), xytext=(7, 7), textcoords="offset points",
                        color="white", fontsize=9, weight="bold", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6))

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return artifact_id