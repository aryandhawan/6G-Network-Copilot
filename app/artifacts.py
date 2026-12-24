import os
import uuid

import matplotlib
matplotlib.use("Agg")                      # no display needed on a server; must come before pyplot
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from dotenv import load_dotenv

load_dotenv()

ARTIFACTS_DIR = os.path.abspath(os.getenv("ARTIFACTS_DIR", "artifacts"))  


def build_artifact(grid_dbm: np.ndarray) -> str:
    """Render a 2-D dBm grid as a heatmap PNG and return its artifact ID."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)          
    artifact_id = uuid.uuid4().hex                     
    path = os.path.join(ARTIFACTS_DIR, f"{artifact_id}.png")

    fig, ax = plt.subplots(figsize=(8, 6))             
    try:
        sns.heatmap(
            grid_dbm, ax=ax, cmap="viridis", cbar=True,
            mask=~np.isfinite(grid_dbm),               
            vmin=-120, vmax=-30,                       
        )
        ax.set_facecolor("lightgray")                  
        ax.invert_yaxis()                              
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)                                 

    return artifact_id