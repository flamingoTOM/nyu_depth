from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "config/experiment.json").read_text())
CACHE = ROOT / "data/processed"

def read_image(path, label=False, size=None):
    """The supplied PNG axes are transposed relative to the upright scene."""
    with Image.open(path) as image:
        image = image.transpose(Image.Transpose.TRANSPOSE)
        if not label:
            image = image.convert("RGB")
        elif image.mode != "L":
            raise ValueError(f"Expected 8-bit grayscale: {path}")
        method = Image.Resampling.NEAREST if label else Image.Resampling.BILINEAR
        return np.array(image.resize(size or (CONFIG["width"], CONFIG["height"]), method))
