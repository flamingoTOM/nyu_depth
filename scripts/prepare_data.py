import csv
import json
import time
import numpy as np
from src.depth_estimation.data import CACHE, CONFIG, ROOT, read_image

def main():
    start = time.perf_counter()
    pairs = sorted((ROOT / "data/RGB").glob("*_color.png"))
    labels = sorted((ROOT / "data/Depth").glob("*_depth.png"))
    names = [path.stem.removesuffix("_color") for path in pairs]
    assert names == [path.stem.removesuffix("_depth") for path in labels]
    blocks = np.array([int(name.split("_")[1]) // CONFIG["block_size"] for name in names])
    order = np.random.default_rng(CONFIG["seed"]).permutation(np.unique(blocks))
    n = max(1, round(len(order) * 0.13))
    split = np.select([np.isin(blocks, order[:n]), np.isin(blocks, order[n:2*n])],
                      ["holdout", "val"], default="train")
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "manifest.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "id", "block", "split"])
        writer.writerows(zip(range(len(names)), names, blocks, split))
    for key, paths in [("rgb", pairs), ("depth", labels)]:
        np.save(CACHE / f"{key}.npy", np.stack([read_image(p, key == "depth") for p in paths]))
    depth = np.load(CACHE / "depth.npy", mmap_mode="r")
    stats = {}
    for name in ["train", "val", "holdout"]:
        subset = depth[split == name]
        stats[name] = dict(images=len(subset), blocks=len(set(blocks[split == name])),
                           valid=int((subset > 0).sum()), total=subset.size,
                           mean=float(subset[subset > 0].mean()))
    stats["seconds"] = time.perf_counter() - start
    (CACHE / "statistics.json").write_text(json.dumps(stats, indent=2))
    print(stats)

if __name__ == "__main__":
    main()
