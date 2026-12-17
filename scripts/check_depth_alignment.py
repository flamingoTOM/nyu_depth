"""Check train-only pairing, geometry and gradient alignment in fixed coordinates."""
import csv
import json
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from src.depth_estimation.data import CACHE, ROOT, read_image

def main():
    folder=ROOT/"outputs/resnet_unet"
    folder.mkdir(exist_ok=True)
    rows=[r for r in csv.DictReader((CACHE/"manifest.csv").open()) if r["split"]=="train"]
    rgb=np.load(CACHE/"rgb.npy",mmap_mode="r")
    depth=np.load(CACHE/"depth.npy",mmap_mode="r")
    extrema=Counter()
    all_edges=[]
    all_boundaries=[]
    for r in rows:
        i=int(r["index"])
        color=ROOT/"data/RGB"/(r["id"]+"_color.png")
        label=ROOT/"data/Depth"/(r["id"]+"_depth.png")
        with Image.open(color) as a,Image.open(label) as d:
            assert a.size==d.size==(480,640)
            extrema[d.getextrema()]+=1
        assert np.array_equal(read_image(label,True),depth[i]) and np.array_equal(read_image(color),rgb[i])
        # Exclude the outer frame and invalid-neighbour transitions.
        z=depth[i].astype(float)
        color=rgb[i].astype(float)
        magnitude=np.sqrt((np.diff(color,axis=0)[:,:-1]**2+np.diff(color,axis=1)[:-1]**2).mean(-1))
        edges=maximum_filter(magnitude>=np.percentile(magnitude[4:-4,4:-4],90),size=3)
        jumps=np.hypot(np.diff(z,axis=0)[:,:-1],np.diff(z,axis=1)[:-1])
        valid=(z[:-1,:-1]>0)&(z[1:,:-1]>0)&(z[:-1,1:]>0)
        strong=(jumps>=max(1,np.percentile(jumps[4:-4,4:-4][valid[4:-4,4:-4]],95)))&valid
        all_edges.append(edges[4:-4,4:-4])
        all_boundaries.append(strong[4:-4,4:-4])
    edges=np.stack(all_edges); boundaries=np.stack(all_boundaries)
    rng=np.random.default_rng(42)
    perm=rng.permutation(len(edges))
    stats=dict(train_pairs_checked=len(rows),raw_both_endpoints=extrema[0,255],
               matched_overlap=float(edges[boundaries].mean()),
               shuffled_overlap=float(edges[perm][boundaries].mean()),
               strongest_depth_edge_pixels=int(boundaries.sum()))
    (folder/"alignment.json").write_text(json.dumps(stats,indent=2));print(stats)

if __name__=="__main__": main()
