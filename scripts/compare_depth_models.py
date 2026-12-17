import csv
import json
import numpy as np
from scripts.make_figures import CACHE, OUT, panels

def main():
    folder=OUT/"resnet_unet"
    rows=[r for r in csv.DictReader((CACHE/"manifest.csv").open()) if r["split"]=="holdout"]
    cache_rgb=np.load(CACHE/"rgb.npy",mmap_mode="r")
    cache_y=np.load(CACHE/"depth.npy",mmap_mode="r")
    prior=np.load(OUT/"holdout_predictions.npy",mmap_mode="r")
    updated=np.load(folder/"holdout_predictions.npy",mmap_mode="r")
    old=list(csv.DictReader((OUT/"per_image.csv").open()))
    new=list(csv.DictReader((folder/"per_image.csv").open()))
    assert [r["id"] for r in rows]==[r["id"] for r in old]==[r["id"] for r in new]
    gain=np.array([float(a["mae"])-float(b["mae"]) for a,b in zip(old,new)])
    ordered=np.argsort([float(r["mae"]) for r in old])
    series=[]; cases=[]
    for k in ordered[[0,len(rows)//2,-1]]:
        j=int(rows[k]["index"]); y=cache_y[j]
        series.append([cache_rgb[j], y,prior[k],updated[k],
                       np.where(y>0,abs(prior[k]-y),0),np.where(y>0,abs(updated[k]-y),0)])
        cases.append(dict(id=rows[k]["id"],before=float(old[k]["mae"]),after=float(new[k]["mae"])))
    panels(series,["输入照片","真实标签","原预测","新预测","原误差","新误差"],"comparison.png")
    result=dict(improved=int((gain>0).sum()),total=len(rows),cases=cases)
    (folder/"comparison.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__=="__main__":main()
