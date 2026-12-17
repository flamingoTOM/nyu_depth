import csv
import json
from pathlib import Path
import tempfile
from fontTools.ttLib import TTCollection
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from src.depth_estimation.data import CACHE, CONFIG, ROOT

PIC = ROOT / "pic"
OUT = ROOT / "outputs"
COLORS = ["#8D2F25", "#3E608D"]
for font in (font_manager.findSystemFonts()):
    if "Times" in font or "SerifCJK-Regular" in font:
        font_manager.fontManager.addfont(font)
known = {font.name for font in font_manager.fontManager.ttflist}
# Matplotlib indexes only the first face of many TTC collections.
collection = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
if not known.intersection({"SimSun", "宋体", "Noto Serif CJK SC"}) and collection.exists():
    for face in TTCollection(collection, lazy=True).fonts:
        if face["name"].getDebugName(1) == "Noto Serif CJK SC":
            with tempfile.NamedTemporaryFile(suffix=".otf", delete=False) as tmp:
                face.save(tmp.name)
                font_manager.fontManager.addfont(tmp.name)
            known.add("Noto Serif CJK SC")
            break
chinese = next((f for f in ["SimSun","宋体","Noto Serif CJK SC","Noto Serif CJK JP"] if f in known), "serif")
plt.rcParams.update({"font.family":["Times New Roman", chinese], "font.size":28,
                     "axes.unicode_minus":False, "legend.fontsize":25})

def save(fig, name):
    fig.savefig(PIC / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def panels(rows, captions, name):
    fig, axes = plt.subplots(len(rows),len(captions),figsize=(4*len(captions),3.55*len(rows)),
                             squeeze=False, constrained_layout=True)
    for r, row in enumerate(rows):
        for c, (axis, a) in enumerate(zip(axes[r],row)):
            axis.imshow(a, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for side in axis.spines.values():
                side.set_visible(False)
            if r == len(rows)-1:
                axis.set_xlabel(captions[c])
    save(fig, name)

def main():
    PIC.mkdir(exist_ok=True)
    with (CACHE/"manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    rgb = np.load(CACHE/"rgb.npy", mmap_mode="r")
    truth = np.load(CACHE/"depth.npy", mmap_mode="r")
    idx = next(int(r["index"]) for r in rows if r["split"]=="train")
    panels([[rgb[idx],truth[idx], np.where(truth[idx]>0,255,0),rgb[idx,:,::-1]]],
           ["输入图像","深度标签","有效掩膜","同步翻转示例"],"preprocessing.png")
    fig, ax = plt.subplots(figsize=(11,6),layout="constrained")
    for i,lr in enumerate(CONFIG["learning_rates"]):
        with (OUT/"runs"/f"lr_{lr}"/"history.csv").open() as f:
            log=list(csv.DictReader(f))
        x = [int(r["epoch"]) for r in log]
        y = [float(r["val_rmse"]) for r in log]
        ax.plot(x,y,lw=3,color=COLORS[i],label=f"学习率 {lr:g}")
        ax.scatter(x,y,s=60,facecolor="white",edgecolor="black",linewidth=2,zorder=3)
    ax.set(xlabel="训练轮次",ylabel="验证集均方根误差（灰度级）")
    ax.set_xticks([1, 4, 7, 10, 13, 16])
    ax.grid(ls="-",alpha=.5)
    ax.tick_params(axis="x",labelrotation=45,labelsize=28)
    ax.tick_params(axis="y",labelsize=28)
    ax.legend(facecolor="white",edgecolor="none",framealpha=1)
    save(fig,"validation.png")
    best = json.loads((OUT/"selection.json").read_text())
    folder = OUT/"runs"/f"lr_{best['lr']}"
    first = next(int(r["index"]) for r in rows if r["split"]=="val")
    steps = [1,4,CONFIG["epochs"]]
    panels([[truth[first], *[np.load(folder/f"val_first_epoch_{i}.npy") for i in steps]]],
           ["真实标签", *[f"第 {i} 轮" for i in steps]], "intermediate.png")
    hold=[r for r in rows if r["split"]=="holdout"]
    preds=np.load(OUT/"holdout_predictions.npy",mmap_mode="r")
    with (OUT/"per_image.csv").open() as f:
        per=list(csv.DictReader(f))
    ordered=np.argsort([float(r["mae"]) for r in per])
    cases=[]
    for k in [ordered[0],ordered[len(ordered)//2],ordered[-1]]:
        j=int(hold[k]["index"])
        error=np.where(truth[j]>0,abs(truth[j]-preds[k]),0)
        cases.append([rgb[j],truth[j],preds[k],error])
    panels(cases,["彩色输入","真实标签","网络预测","绝对误差"],"holdout.png")
    path=sorted((ROOT/"test/RGB").glob("*.png"))[0]
    with Image.open(path) as im, Image.open(OUT/"predictions"/path.name.replace("_color","_depth")) as dp:
        panels([[np.asarray(im).transpose(1,0,2),np.asarray(dp).T]],["测试输入","深度预测"],"test.png")

if __name__ == "__main__":
    main()
