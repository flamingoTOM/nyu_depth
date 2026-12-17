"""Supplementary U-Net diagrams and figures computed from the archived experiment."""
import csv
import json
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch
from scripts.make_figures import PIC, OUT, CACHE, COLORS, plt, save, panels
from scripts.report_equations import render
from src.depth_estimation.experiment import network, DEVICE, predict

def architecture():
    widths=[16,32,64,128]
    enc= ["128 × 96","64 × 48","32 × 24","16 × 12"]
    dec=enc[:-1]
    n=len(widths)-1
    fig,ax=plt.subplots(figsize=(13,6))
    ax.set(xlim=(-1,11),ylim=(-0.85,n+0.9)); ax.axis("off")
    def box(x,y,txt,col):
        ax.add_patch(FancyBboxPatch((x-1.38,y-.31),2.76,.62,boxstyle="round,pad=.05",ec=col,fc="white",lw=2))
        ax.text(x,y,txt,ha="center",va="center",fontsize=18)
    def arrow(a,b,col):
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",lw=2.5,color=col,mutation_scale=18))
    for i in range(n):
        y=n-i
        box(1,y,f"{widths[i]} 通道\n{enc[i]}",COLORS[1])
        box(9,y,f"{widths[i]} 通道\n{dec[i]}",COLORS[0])
        arrow((2.45,y),(7.55,y),"#72777A")
        ax.text(5,y+.09,"同尺度拼接",ha="center",va="bottom",fontsize=15,backgroundcolor="white")
        if i<n-1:
            arrow((1,y-.36),(1,y-.64),COLORS[1]);arrow((9,y-.64),(9,y-.36),COLORS[0])
    box(5,0,f"{widths[-1]} 通道\n{enc[-1]}",COLORS[1])
    arrow((1,0.62),(3.52,0.1),COLORS[1]);arrow((6.48,.1),(9,.62),COLORS[0])
    ax.text(1,n+.58,"编码器",ha="center",fontsize=22)
    ax.text(9,n+.58,"解码器",ha="center",fontsize=22)
    save(fig,"depth_unet.png")

def main():
    architecture()
    render(PIC/"equations")
    rows=list(csv.DictReader((CACHE/"manifest.csv").open()))
    truth=np.load(CACHE/"depth.npy",mmap_mode="r")
    rgb=np.load(CACHE/"rgb.npy",mmap_mode="r")
    fig,ax=plt.subplots(figsize=(11,5.7),layout="constrained")
    for split,name,color in zip(["train","val","holdout"],["训练","验证","留出"],[*COLORS,"#527D59"]):
        y=truth[[int(r["index"]) for r in rows if r["split"]==split]]
        counts=np.histogram(y[y>0],bins=[1,33,65,97,129,161,193,225,256])[0]
        x=np.arange(8)
        ax.plot(x,100*counts/counts.sum(),lw=3,c=color,label=name)
        ax.scatter(x,100*counts/counts.sum(),s=60,fc="white",ec="black",lw=2,zorder=3)
    ax.set_xticks(x,["1–32","33–64","65–96","97–128","129–160","161–192","193–224","225–255"],rotation=45)
    ax.set(xlabel="真实标签区间（灰度级）",ylabel="有效像素占比（%）")
    ax.grid(alpha=.5);ax.legend(ncol=3,facecolor="white",edgecolor="none");save(fig,"label_distribution.png")
    best=json.loads((OUT/"selection.json").read_text())
    hist=list(csv.DictReader((OUT/"runs"/f"lr_{best['lr']}"/"history.csv").open()))
    fig,ax=plt.subplots(figsize=(11,5.8),layout="constrained")
    for k,label,color in zip(["train_mae","val_mae"],["训练","验证"],COLORS):
        x=[int(r["epoch"]) for r in hist];y=[float(r[k]) for r in hist]
        ax.plot(x,y,color=color,lw=3,label=label);ax.scatter(x,y,s=60,fc="white",ec="black",lw=2,zorder=3)
    ax.set(xlabel="训练轮次",ylabel="平均绝对误差（灰度级）",xticks=[1,4,7,10,13,16])
    ax.tick_params(axis="x",labelrotation=45);ax.grid(alpha=.5);ax.legend(facecolor="white",edgecolor="none")
    save(fig,"train_val_mae.png")
    j=next(int(r["index"]) for r in rows if r["id"]=="image_1113")
    model=network(); model.load_state_dict(torch.load(OUT/"best.pt",map_location=DEVICE,weights_only=True));model.eval()
    activations=[]
    def capture(_, inputs, output):
        a=output[0].detach().abs().mean(0).cpu().numpy()
        activations.append((255*(a-a.min())/max(float(np.ptp(a)),1e-9)).astype("uint8"))
    hooks=[m.register_forward_hook(capture) for m in [model.encoder[0],model.encoder[-1],model.decoder[-1]]]
    with torch.no_grad():
        predict(model,torch.tensor(rgb[j],device=DEVICE).permute(2,0,1)[None])
    for h in hooks:h.remove()
    panels([[rgb[j],*activations]],["原始输入","首层编码","瓶颈特征","末层解码"],"activations.png")
    bins=json.loads((OUT/"evaluation.json").read_text())["bins"]
    fig,ax=plt.subplots(figsize=(11,5.8),layout="constrained")
    vals=[r["bias"] for r in bins.values()]
    ax.bar(list(bins),vals,color=[COLORS[1] if v>0 else COLORS[0] for v in vals],width=.55)
    ax.set(xlabel="真实标签区间（灰度级）",ylabel="平均偏差（灰度级）")
    ax.axhline(0,color="black",lw=1);ax.grid(axis="y",alpha=.5);ax.tick_params(axis="x",labelrotation=45)
    save(fig,"signed_bias.png")

if __name__=="__main__":main()
