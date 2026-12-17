"""Compare fixed checkpoints at two common grids; the primary grid is 256 x 192."""
import csv
import json
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from scripts.finetune_depth import FOLDER, NAME, SIZE, arrays_256
from scripts.make_figures import panels, plt, save, COLORS
from src.depth_estimation.experiment import DEVICE, OUT, arrays, evaluate, metrics, network

def resize(values,size):
    return F.interpolate(torch.from_numpy(values)[:,None],size=size[::-1],mode="bilinear",
                         align_corners=False)[:,0].numpy()

def summary(pred,y):
    return {"overall":metrics(pred,y),"high":metrics(pred,y,y>=193)}

def main():
    torch.set_num_threads(6)
    model=network(NAME)
    model.load_state_dict(torch.load(FOLDER/"best.pt",map_location=DEVICE,weights_only=True))
    x,t,ids=arrays_256("holdout")
    y=t.cpu().numpy()[:,0]
    _,new=evaluate(model,x,t)
    np.save(FOLDER/"holdout_predictions.npy",new)
    old_dir=OUT/"resnet_unet"
    with (old_dir/"per_image.csv").open() as f:
        assert ids==[r["id"] for r in csv.DictReader(f)]
    old=np.load(old_dir/"holdout_predictions.npy")
    _,small_truth,small_ids=arrays("holdout")
    assert ids==small_ids
    small_y=small_truth.cpu().numpy()[:,0]
    large_old=resize(old,SIZE)
    result={"grid256":{"old":summary(large_old,y),"new":summary(new,y)},
            "grid128":{"old":summary(old,small_y),"new":summary(resize(new,(128,96)),small_y)}}
    side_by_side=[]
    for name,a,b,c in zip(ids,large_old,new,y):
        side_by_side.append(dict(id=name,old_mae=metrics(a,c)["mae"],new_mae=metrics(b,c)["mae"]))
    with (FOLDER/"per_image.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(side_by_side[0]));w.writeheader();w.writerows(side_by_side)
    frozen=torch.load(old_dir/"best.pt",map_location="cpu",weights_only=True)
    current=model.state_dict()
    delta={}
    for key,prefixes in {"frozen":("stem.","stages.0.","stages.1."),
                         "layer3":("stages.2.",),"layer4":("stages.3.",)}.items():
        delta[key]=max(float((current[name].detach().cpu()-frozen[name]).abs().max())
                       for name,p in model.named_parameters() if name.startswith(prefixes))
    assert delta["frozen"]==0 and min(delta["layer3"],delta["layer4"])>0, delta
    result["encoder_max_parameter_change"]=delta
    result["images_improved"]=sum(r["old_mae"]>r["new_mae"] for r in side_by_side)
    k=ids.index("image_1113")
    yy,xx=np.indices(y[k].shape)
    span=(yy>=32)&(yy<85)
    core=span&(xx>=68)&(xx<81)&(y[k]>0)&(y[k]<=64)
    flank=span&(((xx>=58)&(xx<67))|((xx>=84)&(xx<93)))&(y[k]>0)
    boundary=(span[:,:-1]&(xx[:,:-1]>=64)&(xx[:,:-1]<84)&
              (y[k,:,:-1]>0)&(y[k,:,1:]>0)&(abs(np.diff(y[k].astype(float),axis=1))>=32))
    def contrast(a):
        return float(a[flank].mean()-a[core].mean())
    def gradient_error(a):
        g=np.diff(a.astype(float),axis=1)-np.diff(y[k].astype(float),axis=1)
        return float(abs(g[boundary]).mean())
    result["post"]={"id":ids[k],"core_pixels":int(core.sum()),"boundary_pairs":int(boundary.sum()),
                    "truth_contrast":contrast(y[k])}
    for label,a in [("old",large_old[k]),("new",new[k])]:
        result["post"][label]=dict(core_mae=metrics(a,y[k],core)["mae"],contrast=contrast(a),
                                   boundary_gradient_mae=gradient_error(a),image_mae=metrics(a,y[k])["mae"])
    crops=[]
    for name in ("image_1113","image_0838","image_0856"):
        i=ids.index(name)
        crops.append([x[i].permute(1,2,0).cpu().numpy(),y[i],large_old[i],new[i],
                      np.where(y[i]>0,np.abs(new[i]-y[i]),0)])
    panels(crops,["输入照片","真实标签","冻结编码器","高分辨率微调","新预测误差"],"hires_cases.png")
    # Pick by true high-gray coverage within the three fixed examples.
    fixed=[ids.index(name) for name in ("image_1113","image_0838","image_0856")]
    high_idx=max(fixed,key=lambda j:int((y[j]>=193).sum()))
    mask=y[high_idx]>=193
    result["high_example"]={"id":ids[high_idx],"pixels":int(mask.sum()),
                           "old_mae":metrics(large_old[high_idx],y[high_idx],mask)["mae"],
                           "new_mae":metrics(new[high_idx],y[high_idx],mask)["mae"]}
    panels([[y[high_idx],mask.astype("uint8")*255,
             np.where(mask,abs(large_old[high_idx]-y[high_idx]),0),
             np.where(mask,abs(new[high_idx]-y[high_idx]),0)]],
           ["真实标签","高灰度掩膜","原绝对误差","新绝对误差"],"hires_high.png")
    region=np.s_[8:98,46:104]
    img=Image.fromarray(x[k].permute(1,2,0).cpu().numpy()[region])
    draw=ImageDraw.Draw(img)
    draw.rectangle((68-46,32-8,80-46,84-8),outline="#ff9800",width=1)
    panels([[np.asarray(img),y[k][region],large_old[k][region],new[k][region]]],
           ["柱身取样区","真实标签","冻结编码器","高分辨率微调"],"hires_post.png")
    fig,ax=plt.subplots(figsize=(10.5,5.4),layout="constrained")
    xs=np.arange(54,95)
    for field,label,color in [(y[k],"真实标签","#527D59"),(large_old[k],"冻结编码器",COLORS[1]),(new[k],"高分辨率微调",COLORS[0])]:
        ax.plot(xs,field[55,xs],lw=3,color=color,label=label)
        ax.scatter(xs[::4],field[55,xs[::4]],s=60,facecolor="white",edgecolor="black",linewidth=2,zorder=3)
    ax.grid(alpha=.5);ax.tick_params(axis="x",labelrotation=45)
    ax.set(xlabel="水平像素坐标",ylabel="深度灰度级",ylim=(0,260))
    ax.legend(facecolor="white",edgecolor="none",fontsize=22,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.25))
    save(fig,"hires_profile.png")
    (FOLDER/"comparison.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
