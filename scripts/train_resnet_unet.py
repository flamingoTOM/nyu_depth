import csv
import json
import torch
from src.depth_estimation.experiment import DEVICE, OUT, arrays, evaluate
from src.depth_estimation.resnet_unet import ResNetUNet

FOLDER=OUT/"resnet_unet"

@torch.no_grad()
def feature_cache(model,x):
    model.eval()
    channels = [[] for _ in range(5)]
    for batch in x.split(32):
        for group,f in zip(channels,model.encode(batch.float()/255)):
            group.append(f.half().cpu())
    return [torch.cat(group) for group in channels]

def depth_loss(pred,truth):
    mask=truth>0
    diff=pred-truth
    loss=((diff.square()+0.12*diff.abs())*mask).sum()/mask.sum()
    for axis in (-1,-2):
        gd=torch.diff(diff,dim=axis)
        valid=mask.narrow(axis,1,mask.shape[axis]-1)&mask.narrow(axis,0,mask.shape[axis]-1)
        loss=loss+0.09*(gd.abs()*valid).sum()/valid.sum().clamp_min(1)
    return loss

def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)
    x,y,_=arrays("train")
    vx,vy,_=arrays("val")
    model=ResNetUNet(pretrained=True).to(DEVICE,memory_format=torch.channels_last)
    # Caching changes neither frozen batch-normalisation statistics nor geometry.
    features=feature_cache(model,torch.cat([x,x.flip([-1])]))
    labels=torch.cat([y,y.flip([-1])])
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=0.00075,weight_decay=0.0001)
    epochs=20
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=0.000075)
    FOLDER.mkdir(exist_ok=True)
    best=float("inf")
    with (FOLDER/"history.csv").open("w",newline="") as file:
        log=csv.DictWriter(file,fieldnames=["epoch","lr","val_mae","val_rmse"])
        log.writeheader()
        for epoch in range(1,epochs+1):
            model.train()
            model.stem.eval()
            model.stages.eval()
            ids=torch.randperm(len(x))+torch.randint(0,2,(len(x),))*len(x)
            for group in ids.split(24):
                skip=[f[group].to(DEVICE,dtype=torch.float32) for f in features]
                truth=labels[group].float()/255
                pred=model.decode(skip,truth.shape[-2:])
                loss=depth_loss(pred,truth)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            stats,_=evaluate(model,vx,vy)
            row=dict(epoch=epoch,lr=opt.param_groups[0]["lr"],val_mae=stats["mae"],val_rmse=stats["rmse"])
            log.writerow(row); file.flush(); print(row,flush=True)
            if stats["rmse"]<best:
                best=stats["rmse"]
                torch.save(model.state_dict(),FOLDER/"best.pt")
                (FOLDER/"selection.json").write_text(json.dumps(row,indent=2))
            schedule.step()

if __name__=="__main__":main()
