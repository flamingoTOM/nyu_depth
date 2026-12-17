import argparse
import csv
import json
import time
import numpy as np
import torch
from torch import nn
from scripts.train_resnet_unet import depth_loss
from src.depth_estimation.experiment import CACHE, ROOT, DEVICE, OUT, network, evaluate, predict
from src.depth_estimation.data import read_image

NAME = "resnet_unet_256"
FOLDER = OUT / NAME
SIZE = (256,192)

def arrays_256(split):
    with (CACHE/"manifest.csv").open() as file:
        ids = [r["id"] for r in csv.DictReader(file) if r["split"] == split]
    rgb = np.stack([read_image(ROOT/"data/RGB"/f"{i}_color.png", size=SIZE) for i in ids])
    depth = np.stack([read_image(ROOT/"data/Depth"/f"{i}_depth.png", True, SIZE) for i in ids])
    return torch.from_numpy(rgb).permute(0,3,1,2).to(DEVICE), torch.from_numpy(depth)[:,None].to(DEVICE), ids

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--finish",action="store_true",help="Run epochs 9-12 starting from the best of the first eight.")
    finish=parser.parse_args().finish
    torch.manual_seed(43 if finish else 42)
    torch.set_num_threads(8)
    FOLDER.mkdir(exist_ok=True)
    x,y,_ = arrays_256("train")
    vx,vy,_ = arrays_256("val")
    model = network(NAME)
    checkpoint=FOLDER/"best.pt" if finish else OUT/"resnet_unet/best.pt"
    model.load_state_dict(torch.load(checkpoint,map_location=DEVICE,weights_only=True))
    late = model.stages[2:]
    late.requires_grad_(True)
    late_ids = {id(p) for p in late.parameters()}
    decoder = [p for p in model.parameters() if p.requires_grad and id(p) not in late_ids]
    optimizer = torch.optim.AdamW([{"params":late.parameters(),"lr":0.00005},
                                   {"params":decoder,"lr":0.0002}],weight_decay=0.0001)
    epochs=12
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda e:0.1+0.45*(1+np.cos(np.pi*(e+(8 if finish else 0))/epochs)))
    best=float("inf")
    if finish:
        with (FOLDER/"history.csv").open() as f:
            if [int(r["epoch"]) for r in csv.DictReader(f)]!=list(range(1,9)):
                raise ValueError("The second stage requires eight completed epochs.")
        best=json.loads((FOLDER/"selection.json").read_text())["val_rmse"]
    with (FOLDER/"history.csv").open("a" if finish else "w",newline="") as file:
        log=csv.DictWriter(file,fieldnames=["epoch","encoder_lr","decoder_lr","val_mae","val_rmse","seconds"])
        if not finish: log.writeheader()
        for epoch in (range(9,13) if finish else range(1,9)):
            start=time.perf_counter()
            model.train()
            # Keep running statistics stable for small fine-tuning batches.
            for layer in [model.stem,model.stages]:
                for sub in layer.modules():
                    if isinstance(sub,nn.BatchNorm2d): sub.eval()
            for ids in torch.randperm(len(x)).split(16):
                xb,yb=x[ids],y[ids]
                flip=torch.rand(len(ids),1,1,1,device=DEVICE)<0.5
                xb=torch.where(flip,xb.flip([-1]),xb)
                truth=torch.where(flip,yb.flip([-1]),yb).float()/255
                optimizer.zero_grad(set_to_none=True)
                loss=depth_loss(predict(model,xb),truth)
                loss.backward()
                optimizer.step()
            score,_=evaluate(model,vx,vy)
            row=dict(epoch=epoch,encoder_lr=optimizer.param_groups[0]["lr"],decoder_lr=optimizer.param_groups[1]["lr"],
                     val_mae=score["mae"],val_rmse=score["rmse"],seconds=time.perf_counter()-start)
            log.writerow(row);file.flush();print(row,flush=True)
            if score["rmse"]<best:
                best=score["rmse"]
                torch.save(model.state_dict(),FOLDER/"best.pt")
                (FOLDER/"selection.json").write_text(json.dumps(row,indent=2))
            scheduler.step()

if __name__=="__main__":main()
