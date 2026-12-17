import csv
import numpy as np
import torch
from .data import CACHE, CONFIG, ROOT
from .model import UNet

OUT = ROOT / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def arrays(split):
    with (CACHE / "manifest.csv").open() as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    indices = [int(row["index"]) for row in rows]
    x = torch.from_numpy(np.load(CACHE / "rgb.npy", mmap_mode="r")[indices]).permute(0,3,1,2)
    y = torch.from_numpy(np.load(CACHE / "depth.npy", mmap_mode="r")[indices]).unsqueeze(1)
    return x.to(DEVICE), y.to(DEVICE), [row["id"] for row in rows]

def network(name="unet"):
    if name in ("resnet_unet", "resnet_unet_256"):
        from .resnet_unet import ResNetUNet
        model = ResNetUNet()
    elif name == "unet":
        model = UNet(CONFIG["channels"])
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.to(DEVICE, memory_format=torch.channels_last)

def run_folder(name):
    return OUT if name == "unet" else OUT / name

def predict(model, x):
    return model(x.float().div(255).contiguous(memory_format=torch.channels_last))

@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    results = []
    for xb in x.split(CONFIG["batch_size"]):
        results.append(predict(model, xb).cpu().numpy()[:, 0] * 255)
    pred = np.concatenate(results)
    truth = y.cpu().numpy()[:, 0]
    return metrics(pred, truth), pred

def metrics(pred, truth, mask=None):
    valid = truth > 0 if mask is None else (truth > 0) & mask
    error = (pred - truth.astype(np.float32))[valid].astype(np.float64)
    return dict(pixels=int(valid.sum()), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error ** 2))), bias=float(error.mean()))
