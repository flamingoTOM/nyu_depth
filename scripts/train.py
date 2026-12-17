import csv
import json
import time
import numpy as np
import torch
from src.depth_estimation.experiment import CONFIG, DEVICE, OUT, arrays, evaluate, network, predict

def main():
    torch.set_num_threads(6)
    train_x, train_y, _ = arrays("train")
    val_x, val_y, _ = arrays("val")
    runs = OUT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    best = {"rmse": float("inf")}
    for lr in CONFIG["learning_rates"]:
        torch.manual_seed(CONFIG["seed"])
        model = network()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CONFIG["weight_decay"])
        folder = runs / f"lr_{lr}"
        folder.mkdir(exist_ok=True)
        with (folder / "history.csv").open("w", newline="") as file:
            log = csv.DictWriter(file, fieldnames=["epoch","train_mae","val_mae","val_rmse","seconds"])
            log.writeheader()
            for epoch in range(1, CONFIG["epochs"] + 1):
                start = time.perf_counter()
                model.train()
                error_sum = torch.zeros((), device=DEVICE)
                count = torch.zeros((), device=DEVICE)
                order = torch.randperm(len(train_x), device=DEVICE)
                for ids in order.split(CONFIG["batch_size"]):
                    x, y = train_x[ids], train_y[ids]
                    flip = torch.rand(len(ids),1,1,1, device=DEVICE) < 0.5
                    x = torch.where(flip, x.flip((-1,)), x)
                    y = torch.where(flip, y.flip((-1,)), y)
                    mask = y > 0
                    pred = predict(model, x)
                    loss_sum = ((pred - y.float() / 255).abs() * mask).sum()
                    pixels = mask.sum()
                    optimizer.zero_grad(set_to_none=True)
                    (loss_sum / pixels.clamp_min(1)).backward()
                    optimizer.step()
                    error_sum += loss_sum.detach()
                    count += pixels
                stats, val_pred = evaluate(model, val_x, val_y)
                if epoch in (1, 4, CONFIG["epochs"]):
                    np.save(folder / f"val_first_epoch_{epoch}.npy", val_pred[0])
                row = dict(epoch=epoch, train_mae=(255*error_sum/count).item(),
                           val_mae=stats["mae"], val_rmse=stats["rmse"], seconds=time.perf_counter()-start)
                log.writerow(row)
                file.flush()
                print(lr, row, flush=True)
                if stats["rmse"] < best["rmse"]:
                    best = dict(rmse=stats["rmse"], lr=lr, epoch=epoch, device=str(DEVICE),
                                hardware=torch.cuda.get_device_name() if DEVICE.type=="cuda" else "CPU",
                                parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__))
                    torch.save(model.state_dict(), OUT / "best.pt")
                    (OUT / "selection.json").write_text(json.dumps(best, indent=2))

if __name__ == "__main__":
    main()
