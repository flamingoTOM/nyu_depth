import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from src.depth_estimation.experiment import ROOT, DEVICE, OUT, network, predict, run_folder
from src.depth_estimation.data import CONFIG, read_image

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Predict supplied NYU PNGs or upright RGB photographs.")
    parser.add_argument("source", nargs="?", type=Path, default=ROOT/"test/RGB")
    parser.add_argument("--upright", action="store_true", help="Input is a normal upright photograph.")
    parser.add_argument("--model", choices=["unet", "resnet_unet","resnet_unet_256"], default="unet")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.source.glob("*.png")) if args.source.is_dir() else [args.source]
    if not paths:
        parser.error("No PNG inputs in directory")
    torch.set_num_threads(4)
    folder = run_folder(args.model)
    if args.output is None:
        args.output = folder / "predictions"
    model = network(args.model)
    model.load_state_dict(torch.load(folder/"best.pt", weights_only=True, map_location=DEVICE))
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    input_size=(256,192) if args.model=="resnet_unet_256" else (CONFIG["width"],CONFIG["height"])
    for path in paths:
        with Image.open(path) as im:
            size = im.size
            if args.upright:
                rgb = np.array(im.convert("RGB").resize(input_size, Image.Resampling.BILINEAR))
            else:
                rgb = read_image(path, size=input_size)
        x = torch.from_numpy(rgb).permute(2,0,1)[None].to(DEVICE)
        depth = predict(model, x)[0,0].mul(255).round().byte().cpu().numpy()
        im = Image.fromarray(depth)
        if not args.upright:
            im = im.transpose(Image.Transpose.TRANSPOSE)
        im.resize(size, Image.Resampling.BILINEAR).save(args.output / (path.stem.removesuffix("_color")+"_depth.png"))
    print(f"Saved {len(paths)} images to {args.output}")

if __name__ == "__main__":
    main()
