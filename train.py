"""Train the paper's four-view, shared ResNet-50 starting from ImageNet."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args, overrides = p.parse_known_args()
    config = json.loads((ROOT/"configs/train_resnet50.json").read_text())
    config.update(image_dir=args.image_dir.resolve(), output=args.output.resolve(), device=args.device,
                  imagenet_weights=ROOT/config["imagenet_weights"])
    command = [sys.executable, str(ROOT/"train_byol_global_sides.py")]
    for k,v in config.items():
        command.extend(["--"+k.replace("_","-"),str(v)])
    subprocess.run(command+overrides,check=True)
