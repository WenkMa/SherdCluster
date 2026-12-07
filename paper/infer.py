"""Encode paired photos using the frozen paper checkpoint and DINOv2 ViT-g/14."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backbone_factory import make_encoder
from extract_byol_global_sides import PairedSurfaces

ROOT = Path(__file__).resolve().parent


def encode(args, directory, part, devices):
    from transformers import AutoModel

    device = torch.device(devices[part])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = PairedSurfaces(args.image_dir, 320, require_complete=False, preprocessing="full_global")
    # Keep original inference batch boundaries when spreading batches across GPUs.
    n_batches = math.ceil(len(dataset) / 16)
    first = (n_batches * part // len(devices)) * 16
    last = (n_batches * (part + 1) // len(devices)) * 16
    dataset.ids = dataset.ids[first:last]
    if not dataset.ids:
        raise ValueError("Too few input pairs for this number of devices")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    encoder = make_encoder("resnet50")
    state = {k.removeprefix("online_encoder."): v for k,v in checkpoint["model_state_dict"].items()
             if k.startswith("online_encoder.")}
    encoder.load_state_dict(state, strict=True)
    encoder.to(device).eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dino = AutoModel.from_pretrained(str(args.dino), local_files_only=True, dtype=dtype)
    if (dino.config.hidden_size, dino.config.num_hidden_layers) != (1536,40):
        raise ValueError("Expected DINOv2 ViT-g/14")
    dino.to(device).eval()
    loader = DataLoader(dataset, batch_size=16, num_workers=args.workers,
                        shuffle=False, pin_memory=device.type=="cuda")
    arrays = {name: np.lib.format.open_memmap(directory/f"{name}_{part}.npy", mode="w+",
              dtype=np.float32, shape=(len(dataset),2,dim)) for name,dim in [("domain",2048),("dino",1536)]}
    seen = 0
    with torch.inference_mode():
        for images, ids in loader:
            flat = images.flatten(0,1).to(device, non_blocking=True)
            x = F.normalize(encoder(flat),dim=1)
            cls_batches = []
            for batch in flat.split(16):
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type=="cuda"):
                    cls = dino(pixel_values=batch).last_hidden_state[:,0]
                cls_batches.append(F.normalize(cls.float(),dim=1))
            for name,matrix in [("domain",x),("dino",torch.cat(cls_batches))]:
                arrays[name][seen:seen+len(ids)] = matrix.reshape(len(ids),2,-1).cpu().numpy()
            assert list(ids)==dataset.ids[seen:seen+len(ids)]
            seen += len(ids)
            if seen%512==0 or seen==len(dataset):
                print(f"{device}: {seen}/{len(dataset)} paired specimens", flush=True)
    assert seen==len(dataset)
    np.save(directory/f"ids_{part}.npy", np.asarray(dataset.ids))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,default=ROOT/"weights/resnet50_epoch15.pt")
    parser.add_argument("--dino",type=Path,default=ROOT/"weights/dinov2_giant")
    parser.add_argument("--devices",default="cuda:0",help="Comma-separated devices")
    parser.add_argument("--workers",type=int,default=4,help="Image loader workers per device")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--part",type=int,help=argparse.SUPPRESS)
    parser.add_argument("--temporary",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    devices=args.devices.split(",")
    if args.part is not None:
        encode(args,args.temporary,args.part,devices)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        directory=Path(tmp)
        jobs=[]
        try:
            for part in range(len(devices)):
                jobs.append(subprocess.Popen([sys.executable,__file__,*sys.argv[1:],
                                             "--part",str(part),"--temporary",tmp]))
            for job in jobs:
                if job.wait(): raise RuntimeError("Feature extraction failed")
        finally:
            for job in jobs:
                if job.poll() is None: job.terminate()
            for job in jobs: job.wait()
        ids=np.concatenate([np.load(directory/f"ids_{p}.npy") for p in range(len(devices))])
        if list(ids)!=sorted(set(ids)): raise ValueError("Invalid IDs in merged gallery")
        for name in ["domain","dino"]:
            x=np.concatenate([np.load(directory/f"{name}_{p}.npy",mmap_mode="r") for p in range(len(devices))])
            if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=2),1,atol=1e-5):
                raise ValueError(f"Invalid features for {name}")
            if name=="domain":
                for s,side in enumerate(["exterior","interior"]):
                    np.savez(args.output/f"{side}.npz",sample_ids=ids,features=x[:,s])
            dual=x.reshape(len(ids),-1)
            if name=="dino":
                dual=dual/np.linalg.norm(dual,axis=1,keepdims=True)
            np.savez(args.output/f"{name}.npz",sample_ids=ids,features=dual)
    (args.output/"inference.json").write_text(json.dumps(dict(paired=len(ids), devices=devices,
        image_dir=str(args.image_dir.resolve()),checkpoint=str(args.checkpoint.resolve()),dino=str(args.dino.resolve())),indent=2))

if __name__=="__main__":
    main()
