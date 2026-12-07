"""Audit image inventory and reference endpoints without opening the photographs."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def audit(image_dir):
    ids=(ROOT/"data/collection_ids.txt").read_text().splitlines()
    if len(ids)!=len(set(ids)): raise ValueError("Duplicate inventory IDs")
    with (ROOT/"data/reference_pairs.csv").open(newline="") as stream:
        refs=[(row["id_a"],row["id_b"]) for row in csv.DictReader(stream)]
    if len(refs)!=len(set(tuple(sorted(p)) for p in refs)) or any(a==b for a,b in refs):
        raise ValueError("Invalid reference pairs")
    ext={p.name.removesuffix("_exterior.png") for p in image_dir.glob("*_exterior.png")}
    inner={p.name.removesuffix("_interior.png") for p in image_dir.glob("*_interior.png")}
    paired=ext & inner
    endpoints={s for p in refs for s in p}
    if (ext|inner)-set(ids) or endpoints-paired:
        raise ValueError("Unknown image IDs or missing reference endpoints")
    return dict(inventory=len(ids),paired=len(paired),reference_pairs=len(refs),queries=len(endpoints),
                missing_exterior=sorted(set(ids)-ext),missing_interior=sorted(set(ids)-inner))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-dir",type=Path,required=True)
    print(json.dumps(audit(p.parse_args().image_dir),indent=2))
