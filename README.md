# SherdCluster

SherdCluster groups pottery sherds using exterior and interior photographs. To reproduce the H690 paper result, download the published fused features (307 MB) and run the clustering evaluation against 251 documented refitting pairs. [中文说明](README.zh-CN.md)

| nAUC (0–50,000 trials) | Retained pairs | Potential pairwise trials | Maximum cluster size |
|---:|---:|---:|---:|
| 0.6857 | 180 / 251 | 14,091 | 13 |

## Reproduce the paper result

Tested on Linux with Python 3.10 and an RTX 4090. Weights and features are in a private Hugging Face repository. You need an account with read access from the repository owner. [Model repository](https://huggingface.co/Mwk19990801/SherdCluster)

```bash
git clone https://github.com/WenkMa/SherdCluster.git
cd SherdCluster
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

hf auth login
hf download Mwk19990801/SherdCluster features/paper-fused.npz --local-dir .
grep '  features/paper-fused.npz$' reference/file-sha256.txt | sha256sum -c -
python verify_fused.py --features features/paper-fused.npz --output runs/paper --expect paper
```

The script recomputes all four values and checks them against the table. See `runs/paper/table_row.json` for the result and `runs/paper/reference_pair_outcomes.csv` for individual pairs. Use a fresh output directory on each run.

<a id="from-images"></a>

<details>
<summary>Extract features from photographs or train a new encoder</summary>

Run the following from the repository root. If you already have a flat directory of `*_exterior.png` and `*_interior.png` files, set `IMAGES` to its absolute path. Otherwise, prepare the images once from the [public dataset](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images).

```bash
export IMAGES="$PWD/data/images/flat"
hf download Mwk19990801/SherdCluster_images --repo-type dataset --include 'images/*/*.png' --local-dir data/images/hub
mkdir -p "$IMAGES"
find "$PWD/data/images/hub/images" -type f -name '*.png' -exec ln -s -t "$IMAGES" -- {} +
```

To reproduce the pipeline from photographs with the paper checkpoint:

```bash
hf download Mwk19990801/SherdCluster --include 'weights/*' --local-dir .
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python inventory.py --image-dir "$IMAGES"
python infer.py --image-dir "$IMAGES" --output runs/images/banks
python fuse_features.py --domain runs/images/banks/domain.npz --dino runs/images/banks/dino.npz --output runs/images/fusion
python verify_fused.py --features runs/images/fusion/fused.npz --output runs/images/check --expect paper
```

For a fresh 15-epoch training run, use the same images and downloaded weights:

```bash
python train.py --image-dir "$IMAGES" --output runs/fresh/train
python infer.py --image-dir "$IMAGES" --checkpoint runs/fresh/train/checkpoint_epoch15.pt --output runs/fresh/banks
python fuse_features.py --domain runs/fresh/banks/domain.npz --dino runs/fresh/banks/dino.npz --output runs/fresh/fusion
python verify_fused.py --features runs/fresh/fusion/fused.npz --output runs/fresh/check
```

Fresh training can yield different scores. [Independent retraining results](reference/independent) · [Weight provenance and licenses](notices/WEIGHTS.md)

</details>
