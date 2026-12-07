# SherdCluster

[中文说明](README.zh-CN.md)

Reproduce the selected fused clustering partition and its retention–trials curve on H690.

| Epoch-15 encoder | nAUC | Retained reference pairs (of 251) | Potential pairwise trials | Maximum cluster size |
|---|---:|---:|---:|---:|
| Paper | 0.6857 | 180 | 14,091 | 13 |
| Independent retraining | 0.6885 | 184 | 14,959 | 12 |

The last three columns describe the partition at k = 3, η = 0.60 and ρ = 0.55. nAUC integrates the best observed retention within each trial limit over 0–50,000 trials using 42 fused configurations. The 251 reference pairs involve 485 distinct query sherds. The partition covers 17,609 inventory IDs, including 29 singletons without complete exterior/interior photographs. The feature gallery contains 17,580 specimens.

## Rebuild both rows from the supplied descriptors

Run the commands below on Linux, starting at the GitHub repository root. The tested environment uses Python 3.10, PyTorch 2.5.0 with CUDA 12.4 and an RTX 4090. Use a new output directory for each run. The model repository is private. Sign in with `hf auth login` using an account with read access before downloading its files. The feature-only route downloads the two fused feature files and needs roughly 3 GiB of free working space.

```bash
python -m pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
hf download Mwk19990801/SherdCluster --repo-type model --include 'features/*.npz' --local-dir .
grep '  features/' reference/file-sha256.txt | sha256sum -c -
python verify_fused.py --features features/paper-fused.npz --output runs/paper --expect paper
python verify_fused.py --features features/independent-fused.npz --output runs/independent --expect independent
```

Each run rebuilds the reciprocal graph, merges the clusters, verifies all 251 pairs and recomputes nAUC from the parameter grid. Outputs include `table_row.json`, `reference_pair_outcomes.csv`, `clusters/assignments.csv` and `budget/configurations.csv`. The optional `--expect` argument checks the published values after computation.

## From photographs and model weights

The two Hub repositories serve different inputs. The [model repository](https://huggingface.co/Mwk19990801/SherdCluster) hosts the weights, PCA and fused feature files. The [image dataset](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images) hosts the specimen photographs. The model files use the directory layout expected by the code.

If you already have a flat directory of original PNGs, set `IMAGES` to its absolute path. Otherwise, download the dataset and expose the existing files in a flat directory. The following Linux commands create symbolic links and retain the downloaded files in their specimen-prefix directories. Use a new flat directory on first setup.

```bash
DATASET_ROOT="$PWD/data/images/hub"
export IMAGES="$PWD/data/images/flat"
hf download Mwk19990801/SherdCluster_images --repo-type dataset --include 'images/*/*.png' --local-dir "$DATASET_ROOT"
mkdir -p "$IMAGES"
find "$DATASET_ROOT/images" -type f -name '*.png' -exec ln -s -t "$IMAGES" -- {} +
```

Download the weights directly into the repository root. DINOv2 is distributed as one `model.safetensors` file.

```bash
hf download Mwk19990801/SherdCluster --repo-type model --include 'weights/*' --local-dir .
grep '  weights/' reference/file-sha256.txt | sha256sum -c -

export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python inventory.py --image-dir "$IMAGES"
python infer.py --image-dir "$IMAGES" --output runs/from-images/banks --devices cuda:0
python fuse_features.py --domain runs/from-images/banks/domain.npz --dino runs/from-images/banks/dino.npz --output runs/from-images/fusion
python verify_fused.py --features runs/from-images/fusion/fused.npz --output runs/from-images/check --expect paper
python evaluate.py --features runs/from-images/fusion/fused.npz --pairs data/reference_pairs.csv --output runs/from-images/retrieval --device cuda:0
```

Inference defaults to the paper ResNet-50 checkpoint. To reproduce the independent run, pass `--checkpoint weights/independent/resnet50_epoch15.pt` to `infer.py`, use fresh output paths and select `--expect independent`. Both variants share the frozen DINOv2 ViT-g/14 model. Fusion fits a 256-dimensional PCA on the H690 DINOv2 gallery and uses weight 0.225 for the whitened component. The saved PCA is also included for projecting new specimens.

## Train a new encoder

```bash
python train.py --image-dir "$IMAGES" --device cuda:0 --output runs/fresh/train
python infer.py --image-dir "$IMAGES" --checkpoint runs/fresh/train/checkpoint_epoch15.pt --output runs/fresh/banks --devices cuda:0
python fuse_features.py --domain runs/fresh/banks/domain.npz --dino runs/fresh/banks/dino.npz --output runs/fresh/fusion
python verify_fused.py --features runs/fresh/fusion/fused.npz --output runs/fresh/check
```

Training starts from the supplied ImageNet V2 weights, uses seed 42, FP32 and batch size 16, and stops after 15 epochs of a 100-epoch cosine schedule. A new run can yield different weights and scores. The two published ResNet-50 files contain the online encoder parameters and batch-normalization buffers for inference. Training produces full checkpoints in the chosen output directory. The DINOv2 origin and third-party notices are recorded in [weight provenance](notices/WEIGHTS.md).

## 中文速查

论文结果对应 `features/paper-fused.npz` 和 `weights/resnet50_epoch15.pt`。独立重训结果对应 `features/independent-fused.npz` 和 `weights/independent/resnet50_epoch15.pt`。仅核对表中四个数时，只需从 Hugging Face 模型仓库下载两份融合特征，并执行第一组命令。从原图提取特征时，通过 `IMAGES` 指定本地路径，或使用上面已有图像数据集的下载命令。

The checked outputs for both checkpoints are available in [reference/paper](reference/paper) and [reference/independent](reference/independent). Each directory contains the 251 individual retention decisions and the evaluated fused clustering configurations.
