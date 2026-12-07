# SherdCluster paper release

Reproduce the selected fused clustering partition and its retention–trials curve on H690.

| Epoch-15 encoder | nAUC | Retained reference pairs (of 251) | Potential pairwise trials | Maximum cluster size |
|---|---:|---:|---:|---:|
| Paper | 0.6857 | 180 | 14,091 | 13 |
| Independent retraining | 0.6885 | 184 | 14,959 | 12 |

The last three columns describe the partition at k = 3, η = 0.60 and ρ = 0.55. nAUC integrates the best observed retention within each trial limit over 0–50,000 trials using 42 fused configurations. The 251 reference pairs involve 485 distinct query sherds. The partition covers 17,609 inventory IDs, including 29 singletons without complete exterior/interior photographs. The feature gallery contains 17,580 specimens.

## Rebuild both rows from the supplied descriptors

Run the commands below **from the paper directory** on Linux. The tested environment uses Python 3.10, PyTorch 2.5.0 with CUDA 12.4 and an RTX 4090. Use a new output directory for each run. The feature-only route requires the feature archive and roughly 3 GiB of free working space.

```bash
cd paper
python -m pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
mkdir -p assets
gh release download h690-fused-v1 -R WenkMa/SherdCluster -p h690-fused-features.tar -D assets
(cd assets && grep ' h690-fused-features.tar$' ../reference/asset-sha256.txt | sha256sum -c -)
tar -xf assets/h690-fused-features.tar
python verify_fused.py --features features/paper-fused.npz --output runs/paper --expect paper
python verify_fused.py --features features/independent-fused.npz --output runs/independent --expect independent
```

Each run rebuilds the reciprocal graph, merges the clusters, verifies all 251 pairs and recomputes nAUC from the parameter grid. Outputs include `table_row.json`, `reference_pair_outcomes.csv`, `clusters/assignments.csv` and `budget/configurations.csv`. The optional `--expect` argument checks the published values after computation.

## From photographs and model weights

Place the original PNG files in a flat directory. Pass its path using the `IMAGES` variable below. Each paired specimen has files such as `JD00001_exterior.png` and `JD00001_interior.png`. The parent repository README includes instructions for downloading the image dataset and preparing this directory. [Image dataset](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images)

Download the remaining assets into the same directory as the feature archive. For a manual download, select the same filenames from the GitHub Release. The three numbered parts reconstruct one DINOv2 archive. The checksums cover the archives and the unpacked model files.

```bash
gh release download h690-fused-v1 -R WenkMa/SherdCluster -p h690-encoders.tar -p 'dinov2-giant.tar.part-*' -D assets
(cd assets && sha256sum -c ../reference/asset-sha256.txt)
tar -xf assets/h690-encoders.tar
cat assets/dinov2-giant.tar.part-{00,01,02} | tar -xf -
sha256sum -c reference/file-sha256.txt

export IMAGES=/path/to/flat/sherd/images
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

论文结果对应 `features/paper-fused.npz` 和 `weights/resnet50_epoch15.pt`。独立重训结果对应 `features/independent-fused.npz` 和 `weights/independent/resnet50_epoch15.pt`。仅核对表中四个数时，下载特征包并执行第一组命令即可。特征包内的两套数组均由对应权重提取；原始陶片照片由运行者通过本地目录提供。

The checked outputs for both checkpoints are available in [reference/paper](reference/paper) and [reference/independent](reference/independent). Each directory contains the 251 individual retention decisions and the evaluated fused clustering configurations.
