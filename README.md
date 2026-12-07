# SherdCluster

Code for dual-surface representation learning, feature fusion, clustering and evaluation on the H690 pottery assemblage. [中文](README.zh-CN.md)

| Resource | Location |
|---|---|
| Training, inference and the 251-pair clustering evaluation | [Code and reproduction guide](paper/README.md) |
| Trained ResNet-50 encoders, ImageNet initialization, DINOv2, PCA and fused descriptors | [Hugging Face model repository](https://huggingface.co/Mwk19990801/SherdCluster-H690) |
| Original exterior and interior photographs | [Hugging Face image dataset](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images) |

For the paper's selected partition, 180 of 251 reference pairs are retained with 14,091 potential comparisons and a maximum cluster size of 13. The fused retention–trials curve has nAUC 0.6857. To reproduce these values from the feature files, follow the first example in the paper guide.

The root-level Python scripts reproduce an earlier domain-only baseline. Its original documentation is available at [commit 5bd63cf](https://github.com/WenkMa/SherdCluster/blob/5bd63cf/README.md).
