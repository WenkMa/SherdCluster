# SherdCluster

本仓库提供 H690 陶片的双面表征训练、特征提取与融合、聚类及 251 对参考拼合的验证代码。[English](README.md)

| 内容 | 位置 |
|---|---|
| 论文版代码和复现步骤 | [paper/README.md](paper/README.md) |
| 论文与重训的 ResNet-50 权重、ImageNet 初始化、完整 DINOv2、PCA、融合特征 | [Hugging Face 模型仓库](https://huggingface.co/Mwk19990801/SherdCluster-H690) |
| 原始陶片的内外表面照片 | [已有的 Hugging Face 图像数据集](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images) |

论文版融合聚类的 nAUC 为 **0.6857**。选定分区保留 **180/251** 对参考拼合，包含 **14,091** 个潜在比较，最大簇为 **13** 件。仅核对这行结果时，按论文版说明下载融合特征即可。根目录下的 Python 脚本对应[早期领域描述符基线](https://github.com/WenkMa/SherdCluster/blob/5bd63cf/README.zh-CN.md)。
