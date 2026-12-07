# SherdCluster

本仓库提供从陶片内外表面照片训练、提取特征、融合 DINOv2 表征、聚类，到验证 251 对已知拼合关系的代码。[完整命令和环境要求](README.md)

| 特征来源 | nAUC | 保留拼合对数（共 251 对） | 潜在比对次数 | 最大簇大小 |
|---|---:|---:|---:|---:|
| 论文权重 | 0.6857 | 180 | 14,091 | 13 |
| 独立重训权重 | 0.6885 | 184 | 14,959 | 12 |

安装英文说明列出的依赖后，在仓库根目录运行以下命令，即可用已发布的融合特征重建论文结果。权重和特征位于私有模型仓库，下载时需登录具有读取权限的账号。

```bash
hf auth login
hf download Mwk19990801/SherdCluster features/paper-fused.npz --repo-type model --local-dir .
grep '  features/paper-fused.npz$' reference/file-sha256.txt | sha256sum -c -
python verify_fused.py --features features/paper-fused.npz --output runs/paper --expect paper
```

从照片开始时，按英文说明设置 `IMAGES` 指向本地 PNG 目录。`train.py` 训练共享编码器，`infer.py` 提取双面特征，`fuse_features.py` 融合特征，`cluster.py` 执行聚类。`evaluate.py` 验证拼合伙伴检索，`verify_fused.py` 核对聚类保留的拼合对数、潜在比对次数、最大簇大小和 nAUC。

[模型、PCA 和融合特征](https://huggingface.co/Mwk19990801/SherdCluster) · [原始图像数据集](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images)
