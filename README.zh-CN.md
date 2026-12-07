# SherdCluster

SherdCluster 根据陶片内外表面的照片组织拼合候选。复现论文的聚类结果只需下载一份融合特征（307 MB），运行脚本即可验证 251 对已知拼合关系。

| nAUC（0–50,000 次比对） | 保留拼合对数 | 潜在比对次数 | 最大簇大小 |
|---:|---:|---:|---:|
| 0.6857 | 180 / 251 | 14,091 | 13 |

## 复现论文结果

已测试环境为 Linux、Python 3.10 和 RTX 4090。特征和权重位于私有仓库，下载前需要仓库所有者为你的 Hugging Face 账号授予读取权限。[模型仓库](https://huggingface.co/Mwk19990801/SherdCluster)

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

脚本重新计算并核对表中四项指标。汇总结果保存在 `runs/paper/table_row.json`，逐对验证结果保存在 `runs/paper/reference_pair_outcomes.csv`。再次运行时请指定新的输出目录。

如需从原图提取特征或重新训练 15 轮，可展开英文首页末尾的完整命令。[训练与特征提取](README.md#from-images) · [公开图像数据集](https://huggingface.co/datasets/Mwk19990801/SherdCluster_images)
