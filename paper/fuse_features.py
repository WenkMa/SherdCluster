"""Whiten DINO features on the unlabelled gallery, then fuse the two descriptors."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from evaluate import load_features


def normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norms <= 1e-15):
        raise ValueError("Invalid descriptor")
    return x / norms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", type=Path, required=True)
    p.add_argument("--dino", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--apply-pca", type=Path, help="Project new sherds using a saved training-gallery PCA")
    args = p.parse_args()
    ids, domain = load_features(args.domain)
    other, dino = load_features(args.dino)
    if not np.array_equal(ids, other):
        raise ValueError("The two models have different specimen inventories")
    if args.apply_pca:
        with np.load(args.apply_pca, allow_pickle=False) as transform:
            projected = (dino-transform["mean"]) @ transform["components"].T
            variance = transform["explained_variance"]
    else:
        pca = PCA(n_components=256, svd_solver="randomized", random_state=20261127, iterated_power=4)
        projected = pca.fit_transform(dino)
        variance = pca.explained_variance_
    white = normalize(projected.astype(np.float32) / np.maximum(np.sqrt(variance),1e-6))
    joined = normalize(np.concatenate([np.float32(np.sqrt(.775))*domain,
                                       np.float32(np.sqrt(.225))*white],axis=1))
    args.output.mkdir(parents=True,exist_ok=False)
    if not args.apply_pca:
        np.savez_compressed(args.output/"pca_transform.npz",mean=pca.mean_,
                            components=pca.components_,explained_variance=variance)
    np.savez(args.output/"fused.npz",sample_ids=ids,features=joined)


if __name__ == "__main__":
    main()
