The domain encoders were trained on H690 photographs using an ImageNet-initialized ResNet-50. Both exports contain the online encoder parameters and batch-normalization buffers from epoch 15. The initialization is torchvision's ResNet50_Weights.IMAGENET1K_V2, distributed by the PyTorch project.

The DINOv2 ViT-g/14 weights and configuration come from Meta's facebook/dinov2-giant, revision 611a9d42f2335e0f921f1e313ad3c1b7178d206d. They are used frozen. The H690 PCA transform was fitted separately.

- [DINOv2 upstream model and model card](https://huggingface.co/facebook/dinov2-giant/tree/611a9d42f2335e0f921f1e313ad3c1b7178d206d)
- [ResNet-50 initialization](https://download.pytorch.org/models/resnet50-11ad3fa6.pth)
- [DINOv2 license](DINOv2-LICENSE.txt)
- [torchvision license](torchvision-LICENSE.txt)
