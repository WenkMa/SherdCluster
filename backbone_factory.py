"""Global pooled backbone features, with original classifier removed."""
from torch import nn
from torchvision import models

FEATURE_DIMS = {'resnet18': 512, 'resnet50': 2048, 'resnet101': 2048, 'resnet152': 2048}
WEIGHTS = {
    'resnet18': models.ResNet18_Weights.IMAGENET1K_V1,
    'resnet50': models.ResNet50_Weights.IMAGENET1K_V2,
    'resnet101': models.ResNet101_Weights.IMAGENET1K_V2,
    'resnet152': models.ResNet152_Weights.IMAGENET1K_V2,
}
WEIGHT_NAMES = {name: str(weight) for name, weight in WEIGHTS.items()}


def make_encoder(name):
    net = getattr(models, name)(weights=None)
    if name.startswith('resnet'):
        assert net.fc.in_features == FEATURE_DIMS[name]
        net.fc = nn.Identity()
    else:
        assert net.classifier[0].in_features == FEATURE_DIMS[name]
        net.classifier = nn.Identity()
    return net
