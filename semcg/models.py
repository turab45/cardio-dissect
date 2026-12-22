"""The 2-D ED/ES classifiers of the architecture bank and their checkpoints."""

import torch
import torch.nn as nn
from torchvision import models


def torchvision_weights(name, initialization):
    if initialization == "randinit":
        return None
    weights = {
        "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.DEFAULT,
        "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.DEFAULT,
        "efficientnet_b0": models.EfficientNet_B0_Weights.DEFAULT,
        "efficientnet_b3": models.EfficientNet_B3_Weights.DEFAULT,
        "densenet121": models.DenseNet121_Weights.DEFAULT,
        "densenet161": models.DenseNet161_Weights.DEFAULT,
        "resnet18": models.ResNet18_Weights.DEFAULT,
        "resnet34": models.ResNet34_Weights.DEFAULT,
        "resnet50": models.ResNet50_Weights.DEFAULT,
        "convnext_tiny": models.ConvNeXt_Tiny_Weights.DEFAULT,
        "convnext_small": models.ConvNeXt_Small_Weights.DEFAULT,
    }
    if name not in weights:
        raise ValueError(f"Unsupported backbone: {name}")
    return weights[name]


def adapt_first_conv(conv, in_channels, pretrained):
    """First convolution for ``in_channels`` inputs; pretrained RGB weights are summed and split evenly (Appendix C)."""
    replacement = nn.Conv2d(in_channels, conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups, bias=conv.bias is not None, padding_mode=conv.padding_mode)
    with torch.no_grad():
        if pretrained and conv.in_channels == 3:
            grayscale = conv.weight.sum(dim=1, keepdim=True)
            replacement.weight.copy_(grayscale if in_channels == 1 else grayscale.repeat(1, in_channels, 1, 1) / in_channels)
        else:
            nn.init.kaiming_normal_(replacement.weight, mode="fan_out", nonlinearity="relu")
        if replacement.bias is not None:
            if conv.bias is None:
                replacement.bias.zero_()
            else:
                replacement.bias.copy_(conv.bias)
    return replacement


def make_2d_encoder(name, in_channels, initialization):
    """Torchvision backbone without its classification head, accepting ``in_channels`` inputs."""
    pretrained = initialization == "imagenet"
    model = getattr(models, name)(weights=torchvision_weights(name, initialization))
    if name.startswith("resnet"):
        feature_dim = int(model.fc.in_features)
        model.fc = nn.Identity()
        model.conv1 = adapt_first_conv(model.conv1, in_channels, pretrained)
    elif name.startswith("densenet"):
        feature_dim = int(model.classifier.in_features)
        model.classifier = nn.Identity()
        model.features.conv0 = adapt_first_conv(model.features.conv0, in_channels, pretrained)
    elif name.startswith(("efficientnet", "convnext", "mobilenet_v3")):
        feature_dim = int(model.classifier[-1].in_features)
        model.classifier[-1] = nn.Identity()
        model.features[0][0] = adapt_first_conv(model.features[0][0], in_channels, pretrained)
    else:
        raise ValueError(f"Unsupported backbone: {name}")
    return model, feature_dim


class EDES2DClassifier(nn.Module):
    """2-D ED/ES classifier used by both M&Ms-2 and ACDC: encoder followed by one linear layer."""

    def __init__(self, backbone, formulation, initialization, n_classes):
        super().__init__()
        self.formulation = formulation
        self.initialization = initialization
        if formulation == "stacked":
            self.encoder, feature_dim = make_2d_encoder(backbone, in_channels=2, initialization=initialization)
            classifier_dim = feature_dim
        elif formulation == "shared":
            self.encoder, feature_dim = make_2d_encoder(backbone, in_channels=1, initialization=initialization)
            classifier_dim = feature_dim * 3
        else:
            raise ValueError(f"Unknown formulation: {formulation}")
        self.classifier = nn.Linear(classifier_dim, n_classes)
        self.feature_dim = feature_dim

    def normalize(self, image):
        if self.initialization != "imagenet":
            return image
        return (image - 0.449) / 0.226

    def forward_features(self, image):
        image = self.normalize(image)
        if self.formulation == "stacked":
            return self.encoder(image)
        ed = self.encoder(image[:, 0:1])
        es = self.encoder(image[:, 1:2])
        return {"ed": ed, "es": es, "delta": es - ed}

    def forward(self, image):
        features = self.forward_features(image)
        if isinstance(features, dict):
            features = torch.cat([features["ed"], features["es"], features["delta"]], dim=1)
        return self.classifier(features)


def checkpoint_path(tag, cfg):
    return cfg.model_root / tag / cfg.formulation / cfg.initialization / f"seed_{cfg.model_seed}" / "best_val_mcc.pt"


def load_classifier(tag, cfg):
    """Trained classifier ``tag`` of ``cfg.dataset`` in eval mode on ``cfg.device``.

    The returned model carries ``feature_layer_candidates``, the checkpoint's ordered
    list of spatial layers (last = the layer analysed in the manuscript).
    """
    path = checkpoint_path(tag, cfg)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    expected = {**cfg.spec.checkpoint_metadata, "backbone": tag, "formulation": cfg.formulation, "initialization": cfg.initialization}
    for key, value in expected.items():
        if state.get(key) != value:
            raise RuntimeError(f"Checkpoint {key}={state.get(key)!r}, expected {value!r}")
    # Built without downloading ImageNet weights, which the checkpoint replaces;
    # setting the initialisation afterwards restores the training-time normalisation.
    model = EDES2DClassifier(backbone=tag, formulation=cfg.formulation, initialization="randinit", n_classes=len(cfg.spec.classes))
    model.load_state_dict(state["model"], strict=True)
    model.initialization = cfg.initialization
    model.feature_layer_candidates = tuple(state["feature_layer_candidates"])
    print(f"[{cfg.dataset}/{tag}] loaded checkpoint: {path}")
    return model.to(cfg.device).eval()


def feature_layer(model, name=None):
    """``(name, module)`` of a spatial layer; defaults to the last of ``model.feature_layer_candidates``."""
    name = model.feature_layer_candidates[-1] if name is None else name
    modules = dict(model.named_modules())
    if name not in modules:
        raise RuntimeError(f"Feature layer {name!r} not found.")
    return name, modules[name]
