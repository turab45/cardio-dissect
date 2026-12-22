"""Which layers are dissected, their activations, and the part of the network after each layer."""

import torch
import torch.nn as nn

from semcg.models import feature_layer


def _features(*indices):
    return tuple(f"encoder.features.{i}" for i in indices)


STAGES = {
    **{name: tuple(f"encoder.layer{i}" for i in range(1, 5)) for name in ("resnet18", "resnet34", "resnet50")},
    **{name: (*(f"encoder.features.denseblock{i}" for i in range(1, 5)), "encoder.features.norm5") for name in ("densenet121", "densenet161")},
    **{name: _features(2, 3, 5, 7, 8) for name in ("efficientnet_b0", "efficientnet_b3")},
    "convnext_tiny": _features(1, 3, 5, 7),
}


def extract_layers(model, images, names, device, batch_size=32):
    """``{layer: N x K x h x w}`` float32 activations of several layers from one pass, kept on ``device``."""
    store, handles = {name: [] for name in names}, []
    for name in names:
        # clone: DenseNet applies an in-place ReLU to the output of norm5
        handles.append(feature_layer(model, name)[1].register_forward_hook(lambda module, inputs, output, name=name: store[name].append(output.detach().clone())))
    try:
        with torch.no_grad():
            for batch in images.split(batch_size):
                model(batch.to(device))
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(chunks) for name, chunks in store.items()}


def resolve_stages(tag, model, image, device):
    """Stage names of ``tag``, checked on one image: every layer exists and the maps never grow with depth.

    MobileNetV3 stages are the last block before each stride change plus the last item of ``encoder.features``,
    from a quarter of the input resolution on (the depth at which the other architectures start).
    """
    if tag.startswith("mobilenet_v3"):
        names = [f"encoder.features.{i}" for i in range(len(model.encoder.features))]
        sizes = {name: maps.shape[-1] for name, maps in extract_layers(model, image, names, device).items()}
        last = {size: name for name, size in sizes.items() if size <= image.shape[-1] // 4}
        stages = tuple(last[size] for size in sorted(last, reverse=True))
    else:
        stages = STAGES[tag]
    shapes = {name: tuple(maps.shape[1:]) for name, maps in extract_layers(model, image, stages, device).items()}
    sizes = [shape[-1] for shape in shapes.values()]
    if sizes != sorted(sizes, reverse=True) or len(set(sizes)) < 2:
        raise RuntimeError(f"{tag}: spatial sizes do not shrink stage by stage: {shapes}")
    # Intermediate candidates may differ (MobileNetV3-S lists the first block after each stride change), the SemCG layer may not.
    if model.feature_layer_candidates[-1] not in stages:
        raise RuntimeError(f"{tag}: SemCG layer {model.feature_layer_candidates[-1]} is not among the stages {stages}")
    return shapes


def tail(model, name):
    """The network after ``name`` as one module, so that ablated activations need no full forward pass."""
    encoder = model.encoder
    parts = name.split(".")[1:]
    if parts[0].startswith("layer"):
        blocks = [getattr(encoder, f"layer{i}") for i in range(int(parts[0][5:]) + 1, 5)]
        head = [encoder.avgpool, nn.Flatten(1)]
    elif hasattr(encoder.features, "denseblock1"):
        children = list(encoder.features.named_children())
        position = [child for child, _ in children].index(parts[1])
        blocks = [module for _, module in children[position + 1 :]]
        head = [nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(1)]
    else:
        blocks = list(encoder.features[int(parts[1]) + 1 :])
        flatten = [] if isinstance(encoder.classifier[1], nn.Flatten) else [nn.Flatten(1)]  # ConvNeXt flattens in its classifier
        head = [encoder.avgpool, *flatten, encoder.classifier]
    return nn.Sequential(*blocks, *head, model.classifier).eval()
