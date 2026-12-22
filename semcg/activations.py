"""Activation maps A(x_t) of one layer (Section 3.1)."""

import torch


def extract_activations(model, loader, layer, device):
    """Activations ``N x K x H x W`` of ``layer`` and the ``N x 2 x H' x W'`` masks of each input.

    Batches are ``(images, masks, ...)``. ``layer`` must produce one spatial output per
    forward pass (stacked ED/ES input). Masks are returned as int16 to bound memory,
    or ``None`` when the batches carry none.
    """
    activations, segments = [], []

    def hook(module, inputs, output):
        if not torch.is_tensor(output) or output.ndim != 4:
            raise ValueError("SemCG requires a spatial NCHW layer output.")
        # Later in-place operations must not change the captured output.
        activations.append(output.detach().to("cpu", copy=True))

    handle = layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for batch in loader:
                calls = len(activations)
                model(batch[0].to(device))
                if len(activations) != calls + 1:
                    raise ValueError("SemCG requires a layer called once per forward pass.")
                if torch.is_tensor(batch[1]):
                    segments.append(batch[1].cpu().to(torch.int16))
    finally:
        handle.remove()
    return torch.cat(activations), (torch.cat(segments) if segments else None)
