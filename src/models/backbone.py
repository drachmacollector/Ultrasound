"""
src/models/backbone.py

Builds a timm backbone with an 8-class head. Image size and normalisation come from the config
of each model (configs/*.yaml), not from timm.
"""
from __future__ import annotations

import timm
import torch.nn as nn


def build_model(
    backbone_name: str,
    num_classes: int = 8,
    pretrained: bool = True,
) -> nn.Module:
    """Create a timm model with the classifier head replaced for num_classes outputs.

    timm.create_model(..., num_classes=N) automatically replaces the final
    classification layer for every supported architecture — no manual .fc
    replacement needed (and none attempted, since RepVGG / MobileNetV3 /
    EfficientNet don't expose a uniform .fc attribute).

    Args:
        backbone_name: A timm model identifier string.  Validated by timm at
            call time — an unknown string raises a RuntimeError from timm.
        num_classes: Output classes for the classifier head.  Must be 8 for
            this project (CANONICAL_CLASSES has 8 entries).
        pretrained: Whether to load ImageNet pretrained weights.

    Returns:
        nn.Module ready for training / fine-tuning.

    Raises:
        RuntimeError: If backbone_name is not found in the installed timm version.
    """
    model: nn.Module = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model
