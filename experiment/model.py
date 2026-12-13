"""Small, explicit adapter around the pinned MIT-licensed LViT implementation.

The author network is preserved in reference_sources/lvit. Both experimental
arms instantiate exactly this model; only the available case text differs.
"""
from types import SimpleNamespace

import torch
from torch import nn

from reference_sources.lvit.nets.LViT import LViT
from reference_sources.lvit.nets.Vit import ConvTransBN


class PairedLViT(LViT):
    def __init__(self) -> None:
        super().__init__(SimpleNamespace(base_channel=64), n_channels=3,
                         n_classes=1, img_size=224)
        # The published code uses ten word vectors. Keep all BERT tokens instead.
        self.downVit.CTBN3 = ConvTransBN(in_channels=64, out_channels=196)
        # BCEWithLogitsLoss is safe with AMP; the original network returned sigmoid.
        self.last_activation = nn.Identity()

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        if image.shape[1:] != (3, 224, 224) or text.shape[1:] != (64, 768):
            raise ValueError(f"Unexpected image/text shapes: {image.shape}, {text.shape}")
        return super().forward(image, text)


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Author-style equal foreground/background BCE plus squared soft Dice.

    Computed in float32, including empty-class safety. No auxiliary loss or
    extra supervision is available to either arm.
    """
    logits, target = logits.float(), target.float()
    pixel_bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive, negative = target.sum(), (1.0-target).sum()
    bce = 0.5 * (pixel_bce*target).sum() / positive.clamp_min(1.0)
    bce += 0.5 * (pixel_bce*(1.0-target)).sum() / negative.clamp_min(1.0)
    probability = logits.sigmoid().flatten(1)
    truth = target.flatten(1)
    dice = (2*(probability*truth).sum(1)+1e-5) / (probability.square().sum(1)+truth.square().sum(1)+1e-5)
    return bce + 1-dice.mean()
