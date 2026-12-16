import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    efficientnet_b0,
)


class DeepfakeImageModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            EfficientNet_B0_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = efficientnet_b0(
            weights=weights
        )

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280, 1),
        )

    def forward(self, images):
        logits = self.backbone(images)
        return logits.squeeze(1)

    def extract_features(self, images):
        features = self.backbone.features(images)
        features = self.backbone.avgpool(features)
        return torch.flatten(features, 1)

    def freeze_backbone(self):
        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self):
        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = True

    def get_target_layer(self):
        return self.backbone.features[-1]

    def predict_proba(self, images):
        logits = self.forward(images)
        return torch.sigmoid(logits)


def create_model(pretrained=True):
    return DeepfakeImageModel(
        pretrained=pretrained
    )