import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def create_model(num_classes=4, pretrained=True):
    """Build the four-class ResNet-18 classifier."""
    model = models.resnet18(
        weights=ResNet18_Weights.DEFAULT if pretrained else None
    )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class ResNet18(nn.Module):
    """Compatibility wrapper for callers accessing the torchvision model via .model."""

    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        self.model = create_model(num_classes, pretrained)

    def forward(self, inputs):
        return self.model(inputs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.model.load_state_dict(state_dict, *args, **kwargs)

    def state_dict(self, *args, **kwargs):
        return self.model.state_dict(*args, **kwargs)
