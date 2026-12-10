import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class M1(nn.Module):
    """
    M1: ResNet18 + Temporal Average Pooling + MLP.

    Input:
        [batch_size, num_frames, 3, 224, 224]

    Output:
        [batch_size, num_classes]
    """

    def __init__(
        self,
        num_classes=25,
        hidden_dim=256,
        dropout=0.3,
        pretrained=True
    ):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None

        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()

        # Freeze the pretrained ResNet18 backbone.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        # MLP classifier.
        self.classifier = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)

        # Keep the frozen backbone in evaluation mode.
        self.backbone.eval()

        return self

    def forward(self, videos):
        batch_size, num_frames, channels, height, width = videos.shape

        # Combine batch and frame dimensions.
        frames = videos.reshape(
            batch_size * num_frames,
            channels,
            height,
            width
        )

        # Extract 512-dimensional features from each frame.
        with torch.no_grad():
            features = self.backbone(frames)

        # Restore temporal dimension.
        features = features.reshape(batch_size, num_frames, 512)

        # Temporal average pooling.
        video_features = features.mean(dim=1)

        # Classify the video.
        logits = self.classifier(video_features)

        return logits
