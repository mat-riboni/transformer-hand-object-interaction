import torch

from torch import nn
from torch.nn import functional as F

class HOIModel(nn.Module):
    def __init__(self, backbone, dropout=0.2):
        super().__init__()

        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.shared_projection = nn.Sequential(
            nn.Linear(1280, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.mano_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 51)
        )

        self.joints_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 21 * 3)
        )

        self.object_embedding = nn.Embedding(
            num_embeddings=21,
            embedding_dim=32
        )

        self.object_head = nn.Sequential(
            nn.Linear(512 + 32, 256),
            nn.GELU(),
            nn.Linear(256, 7)
        )


    @torch.no_grad()
    def encode(self, img):
        return self.pool(self.backbone(img[:, :, :, 32:-32])).flatten(1)

    def forward(self, img, object_id):
        return self.forward_heads(self.encode(img), object_id)

    def forward_heads(self, pooled, object_id):
        features = self.shared_projection(pooled)

        # Hand
        mano = self.mano_head(features)

        joints = self.joints_head(features)
        joints = joints.reshape(-1, 21, 3)

        # Object
        embedding = self.object_embedding(object_id - 1)

        obj_features = torch.cat(
            [features, embedding], dim=1
        )

        obj = self.object_head(obj_features)

        return {
            "mano_pose": mano[:, :48],
            "hand_translation": mano[:, 48:],
            "relative_joints": joints,
            "object_translation": obj[:, :3],
            "object_rotation": F.normalize(obj[:, 3:], dim=-1)
        }
