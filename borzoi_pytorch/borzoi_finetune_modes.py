import math
from typing import Optional

import torch
import torch.nn as nn


class BorzoiHeadAdapterWrapper(nn.Module):
    def __init__(self, borzoi_model, num_tracks=3):
        super().__init__()
        self.borzoi = borzoi_model

        self.to_tracks = nn.Sequential(
            nn.Conv1d(in_channels=1920, out_channels=num_tracks, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x):
        embeddings = self.borzoi(x, return_embeddings=True, is_human=False)[1]
        return self.to_tracks(embeddings)
