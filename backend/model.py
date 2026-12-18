from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
VERSION = "placement-11x32-v1"
WEIGHTS = ROOT / "checkpoints/placement.pt"

SPATIAL_VERSION = "placement-spatial-v6"


class SpatialPlacement(nn.Module):
    """Score every installation cell using shared spatial filters."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(44, 32, 1), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(32, 32, 3, padding=d, dilation=d),
                          nn.GroupNorm(4, 32), nn.SiLU(), nn.Conv2d(32, 32, 1))
            for d in (1, 2, 4, 2, 1)
        ])
        self.score = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        features = self.stem(x)
        for block in self.blocks:
            features = features + block(features)
        return self.score(features).flatten(1)


class PlacementCNN(nn.Sequential):
    def __init__(self, width=360):
        if width not in (128,360):
            raise ValueError("Use 128 or 360 hidden units")
        super().__init__(
            nn.Conv2d(11,24,3,2,1), nn.ReLU(),
            nn.Conv2d(24,48,3,2,1), nn.ReLU(),
            nn.Conv2d(48,64,3,2,1), nn.ReLU(),
            nn.Flatten(), nn.Linear(1024,width), nn.ReLU(), nn.Linear(width,256)
        )

def load_predictor(path=WEIGHTS):
    if not path.exists():
        return None
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["version"] not in (VERSION, SPATIAL_VERSION) or ck["epoch"]<1:
        raise ValueError("Incompatible placement checkpoint")
    net = SpatialPlacement() if ck["version"] == SPATIAL_VERSION else PlacementCNN(ck["width"])
    net.load_state_dict(ck["state"])
    return net.eval()
