from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
VERSION = "placement-11x32-v1"
WEIGHTS = ROOT / "checkpoints/placement.pt"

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
    if ck["version"]!=VERSION or ck["epoch"]<1:
        raise ValueError("Incompatible placement checkpoint")
    net=PlacementCNN(ck["width"])
    net.load_state_dict(ck["state"])
    return net.eval()
