import torch
import torch.nn as nn
from torch_geometric.nn import NNConv, global_mean_pool


class MiniGNoME(nn.Module):
    """
    Mini-GNoME with distance-aware message passing.
    """

    def __init__(self):
        super().__init__()

        # Edge network for conv1 (1 -> 32)
        self.edge_mlp1 = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1 * 32),  # in_channels * out_channels
        )

        # Edge network for conv2 (32 -> 64)
        self.edge_mlp2 = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 32 * 64),  # in_channels * out_channels
        )

        self.conv1 = NNConv(
            in_channels=1,
            out_channels=32,
            nn=self.edge_mlp1,
            aggr="mean",
        )

        self.conv2 = NNConv(
            in_channels=32,
            out_channels=64,
            nn=self.edge_mlp2,
            aggr="mean",
        )

        self.lin = nn.Linear(64, 1)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        x = torch.relu(self.conv1(x, edge_index, edge_attr))
        x = torch.relu(self.conv2(x, edge_index, edge_attr))

        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = global_mean_pool(x, batch)

        energy = self.lin(x)
        return energy
