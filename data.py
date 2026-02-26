import torch
from torch_geometric.data import Data
import random

def create_fake_crystal(num_atoms: int = 5) -> Data:
    """
    Creates a fake 'crystal' graph.
    Nodes = atoms
    Edges = interactions
    Target = fake energy
    """

    # Atomic numbers (fake)
    x = torch.randint(1, 10, (num_atoms, 1)).float()

    # Fully connected graph (no self loops)
    edge_index = []
    for i in range(num_atoms):
        for j in range(num_atoms):
            if i != j:
                edge_index.append([i, j])

    edge_index = torch.tensor(edge_index).t().contiguous()
    edge_attr = torch.ones((edge_index.size(1), 1), dtype=torch.float)

    # Fake energy target (negative = more stable)
    energy = -0.5 * x.sum()

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=energy.view(1, 1))
