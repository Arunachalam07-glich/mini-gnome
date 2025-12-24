import torch
from pymatgen.core import Structure
import math
from torch_geometric.data import Data


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2 +
        (a[2] - b[2]) ** 2
    )


def cif_to_pyg(filename="sample.cif", cutoff=3.0):
    structure = Structure.from_file(filename)
    num_atoms = len(structure)

    # Node features: atomic numbers
    x = []
    positions = []

    for site in structure:
        x.append([site.specie.Z])
        positions.append(site.coords)

    x = torch.tensor(x, dtype=torch.float)

    # Build edges + edge attributes (distance)
    edge_index = []
    edge_attr = []

    for i in range(num_atoms):
        for j in range(num_atoms):
            if i == j:
                continue

            d = distance(positions[i], positions[j])

            if d <= cutoff:
                edge_index.append([i, j])
                edge_attr.append([d])  # distance as edge feature

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data


if __name__ == "__main__":
    data = cif_to_pyg()
    print(data)
    print("\nEdge attributes (distances):")
    print(data.edge_attr)
