import torch
import math
import warnings
from pymatgen.io.cif import CifParser
from torch_geometric.data import Data
from paths import resolve_cif_path


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2 +
        (a[2] - b[2]) ** 2
    )


def cif_to_pyg(filename="sample_1.cif", cutoff=3.0):
    try:
        resolved_path = resolve_cif_path(filename)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="No _symmetry_equiv_pos_as_xyz type key found.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Issues encountered while parsing CIF:.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Skipping relative stoichiometry check because CIF does not contain formula keys.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Some occupancies .* sum to > 1!.*",
                category=UserWarning,
            )
            parser = CifParser(
                str(resolved_path),
                occupancy_tolerance=10.0,
                check_cif=False,
            )
            structures = parser.parse_structures(
                primitive=False,
                check_occu=False,
                on_error="raise",
            )
            if not structures:
                raise ValueError("No structures parsed from CIF.")
            structure = structures[0]
    except Exception as exc:
        raise ValueError(
            f"Could not parse a valid crystal structure from '{filename}'. "
            f"Reason: {exc}"
        ) from exc
    num_atoms = len(structure)

    # Node features: atomic numbers
    x = []
    positions = []

    for site in structure:
        try:
            atomic_z = float(site.specie.Z)
        except AttributeError:
            species = site.species
            total_occ = sum(float(occ) for occ in species.values())
            if total_occ <= 0:
                raise ValueError("Encountered CIF site with non-positive occupancy.")
            atomic_z = sum(
                float(sp.Z) * float(occ) for sp, occ in species.items()
            ) / total_occ

        x.append([atomic_z])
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

    if not edge_index:
        # Keep the graph usable for message passing even when cutoff is too small.
        if num_atoms == 1:
            edge_index = [[0, 0]]
            edge_attr = [[0.0]]
        else:
            for i in range(num_atoms):
                nearest_idx = None
                nearest_dist = float("inf")

                for j in range(num_atoms):
                    if i == j:
                        continue

                    d = distance(positions[i], positions[j])
                    if d < nearest_dist:
                        nearest_dist = d
                        nearest_idx = j

                edge_index.append([i, nearest_idx])
                edge_attr.append([nearest_dist])

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data


if __name__ == "__main__":
    data = cif_to_pyg()
    print(data)
    print("\nEdge attributes (distances):")
    print(data.edge_attr)
