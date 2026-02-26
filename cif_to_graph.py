from pymatgen.core import Structure
import math
from paths import resolve_cif_path


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2 +
        (a[2] - b[2]) ** 2
    )


def cif_to_graph(filename="sample_1.cif", cutoff=3.0):
    structure = Structure.from_file(resolve_cif_path(filename))
    num_atoms = len(structure)

    print(f"Loaded structure with {num_atoms} atoms")
    print(f"Using cutoff distance = {cutoff} Angstrom\n")

    edges = []

    for i in range(num_atoms):
        for j in range(num_atoms):
            if i == j:
                continue

            pos_i = structure[i].coords
            pos_j = structure[j].coords

            d = distance(pos_i, pos_j)

            if d <= cutoff:
                edges.append((i, j, round(d, 3)))

    print("Edges (atom_i -> atom_j, distance):")
    for e in edges:
        print(e)


if __name__ == "__main__":
    cif_to_graph()
