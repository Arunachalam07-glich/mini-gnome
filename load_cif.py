from pymatgen.core import Structure
from paths import DEFAULT_SAMPLE_CIF, resolve_cif_path


def load_cif(filename=DEFAULT_SAMPLE_CIF):
    structure = Structure.from_file(resolve_cif_path(filename))

    print(f"Loaded structure with {len(structure)} atoms\n")

    for i, site in enumerate(structure):
        element = site.specie.symbol
        position = site.coords
        print(f"Atom {i}: {element}, position = {position}")


if __name__ == "__main__":
    load_cif()
