from pymatgen.core import Structure


def load_cif(filename="sample.cif"):
    structure = Structure.from_file(filename)

    print(f"Loaded structure with {len(structure)} atoms\n")

    for i, site in enumerate(structure):
        element = site.specie.symbol
        position = site.coords
        print(f"Atom {i}: {element}, position = {position}")


if __name__ == "__main__":
    load_cif()
