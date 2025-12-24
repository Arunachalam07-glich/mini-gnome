import py3Dmol
from pymatgen.core import Structure


def show_structure(cif_path):
    structure = Structure.from_file(cif_path)

    view = py3Dmol.view(width=600, height=400)

    for site in structure:
        x, y, z = site.coords
        element = site.specie.symbol

        view.addSphere({
            "center": {"x": x, "y": y, "z": z},
            "radius": 0.5,
            "color": "blue",
        })

    view.zoomTo()
    return view
