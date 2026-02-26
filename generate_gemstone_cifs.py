import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifParser, CifWriter

DEFAULT_INPUT = Path(r"c:\Users\gkali\Downloads\gemestones.txt")
DEFAULT_OUTPUT_DIR = Path("gemstone_cifs")


def read_gemstone_names(path: Path) -> list[str]:
    names: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().rstrip(",").strip()
        if not line:
            continue
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        names.append(line)
    return names


def load_cif_structure(path: Path) -> Structure:
    parser = CifParser(str(path), occupancy_tolerance=10.0, check_cif=False)
    structures = parser.parse_structures(
        primitive=False, check_occu=False, on_error="raise"
    )
    if not structures:
        raise ValueError(f"No structures parsed from {path}")
    return structures[0]


def build_prototypes() -> dict[str, Structure]:
    sample_dir = Path("sample_cifs")
    return {
        "quartz": load_cif_structure(sample_dir / "SiO2_quartz.cif"),
        "spinel": load_cif_structure(sample_dir / "MgAl2O4_spinel.cif"),
        "perovskite": load_cif_structure(sample_dir / "CaTiO3_perovskite.cif"),
        "nacl": load_cif_structure(sample_dir / "NaCl.cif"),
        "diamond": Structure.from_spacegroup(
            "Fd-3m", Lattice.cubic(3.567), ["C"], [[0.0, 0.0, 0.0]]
        ),
        "corundum": Structure.from_spacegroup(
            "R-3c",
            Lattice.hexagonal(4.759, 12.991),
            ["Al", "O"],
            [[0.0, 0.0, 0.3522], [0.306, 0.0, 0.25]],
        ),
        "fluorite": Structure.from_spacegroup(
            "Fm-3m",
            Lattice.cubic(5.463),
            ["Ca", "F"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ),
        "sphalerite": Structure.from_spacegroup(
            "F-43m",
            Lattice.cubic(5.41),
            ["Zn", "S"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ),
        "calcite": Structure.from_spacegroup(
            "R-3c",
            Lattice.hexagonal(4.99, 17.06),
            ["Ca", "C", "O"],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.25], [0.257, 0.0, 0.25]],
        ),
        "zircon": Structure.from_spacegroup(
            "I41/amd",
            Lattice.tetragonal(6.607, 5.982),
            ["Zr", "Si", "O"],
            [[0.0, 0.75, 0.125], [0.0, 0.25, 0.375], [0.0, 0.43, 0.21]],
        ),
    }


def ordered_structure(structure: Structure) -> Structure:
    species = []
    frac_coords = []
    for site in structure:
        if hasattr(site, "specie"):
            species.append(site.specie)
        else:
            dominant = max(site.species.items(), key=lambda item: float(item[1]))[0]
            species.append(dominant)
        frac_coords.append(site.frac_coords)
    return Structure(structure.lattice, species, frac_coords, coords_are_cartesian=False)


def normalize(name: str) -> str:
    return name.lower().replace("’", "'").strip()


def select_prototype(name: str) -> tuple[str, str]:
    n = normalize(name)

    exact_map = {
        "alexandrite": "spinel",
        "chrysoberyl": "spinel",
        "chrysoberyl cat's eye": "spinel",
        "fluorite": "fluorite",
        "color change fluorite": "fluorite",
        "sphalerite": "sphalerite",
        "aragonite": "calcite",
        "ammolite": "calcite",
        "howlite": "calcite",
        "zircon": "zircon",
        "white zircon": "zircon",
        "topaz": "zircon",
        "fancy topaz": "zircon",
        "imperial topaz": "zircon",
        "teal topaz": "zircon",
        "peacock topaz": "zircon",
        "zultanite": "zircon",
        "color change diaspore": "zircon",
        "sphene": "zircon",
        "anatase": "zircon",
        "diamond": "diamond",
        "black diamond": "diamond",
        "corundum": "corundum",
        "ruby": "corundum",
        "sapphire": "corundum",
        "padparadscha": "corundum",
        "spinel": "spinel",
        "nacl": "nacl",
    }
    if n in exact_map:
        return exact_map[n], "exact_or_direct_rule"

    if "herkimer diamond" in n:
        return "quartz", "herkimer_diamond_quartz_variety"

    if "diamond" in n:
        return "diamond", "diamond_keyword"

    if "garnet" in n or n in {
        "andradite",
        "demantoid",
        "grossular",
        "hydrogrossular",
        "uvarovite",
    }:
        return "spinel", "garnet_family_proxy"

    if "tourmaline" in n or n == "indicolite":
        return "quartz", "tourmaline_proxy"

    if n in {
        "beryl",
        "aquamarine",
        "cat's eye aquamarine",
        "emerald",
        "golden beryl",
        "goshenite",
        "heliodor",
        "morganite",
        "maxixe beryl",
    }:
        return "quartz", "beryl_family_proxy"

    if n in {"apatite", "cat's eye apatite"}:
        return "perovskite", "apatite_proxy"

    if n in {"moonstone", "blue moonstone", "cat's eye moonstone", "orthoclase"}:
        return "perovskite", "feldspar_proxy"

    if n in {"azurite", "drusy azurite", "malachite"}:
        return "perovskite", "copper_carbonate_proxy"

    if n in {"covellite", "peacock ore"}:
        return "sphalerite", "sulfide_proxy"

    if n in {"lapis lazuli", "hauyne"}:
        return "nacl", "feldspathoid_proxy"

    if n in {"peridot", "enstatite", "diopside", "hiddenite", "kunzite"}:
        return "spinel", "silicate_chain_proxy"

    if n in {"nephrite", "serpentine", "chrysotile"}:
        return "quartz", "phyllosilicate_proxy"

    if n in {"variscite", "drusy variscite", "turquoise"}:
        return "perovskite", "phosphate_proxy"

    if n in {"hematite", "lepidocrocite"}:
        return "corundum", "iron_oxide_proxy"

    if n in {"thulite", "tanzanite", "idocrase"}:
        return "spinel", "zoisite_vesuvianite_proxy"

    if any(
        token in n
        for token in (
            "opal",
            "obsidian",
            "amber",
            "tektite",
            "coral",
        )
    ):
        return "quartz", "amorphous_or_microcrystalline_proxy"

    if any(
        token in n
        for token in (
            "agate",
            "chalcedony",
            "quartz",
            "amethyst",
            "citrine",
            "ametrine",
            "auralite",
            "jasper",
            "carnelian",
            "sardonyx",
            "bloodstone",
            "aventurine",
            "prasiolite",
            "hawk's eye",
            "pietersite",
            "mookaite",
        )
    ):
        return "quartz", "silica_family"

    return "quartz", "fallback_proxy"


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", normalize(name))
    return slug.strip("_")


def write_outputs(
    names: list[str], prototypes: dict[str, Structure], output_dir: Path
) -> tuple[Path, Counter]:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "gemstone_cif_index.csv"
    proto_counts: Counter = Counter()
    ordered_prototypes = {key: ordered_structure(val) for key, val in prototypes.items()}

    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "gemstone_name",
                "cif_filename",
                "prototype_key",
                "assignment_note",
            ]
        )
        for name in names:
            key, note = select_prototype(name)
            proto_counts[key] += 1
            structure = ordered_prototypes[key]

            filename = f"{slugify(name)}.cif"
            out_path = output_dir / filename
            CifWriter(structure, symprec=None).write_file(str(out_path))

            writer.writerow([name, filename, key, note])

    return index_path, proto_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate one CIF file per gemstone name from a list."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to gemstone names text file (one name per line).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder to write generated CIF files and index CSV.",
    )
    args = parser.parse_args()

    names = read_gemstone_names(args.input)
    prototypes = build_prototypes()
    index_path, counts = write_outputs(names, prototypes, args.output_dir)

    print(f"Input gemstones: {len(names)}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Index CSV: {index_path.resolve()}")
    print("Prototype usage:")
    for key, count in sorted(counts.items(), key=lambda item: item[0]):
        print(f"- {key}: {count}")


if __name__ == "__main__":
    main()
