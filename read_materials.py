import csv


def read_materials(filename="materials_sample.csv"):
    materials = []

    with open(filename, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            material = {
                "id": row["material_id"],
                "num_atoms": int(row["num_atoms"]),
                "energy": float(row["formation_energy"]),
            }
            materials.append(material)

    return materials


if __name__ == "__main__":
    data = read_materials()
    for m in data:
        print(
            f"Material {m['id']} | atoms={m['num_atoms']} | energy={m['energy']}"
        )
