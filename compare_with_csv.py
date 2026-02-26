import csv
import torch
from model import MiniGNoME
from data import create_fake_crystal
from paths import MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def compare_predictions(csv_file="materials_sample.csv"):
    model = load_model()

    print("Comparing Mini-GNoME predictions with CSV data:\n")

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)

        with torch.no_grad():
            for row in reader:
                material_id = row["material_id"]
                num_atoms = int(row["num_atoms"])
                true_energy = float(row["formation_energy"])

                data = create_fake_crystal(num_atoms=num_atoms)
                predicted_energy = model(data).item()

                diff = predicted_energy - true_energy

                print(
                    f"{material_id} | atoms={num_atoms} | "
                    f"true={true_energy:.2f} | "
                    f"predicted={predicted_energy:.2f} | "
                    f"diff={diff:.2f}"
                )


if __name__ == "__main__":
    compare_predictions()
