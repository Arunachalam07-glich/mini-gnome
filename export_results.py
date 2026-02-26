import torch
import csv
from model import MiniGNoME
from data import create_fake_crystal
from paths import MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def export_energy_data(
    min_atoms: int = 2,
    max_atoms: int = 12,
    filename: str = "energy_results.csv",
):
    model = load_model()

    with open(filename, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["num_atoms", "predicted_energy"])

        with torch.no_grad():
            for n in range(min_atoms, max_atoms + 1):
                data = create_fake_crystal(num_atoms=n)
                energy = model(data).item()
                writer.writerow([n, energy])

    print(f"Results saved to {filename}")


if __name__ == "__main__":
    export_energy_data()
