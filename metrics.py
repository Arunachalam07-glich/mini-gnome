import csv
import math
import torch
from model import MiniGNoME
from data import create_fake_crystal
from paths import MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def compute_metrics(csv_file="materials_sample.csv"):
    model = load_model()

    errors = []

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)

        with torch.no_grad():
            for row in reader:
                num_atoms = int(row["num_atoms"])
                true_energy = float(row["formation_energy"])

                data = create_fake_crystal(num_atoms=num_atoms)
                predicted_energy = model(data).item()

                error = predicted_energy - true_energy
                errors.append(error)

    # Metrics
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e ** 2 for e in errors) / len(errors))

    print("Evaluation Metrics:")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")


if __name__ == "__main__":
    compute_metrics()
