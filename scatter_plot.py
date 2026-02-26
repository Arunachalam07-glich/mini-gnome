import csv
import torch
import matplotlib.pyplot as plt
from model import MiniGNoME
from data import create_fake_crystal
from paths import MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def plot_predicted_vs_true(csv_file="materials_sample.csv"):
    model = load_model()

    true_energies = []
    predicted_energies = []

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)

        with torch.no_grad():
            for row in reader:
                num_atoms = int(row["num_atoms"])
                true_energy = float(row["formation_energy"])

                data = create_fake_crystal(num_atoms=num_atoms)
                predicted_energy = model(data).item()

                true_energies.append(true_energy)
                predicted_energies.append(predicted_energy)

    # Scatter plot
    plt.scatter(true_energies, predicted_energies)
    min_e = min(true_energies + predicted_energies)
    max_e = max(true_energies + predicted_energies)

    # Perfect prediction line
    plt.plot([min_e, max_e], [min_e, max_e], linestyle="--")

    plt.xlabel("True Energy")
    plt.ylabel("Predicted Energy")
    plt.title("Predicted vs True Energy")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    plot_predicted_vs_true()
