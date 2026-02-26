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


def plot_energy_vs_atoms(min_atoms=2, max_atoms=12):
    model = load_model()

    atom_counts = []
    energies = []

    with torch.no_grad():
        for n in range(min_atoms, max_atoms + 1):
            data = create_fake_crystal(num_atoms=n)
            energy = model(data).item()
            atom_counts.append(n)
            energies.append(energy)

    plt.plot(atom_counts, energies, marker="o")
    plt.xlabel("Number of atoms")
    plt.ylabel("Predicted energy")
    plt.title("Predicted Energy vs Number of Atoms")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    plot_energy_vs_atoms()
