import torch
from model import MiniGNoME
from cif_to_pyg import cif_to_pyg
from paths import DEFAULT_SAMPLE_CIF, MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def predict_cif(filename=DEFAULT_SAMPLE_CIF, runs=10):
    model = load_model()
    energies = []

    data = cif_to_pyg(filename=filename, cutoff=3.0)

    with torch.no_grad():
        for _ in range(runs):
            energy = model(data).item()
            energies.append(energy)

    mean_energy = sum(energies) / len(energies)
    variance = sum((e - mean_energy) ** 2 for e in energies) / len(energies)
    std_dev = variance ** 0.5

    print(f"Prediction results for {filename}")
    print(f"Mean energy = {mean_energy:.4f}")
    print(f"Std dev     = {std_dev:.4f}")


if __name__ == "__main__":
    predict_cif()
