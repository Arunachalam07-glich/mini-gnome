import torch
from model import MiniGNoME
from cif_to_pyg import cif_to_pyg
from paths import MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def predict_energy(model, cif_file):
    data = cif_to_pyg(filename=cif_file, cutoff=3.0)
    with torch.no_grad():
        energy = model(data).item()
    return energy


def compare(cif_a, cif_b):
    model = load_model()

    energy_a = predict_energy(model, cif_a)
    energy_b = predict_energy(model, cif_b)

    print(f"{cif_a} -> Energy = {energy_a:.4f}")
    print(f"{cif_b} -> Energy = {energy_b:.4f}\n")

    if energy_a < energy_b:
        print(f"Result: {cif_a} is predicted to be MORE stable than {cif_b}")
    elif energy_b < energy_a:
        print(f"Result: {cif_b} is predicted to be MORE stable than {cif_a}")
    else:
        print("Result: Both structures have similar stability")


if __name__ == "__main__":
    compare("sample_1.cif", "sample_3.cif")
