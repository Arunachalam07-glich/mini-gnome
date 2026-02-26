import torch
import re
from model import MiniGNoME
from data import create_fake_crystal
from paths import MODEL_PATH


def load_model():
    model = MiniGNoME()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def extract_number(text: str):
    """
    Extract the first number from user input.
    """
    match = re.search(r"\d+", text)
    if match:
        return int(match.group())
    return None


def interpret_energy(energy_value: float) -> str:
    """
    Simple scientific interpretation of energy.
    """
    if energy_value < -10:
        return "This suggests a relatively stable structure."
    elif energy_value < 0:
        return "This suggests moderate stability."
    else:
        return "This structure may be unstable."


def predict_with_confidence(model, num_atoms: int, samples: int = 10):
    """
    Predict energy multiple times to estimate uncertainty.
    """
    energies = []

    with torch.no_grad():
        for _ in range(samples):
            data = create_fake_crystal(num_atoms=num_atoms)
            energy = model(data).item()
            energies.append(energy)

    mean_energy = sum(energies) / len(energies)
    variance = sum((e - mean_energy) ** 2 for e in energies) / len(energies)
    std_dev = variance ** 0.5

    return mean_energy, std_dev


def chat():
    model = load_model()
    print("Mini-GNoME loaded")
    print("Examples you can try:")
    print("- 5")
    print("- predict energy for 7 atoms")
    print("- energy 10")
    print("- atoms 6")
    print("Type 'exit' to quit\n")

    while True:
        user_input = input("You: ").lower()

        if user_input == "exit":
            print("Mini-GNoME: Goodbye")
            break

        num_atoms = extract_number(user_input)

        if num_atoms is None:
            print("Mini-GNoME: I couldn't find the number of atoms.\n")
            continue

        mean_energy, confidence = predict_with_confidence(
            model, num_atoms=num_atoms, samples=10
        )

        explanation = interpret_energy(mean_energy)

        print(
            f"Mini-GNoME: Predicted energy for {num_atoms} atoms = {mean_energy:.4f}"
        )
        print(f"Mini-GNoME: Confidence (+/- std dev) = {confidence:.4f}")
        print(f"Mini-GNoME: {explanation}\n")


if __name__ == "__main__":
    chat()
