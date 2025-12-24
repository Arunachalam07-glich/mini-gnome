import torch
import torch.nn as nn
from model import MiniGNoME
from cif_to_pyg import cif_to_pyg

# Small multi-structure "dataset"
DATASET = {
    "sample_1.cif": -5.0,
    "sample_2.cif": -8.0,
    "sample_3.cif": -12.0,
}


def train(epochs: int = 300):
    model = MiniGNoME()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    model.train()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0

        for cif_file, target_energy in DATASET.items():
            data = cif_to_pyg(filename=cif_file, cutoff=3.0)

            prediction = model(data)
            target = torch.tensor([[target_energy]], dtype=torch.float)

            loss = loss_fn(prediction, target)
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if epoch % 50 == 0:
            avg_loss = total_loss / len(DATASET)
            print(f"Epoch {epoch} | Avg Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "mini_gnome.pth")
    print("Multi-structure model saved as mini_gnome.pth")


if __name__ == "__main__":
    train()
