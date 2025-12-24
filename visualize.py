import torch
import networkx as nx
import matplotlib.pyplot as plt
from data import create_fake_crystal


def visualize_crystal(num_atoms: int = 5):
    data = create_fake_crystal(num_atoms=num_atoms)

    edge_index = data.edge_index
    x = data.x

    G = nx.Graph()

    # Add nodes with atomic number as label
    for i in range(num_atoms):
        G.add_node(i, label=int(x[i].item()))

    # Add edges
    edges = edge_index.t().tolist()
    for src, dst in edges:
        if src < dst:  # avoid duplicate edges
            G.add_edge(src, dst)

    # Draw graph
    pos = nx.spring_layout(G, seed=42)
    labels = nx.get_node_attributes(G, "label")

    nx.draw(
        G,
        pos,
        with_labels=True,
        labels=labels,
        node_color="lightblue",
        node_size=800,
        font_size=10,
        edge_color="gray",
    )

    plt.title(f"Crystal Graph ({num_atoms} atoms)")
    plt.show()


if __name__ == "__main__":
    visualize_crystal(num_atoms=6)
