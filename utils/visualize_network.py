import networkx as nx
import matplotlib.pyplot as plt


def visualize_network(model):

    G = nx.DiGraph()
    G.add_edges_from(model.edges())

    pos = nx.spring_layout(G)

    fig, ax = plt.subplots(figsize=(8,5))

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=2500,
        node_color="lightblue",
        font_size=10,
        ax=ax
    )

    ax.set_title("Bayesian Network Structure")

    return fig
