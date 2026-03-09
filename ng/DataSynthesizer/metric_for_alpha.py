import concurrent.futures
import matplotlib.pyplot as plt
import networkx as nx
from sympy import GF
from collections import Counter
from ng.DataSynthesizer.DataDescriber import DataDescriber
import warnings
warnings.filterwarnings("ignore")

class CorrIdentifier:

    def __init__(self, dataset, cat_attrs={}, bn_degree=0):
        self.mode = 'correlated_attribute_mode'
        self.input_data = dataset
        self.threshold_value = 50
        self.categorical_attributes = cat_attrs
        self.degree_of_bayesian_network = bn_degree
        self.describer = DataDescriber(category_threshold=self.threshold_value)

    def get_bayesian_network(self, epsilon=1.0):
        self.describer.describe_dataset_in_correlated_attribute_mode(
            dataset_file=self.input_data,
            epsilon=epsilon,
            k=self.degree_of_bayesian_network,
            attribute_to_is_categorical=self.categorical_attributes
        )
        return self.describer.bayesian_network


def analyze_dataset(TXT_DATASET_PATH, DEGREE=3, num_attributes=12):
    print(f"\n=== Running analysis for {TXT_DATASET_PATH} ===")

    ci = CorrIdentifier(TXT_DATASET_PATH, bn_degree=DEGREE)
    bn = ci.get_bayesian_network(epsilon=1.0)

    G = nx.DiGraph()
    G.add_nodes_from([str(i) for i in range(num_attributes)])
    for node, parents in bn:
        for p in parents:
            G.add_edge(p, node)

    num_edges = G.number_of_edges()
    possible_edges = num_attributes * (num_attributes - 1)
    edge_density = num_edges / possible_edges
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())
    avg_in = sum(in_degrees.values()) / num_attributes
    avg_out = sum(out_degrees.values()) / num_attributes
    normalized_avg_in = avg_in / (num_attributes - 1)
    normalized_avg_out = avg_out / (num_attributes - 1)

    reachable_pairs = sum(len(nx.descendants(G, n)) for n in G.nodes)
    reachability_ratio = reachable_pairs / (num_attributes * (num_attributes - 1))

    if nx.is_weakly_connected(G):
        avg_shortest_path = nx.average_shortest_path_length(G.to_undirected())
    else:
        components = list(nx.weakly_connected_components(G))
        subgraphs = [G.subgraph(c).to_undirected() for c in components if len(c) > 1]
        avg_shortest_path = (
            sum(nx.average_shortest_path_length(sg) for sg in subgraphs) / len(subgraphs)
            if subgraphs else 0
        )

    scc = list(nx.strongly_connected_components(G))
    largest_scc_ratio = max(len(c) for c in scc) / num_attributes

    total_corr_proxy = (2 * num_edges / (num_attributes * (num_attributes - 1))) * (1 / (avg_shortest_path + 1))

    try:
        spectral_connectivity = nx.algebraic_connectivity(G.to_undirected())
    except nx.NetworkXError:
        spectral_connectivity = 0.0

    correlation_index = (
        0.5 * reachability_ratio +
        0.3 * edge_density +
        0.1 * normalized_avg_in +
        0.1 * normalized_avg_out
    )

    print(f"Metrics: {TXT_DATASET_PATH}")
    print(f"Edges: {num_edges}")
    print(f"Edge density: {edge_density:.3f}")
    print(f"Avg in-degree (norm): {normalized_avg_in:.3f}")
    print(f"Avg out-degree (norm): {normalized_avg_out:.3f}")
    print(f"Reachability ratio: {reachability_ratio:.3f}")
    print(f"Avg shortest path: {avg_shortest_path:.3f}")
    print(f"Largest SCC ratio: {largest_scc_ratio:.3f}")
    print(f"Spectral connectivity: {spectral_connectivity:.4f}")
    print(f"Total correlation proxy: {total_corr_proxy:.4f}")
    print(f"Overall correlation index: {correlation_index:.3f}\n")

    return TXT_DATASET_PATH, correlation_index, total_corr_proxy, spectral_connectivity


if __name__ == "__main__":
    TXT_DATASET_PATHS = [
        "adult32k.txt",
        "bfive12b_study.txt",
        "ipums12b_study.txt",
        "loan12b_study.txt"
    ]

    DEGREE = 3
    num_attributes = 12

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(analyze_dataset, path, DEGREE, num_attributes)
            for path in TXT_DATASET_PATHS
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                dataset, corr_index, total_corr, spectral_conn = future.result()
                results.append((dataset, corr_index, total_corr, spectral_conn))
            except Exception as e:
                print(f"⚠️ Error processing dataset: {e}")

    results.sort(key=lambda x: TXT_DATASET_PATHS.index(x[0]))

    datasets = [r[0] for r in results]
    corr_indices = [r[1] for r in results]
    total_corrs = [r[2] for r in results]
    spectral_conns = [r[3] for r in results]

    # === Combined Plot ===
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Correlation Structure Metrics per Dataset", fontsize=15)

    # Plot 1: Overall Correlation Index
    axes[0].bar(datasets, corr_indices, color="#4C72B0")
    axes[0].set_yscale('log')
    axes[0].set_title("Overall Correlation Index")
    axes[0].set_ylabel("Value (log scale)")
    axes[0].grid(True, which="both", ls="--", lw=0.6)

    # Plot 2: Total Correlation Proxy
    axes[1].bar(datasets, total_corrs, color="#55A868")
    axes[1].set_yscale('log')
    axes[1].set_title("Total Correlation Proxy")
    axes[1].grid(True, which="both", ls="--", lw=0.6)

    # Plot 3: Spectral Connectivity
    axes[2].bar(datasets, spectral_conns, color="#C44E52")
    axes[2].set_yscale('log')
    axes[2].set_title("Spectral Connectivity (λ₂)")
    axes[2].grid(True, which="both", ls="--", lw=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout to fit title
    plt.show()
