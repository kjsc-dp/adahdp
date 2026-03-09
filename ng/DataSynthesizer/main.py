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

        # An attribute is categorical if its domain size is less than this threshold.
        # Here modify the threshold to adapt to the domain size of "education" (which is 14 in input dataset).
        self.threshold_value = 50

        # specify categorical attributes
        self.categorical_attributes = cat_attrs

        # The maximum number of parents in Bayesian network, i.e., the maximum number of incoming edges.
        self.degree_of_bayesian_network = bn_degree

        self.describer = DataDescriber(category_threshold=self.threshold_value)

    def get_bayesian_network(self, epsilon=1.0):
        self.describer.describe_dataset_in_correlated_attribute_mode(dataset_file=self.input_data,
                                                                     epsilon=epsilon,
                                                                     k=self.degree_of_bayesian_network,
                                                                     attribute_to_is_categorical=self.categorical_attributes)

        return self.describer.bayesian_network



if __name__ == '__main__':
    #TXT_DATASET_PATH = "adult32k.txt"
    TXT_DATASET_PATH = "bfive12b_study.txt"
    #TXT_DATASET_PATH = "ipums12b_study.txt"
    #TXT_DATASET_PATH = "loan12b_study.txt"
    DEGREE = 3
    num_attributes = 12
    ci = CorrIdentifier(TXT_DATASET_PATH, bn_degree=DEGREE)
    bn = ci.get_bayesian_network(epsilon=0.1)
    # for c, p in bn:
    #     print("{} {}".format(c, p))
    # print(bn)

    # Build a directed graph
    G = nx.DiGraph()
    G.add_nodes_from([str(i) for i in range(num_attributes)])

    # Add directed edges from parents -> node
    for node, parents in bn:
        for p in parents:
            G.add_edge(p, node)

    # --- Metrics ---

    # Number of edges and edge density
    num_edges = G.number_of_edges()
    possible_edges = num_attributes * (num_attributes - 1)
    edge_density = num_edges / possible_edges

    # Average in-degree and out-degree (normalized)
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())
    avg_in = sum(in_degrees.values()) / num_attributes
    avg_out = sum(out_degrees.values()) / num_attributes
    normalized_avg_in = avg_in / (num_attributes - 1)
    normalized_avg_out = avg_out / (num_attributes - 1)

    # Reachability ratio (fraction of reachable pairs)
    reachable_pairs = 0
    for n in G.nodes:
        reachable_pairs += len(nx.descendants(G, n))
    reachability_ratio = reachable_pairs / (num_attributes * (num_attributes - 1))

    # Average shortest path length (only for weakly connected parts)
    if nx.is_weakly_connected(G):
        avg_shortest_path = nx.average_shortest_path_length(G.to_undirected())
    else:
        components = list(nx.weakly_connected_components(G))
        subgraphs = [G.subgraph(c).to_undirected() for c in components if len(c) > 1]
        if subgraphs:
            avg_shortest_path = sum(nx.average_shortest_path_length(sg) for sg in subgraphs) / len(subgraphs)
        else:
            avg_shortest_path = 0

    # Strongly connected components ratio
    scc = list(nx.strongly_connected_components(G))
    largest_scc_ratio = max(len(c) for c in scc) / num_attributes

    # --- Print results ---
    print("=== Bayesian Network Correlation Metrics ===")
    print(f"Number of edges: {num_edges}")
    print(f"Edge density: {edge_density:.3f}")
    print(f"Average in-degree (normalized): {normalized_avg_in:.3f}")
    print(f"Average out-degree (normalized): {normalized_avg_out:.3f}")
    print(f"Reachability ratio: {reachability_ratio:.3f}")   # Indirect dependency potential Strong global correlation
    print(f"Average shortest path length: {avg_shortest_path:.3f}")
    print(f"Largest strongly connected component ratio: {largest_scc_ratio:.3f}")

    # Composite correlation index (weighted average)
    correlation_index = (
            0.5 * reachability_ratio +
            0.3 * edge_density +
            0.1 * normalized_avg_in +
            0.1 * normalized_avg_out# +
            #0.1 * largest_scc_ratio
    )
    print(f"\nOverall correlation index: {correlation_index:.3f}")































    # attr_group_list = []
    # for c, parents in bn:
    #     if len(parents) == 0:
    #         attr_group_list.append([c])
    #     else:
    #         for p in parents:
    #             a1 = c
    #             a2 = p
    #             l = [a1, a2]
    #             l.sort()
    #             attr_group_list.append(l)
    #
    # # Create an undirected graph
    # G = nx.Graph()
    #
    # # Add edges from your list
    # G.add_edges_from(attr_group_list)
    #
    # # --- Metrics ---
    #
    # # 1️⃣ Graph Density
    # density = nx.density(G)
    #
    # # 2️⃣ Average Degree (normalized)
    # degrees = dict(G.degree())
    # avg_degree = sum(degrees.values()) / num_attributes
    # max_possible_degree = num_attributes - 1
    # normalized_avg_degree = avg_degree / max_possible_degree
    #
    # # 3️⃣ Average Clustering Coefficient
    # avg_clustering = nx.average_clustering(G)
    #
    # # 4️⃣ Largest Connected Component Ratio
    # components = sorted(nx.connected_components(G), key=len, reverse=True)
    # largest_component_ratio = len(components[0]) / num_attributes
    #
    # # --- Print results ---
    # print(f"Number of edges: {G.number_of_edges()}")
    # print(f"Graph density: {density:.3f}")
    # print(f"Average degree (normalized): {normalized_avg_degree:.3f}")
    # print(f"Average clustering coefficient: {avg_clustering:.3f}")
    # print(f"Largest connected component ratio: {largest_component_ratio:.3f}")
    #
    # # Optionally, combine into a single “correlation index”
    # # (simple weighted average of all four)
    # correlation_index = (density + normalized_avg_degree + avg_clustering + largest_component_ratio) / 4
    # print(f"\nOverall correlation index: {correlation_index:.3f}")
