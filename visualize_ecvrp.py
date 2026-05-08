import matplotlib.pyplot as plt
import networkx as nx
import osmnx as ox

from great.utils.constants import (
    OUTPUT_GRAPH_PATH,
    OUTPUT_GRAPH_PATH_GOTHENBURG,
    OUTPUT_GRAPH_PATH_VIENNA,
)


def compress_zeros(nums):
    result = []
    prev_zero = False

    for n in nums:
        if n == 0:
            if not prev_zero:
                result.append(0)
            prev_zero = True
        else:
            result.append(n)
            prev_zero = False

    return result


def visualize_SF(depots, chargers, customer_nodes, demands, tour, save_path, city="SF"):
    """
    Visualize a San Francisco road graph with depots, served/unserved customers,
    and vehicle routes.

    Parameters
    ----------
    graph : networkx.MultiDiGraph
        OSMnx driving graph of San Francisco.
    depots : list
        Node IDs representing depot locations.
    nodes_served : list
        Customer node IDs that were visited.
    nodes_unserved : list
        Customer node IDs that were not visited.
    demands : list
        For each customer there is a demand
    tour : list
        The order of in which the nodes are visited
    """
    if city == "SF":
        graph = ox.load_graphml(OUTPUT_GRAPH_PATH)
    elif city == "Vienna":
        graph = ox.load_graphml(OUTPUT_GRAPH_PATH_VIENNA)
    elif city == "Gothenburg":
        graph = ox.load_graphml(OUTPUT_GRAPH_PATH_GOTHENBURG)
    else:
        assert False, "Unknown city"
    tour = compress_zeros(tour)

    total_nodes = depots + chargers + customer_nodes
    result = []
    current = []

    for x in tour:
        if x == 0:
            if current:  # avoid empty chunks if you want
                result.append(current)
                current = []
        else:
            current.append(x)

    # append last chunk
    if current:
        result.append(current)

    vehicle_tours = dict()
    for i, elem in enumerate(result):
        total = [0] + elem + [0]
        translated = [total_nodes[x] for x in total]

        route_total = []
        for j in range(1, len(translated)):
            prior = translated[j - 1]
            curr = translated[j]
            if prior == curr:
                continue
            else:
                route = nx.shortest_path(graph, prior, curr, weight="travel_time")
                for k in range(0, len(route)):
                    _curr = route[k]
                    route_total.append(_curr)
        vehicle_tours[i] = route_total

    demand_dict = dict()
    for elem in set(demands):
        demand_dict[elem] = list()

    assert len(customer_nodes) == len(demands)
    for node, dem in zip(customer_nodes, demands):
        demand_dict[dem].append(node)

    # Extract node coordinates from OSMnx graph
    x = {n: graph.nodes[n]["x"] for n in graph.nodes}
    y = {n: graph.nodes[n]["y"] for n in graph.nodes}

    fig, ax = plt.subplots(figsize=(12, 12))

    # Plot all graph nodes (non-customer nodes appear gray)
    ax.scatter(
        list(x.values()),
        list(y.values()),
        s=5,
        c="lightgray",
        alpha=0.6,
        label="Road Network Node",
    )

    # Harmonious demand colors (9 demand types)
    demand_colors = [
        "#1F77B4",  # blue
        "#FF7F0E",  # orange
        "#2CA02C",  # green
        "#D62728",  # red
        "#9467BD",  # purple
        "#17BECF",  # cyan
        "#BCBD22",  # olive
        "#E377C2",  # pink
        "#8C564B",  # brown
    ]

    unique_demands = sorted(demand_dict.keys())
    demand_color_map = {
        d: demand_colors[i % len(demand_colors)] for i, d in enumerate(unique_demands)
    }
    # ------------------------------------------------------------------

    # Plot customers grouped by demand and visit status
    for d, nodes in demand_dict.items():
        # Served → circles
        served_nodes = [n for n in nodes if n in customer_nodes]
        if served_nodes:
            ax.scatter(
                [x[n] for n in served_nodes],
                [y[n] for n in served_nodes],
                c=demand_color_map[d],
                s=70,
                marker="o",
                edgecolor="black",
                linewidth=0.8,
                label=f"Demand {d}",
                zorder=5,
            )

    # Plot depots
    if depots:
        ax.scatter(
            [x[n] for n in depots],
            [y[n] for n in depots],
            c="#4c72b0",
            s=80,
            marker="s",
            edgecolor="black",
            linewidth=1.2,
            label="Depot",
            zorder=6,
        )

    if chargers:
        ax.scatter(
            [x[n] for n in chargers],
            [y[n] for n in chargers],
            c="#405628",
            s=80,
            marker="^",
            edgecolor="black",
            linewidth=1.2,
            label="Charger",
            zorder=6,
        )

    # Plot each vehicle's route
    colors = plt.cm.tab20.colors
    for i, (veh, tour) in enumerate(vehicle_tours.items()):
        if len(tour) < 2:
            continue

        route_color = colors[i % len(colors)]
        # Draw segments between consecutive nodes
        for u, v in zip(tour[:-1], tour[1:]):
            ax.plot(
                [x[u], x[v]],
                [y[u], y[v]],
                color=route_color,
                linewidth=2.2,
                alpha=0.9,
                label=f"Subtour {veh + 1}"
                if ax.get_legend_handles_labels()[1].count(f"Subtour {veh + 1}") == 0
                else "",
                zorder=4,
            )
    if city == "SF":
        ax.set_title("San Francisco Vehicle Routing Visualization")
    elif city == "Vienna":
        ax.set_title("Vienna Vehicle Routing Visualization")
    elif city == "Gothenburg":
        ax.set_title("Gothenburg Vehicle Routing Visualization")
    else:
        assert False, "Unknown city"
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower right", markerscale=1.5, frameon=True)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    # Clear / close figure
    plt.close(fig)


if __name__ == "__main__":
    # import random

    import numpy as np
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import to_dense_adj, to_dense_batch

    from great.dataset.dataset import GREATRLDataset
    from great.utils.tour_wrapper import (  # get_EA4OP_results_op,; get_hgs_results_dists_cvrp,; get_lkh_results_dists,,
        get_hgs_results_dists_cvrp,
    )

    G = ox.load_graphml(OUTPUT_GRAPH_PATH)

    data = GREATRLDataset(
        data_dist="SF",
        problem="ECVRP",
        dataset_size=2,
        instance_size=100,
        seed=0,
        set_type="train",
        save_processed_data=False,
    )

    loader = DataLoader(data, batch_size=5)

    for data in loader:
        dists = to_dense_adj(data.edge_index, data.batch, data.edge_attr)[
            :, :, :, 0
        ]  # B x (N+1) x (N+1)
        demands = to_dense_adj(data.edge_index, data.batch, data.edge_attr)[
            :, :, :, -1
        ]  # B x (N+1) x (N+1)

        demands = demands[:, :1, :].squeeze() * 50

        x, _ = to_dense_batch(data.x, data.batch)
        nodes = x.numpy().tolist()

        depot = [nodes[0][0]]
        chargers = nodes[0][1:6]
        customers = nodes[0][6:]

        demands = demands[0][6:].numpy().tolist()
        demands = [int(d) for d in demands]

        # dummy_tour = random.sample(range(106), 106)

        # dummy_tour.insert(16, 0)
        # dummy_tour.insert(80, 0)
        # dummy_tour.insert(46, 0)
        # dummy_tour.insert(60, 0)
        # dummy_tour.insert(100, 0)
        # dummy_tour = [0] + dummy_tour + [0]

        d = dists[0].numpy()

        idx = np.r_[0, np.arange(6, d.shape[0])]

        # extract submatrix
        subD = d[np.ix_(idx, idx)]

        # gurobi_tour, length = solve_cvrp_100(subD, np.array([0] + demands), 50, 30)#get_lkh_results_dists_cvrp(subD, [0] + demands, 50, False, 10)
        # tours = []
        # for t in gurobi_tour:
        #     tours.extend(t)

        # lkh = [0] + lkh + [0]

        # min_val = np.min(d)

        # d += np.abs(min_val)

        # np.fill_diagonal(d, 0)

        hgs = get_hgs_results_dists_cvrp(subD, [0] + demands, 50, False)

        # tours = [x + 5 if x != 0 else x for x in tours]

        hgs = [x + 5 if x != 0 else x for x in hgs]
        # visualize_SF(
        #     depot, chargers, customers, demands, tour=tours, save_path="test1.png"
        # )

        visualize_SF(
            depot, chargers, customers, demands, tour=hgs, save_path="test2.png"
        )

        # energy_consumed = 0
        # for i in range(len(tours)-1):
        #     energy_consumed += d[tours[i], tours[i+1]]
        # print(f"Consumption Gurobi: {round(energy_consumed, 2)}")

        energy_consumed = 0
        for i in range(len(hgs) - 1):
            energy_consumed += d[hgs[i], hgs[i + 1]]
        print(f"Consumption HGS: {round(energy_consumed, 2)}")
        assert False
