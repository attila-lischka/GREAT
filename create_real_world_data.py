import io
import json
import os
import random
import zipfile
from zipfile import BadZipFile

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import requests
import rioxarray
import xarray as xr
from rasterio.io import MemoryFile
from tqdm import tqdm

from energy_estimation import EnergyEstimator, VehicleParameters
from great.utils.constants import (
    NODE_FREQUENCY,
    NODE_INDEX,
    NODE_INDEX_REVERSED,
    OUTPUT_GRAPH_PATH,
    OUTPUT_GRAPH_PATH_GOTHENBURG,
    OUTPUT_GRAPH_PATH_VIENNA,
    POPULATION_DENSITY_PATH,
    POPULATION_DENSITY_PATH_GOTHENBURG,
    POPULATION_DENSITY_PATH_VIENNA,
    TESTING_NODES,
    TRAINING_NODES,
    TRAVEL_DISTANCES,
    VALIDATION_NODES,
)
from sensitive_constants import opentopography_key


def create_graph(save_path, city="sf"):
    # Load Graph

    if city.lower() == "sf":
        G = ox.graph_from_place(
            "san francisco",
            network_type="drive",
            retain_all=False,
            truncate_by_edge=True,
            simplify=True,
        )
    elif city.lower() == "vienna" or city.lower() == "wien":
        G = ox.graph_from_place(
            "Vienna",
            network_type="drive",
            retain_all=False,
            truncate_by_edge=True,
            simplify=True,
        )
    elif city.lower() == "göteborg" or city.lower() == "gothenburg":
        G = ox.graph_from_place(
            "Göteborg",
            network_type="drive",
            retain_all=False,
            truncate_by_edge=True,
            simplify=True,
        )
    else:
        assert False, "Unknown city"

    node_ids = list(G.nodes)
    lats = np.array([G.nodes[n]["y"] for n in node_ids])
    lons = np.array([G.nodes[n]["x"] for n in node_ids])

    south, north = float(lats.min()), float(lats.max())
    west, east = float(lons.min()), float(lons.max())

    url = (
        "https://portal.opentopography.org/API/globaldem"
        f"?demtype=SRTMGL1"
        f"&south={south:.6f}&north={north:.6f}"
        f"&west={west:.6f}&east={east:.6f}"
        "&outputFormat=GTiff"
        f"&API_Key={opentopography_key}"
    )

    response = requests.get(url, timeout=120)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    if "json" in content_type:
        raise RuntimeError(f"OpenTopography error: {response.json()}")

    tif_bytes = None
    try:
        with zipfile.ZipFile(io.BytesIO(response.content)) as dem_zip:
            tif_name = next(
                name for name in dem_zip.namelist() if name.lower().endswith(".tif")
            )
            tif_bytes = dem_zip.read(tif_name)
    except BadZipFile:
        tif_bytes = response.content  # API returned a bare GeoTIFF

    with MemoryFile(tif_bytes) as memfile:
        with memfile.open() as dem_dataset:
            coords = list(zip(lons, lats))
            elev_samples = np.array(
                [sample[0] for sample in dem_dataset.sample(coords)], dtype=float
            )

    for node, elev in zip(node_ids, elev_samples):
        G.nodes[node]["elevation"] = float(elev)

    G = ox.elevation.add_edge_grades(G, add_absolute=True)
    G = ox.add_edge_speeds(G)  # adds edge["speed_kph"]
    G = ox.add_edge_travel_times(G)  # adds edge["travel_time"] in seconds

    # Filter out negativ altitudes
    for n in G.nodes:
        elev = G.nodes[n].get("elevation")
        if elev is None:
            continue
        if elev < 0.0:
            G.nodes[n]["elevation"] = 0.0

    # if you already computed grades and want them consistent, re-run:
    G = ox.elevation.add_edge_grades(G, add_absolute=True)

    nodes, _ = ox.graph_to_gdfs(G)

    if city.lower() == "sf":
        raster = rioxarray.open_rasterio(POPULATION_DENSITY_PATH)
    elif city.lower() == "vienna" or city.lower() == "wien":
        raster = rioxarray.open_rasterio(POPULATION_DENSITY_PATH_VIENNA)
    elif city.lower() == "göteborg" or city.lower() == "gothenburg":
        raster = rioxarray.open_rasterio(POPULATION_DENSITY_PATH_GOTHENBURG)
    else:
        assert False, "Unknown city"

    pop_array = raster.squeeze()

    pop = pop_array.rio.reproject("EPSG:4326")

    # Build xarray DataArray of node coordinates
    lons = xr.DataArray(nodes["x"].values, dims="points")
    lats = xr.DataArray(nodes["y"].values, dims="points")

    # Sample population at each node
    sampled = pop.sel(x=lons, y=lats, method="nearest")

    # Convert to NumPy
    pop_values = sampled.values

    nodata = pop.rio.nodata
    if nodata is not None:
        pop_values = np.where(pop_values == nodata, 0, pop_values)

    nodes["population"] = pop_values

    # Push back into the graph
    for node_id, value in zip(nodes.index, nodes["population"]):
        G.nodes[node_id]["population"] = max(1, float(value))

    ox.save_graphml(G, filepath=save_path)
    print(f"Elevation enhanced graph saved to {save_path}")


def create_uber_nodes(uber_raw_read_path, uber_nodes_save_path):
    uber_data = pd.read_csv(uber_raw_read_path, sep="\t")

    pickup_dropoff_locations = list(
        zip(uber_data["pickup_lat"], uber_data["pickup_lon"])
    ) + list(zip(uber_data["dropoff_lat"], uber_data["dropoff_lon"]))

    pickup_dropoff_nodes = list()
    for tup in tqdm(list(pickup_dropoff_locations)):
        nearest_node = ox.distance.nearest_nodes(G, tup[1], tup[0], return_dist=False)
        pickup_dropoff_nodes.append(nearest_node)

    with open(uber_nodes_save_path, "w") as f:
        for x in sorted(pickup_dropoff_nodes):
            f.write(f"{x}\n")


def read_uber_nodes(path):
    with open(path) as f:
        node_set = [int(line.strip()) for line in f if line.strip()]
    return node_set


if __name__ == "__main__":
    if os.path.isfile(OUTPUT_GRAPH_PATH_GOTHENBURG):
        print("SF graph already exists, no generation necessary")
    else:
        create_graph(OUTPUT_GRAPH_PATH_GOTHENBURG, city="gothenburg")

    if os.path.isfile(OUTPUT_GRAPH_PATH_VIENNA):
        print("Vienna graph already exists, no generation necessary")
    else:
        create_graph(OUTPUT_GRAPH_PATH_VIENNA, city="vienna")

    if os.path.isfile(OUTPUT_GRAPH_PATH):
        print("SF graph already exists, no generation necessary")
    else:
        create_graph(OUTPUT_GRAPH_PATH)

    G = ox.load_graphml(OUTPUT_GRAPH_PATH)

    if not os.path.isfile(NODE_FREQUENCY):
        occurence_dict = dict()
        for node in list(G.nodes):
            occurence_dict[node] = max(
                1, int(round(float(G.nodes[node]["population"]), 0))
            )

        with open(NODE_FREQUENCY, "w") as f:
            json.dump(occurence_dict, f, indent=4)

    if not os.path.isfile(NODE_INDEX) or not os.path.isfile(NODE_INDEX_REVERSED):
        nodes = list(G.nodes)
        node_index = {i: nodes[i] for i in range(len(nodes))}
        reverse_index = {nodes[i]: i for i in range(len(nodes))}
        with open(NODE_INDEX, "w") as f:
            json.dump(node_index, f, indent=4)

        with open(NODE_INDEX_REVERSED, "w") as f:
            json.dump(reverse_index, f, indent=4)
        assert len(reverse_index) == len(node_index)
    else:
        nodes = list(G.nodes)
        with open(NODE_INDEX, "r") as f:
            node_index = json.load(f)
        node_index = {int(k): v for k, v in node_index.items()}
        with open(NODE_INDEX_REVERSED, "r") as f:
            reverse_index = json.load(f)
        reverse_index = {int(k): v for k, v in reverse_index.items()}
        assert len(nodes) == len(node_index)
        assert len(reverse_index) == len(node_index)
        assert set(nodes) == set(reverse_index.keys())

    if (
        not os.path.isfile(TRAINING_NODES)
        or not os.path.isfile(VALIDATION_NODES)
        or not os.path.isfile(TESTING_NODES)
    ):
        random.seed(1234)
        nodes_random = random.sample(nodes, len(nodes))
        frac_train = int(0.7 * len(nodes))
        frac_val = int(0.15 * len(nodes))

        training_nodes = nodes_random[0:frac_train]
        validation_nodes = nodes_random[frac_train : frac_train + frac_val]
        test_nodes = nodes_random[frac_train + frac_val :]

        with open(TRAINING_NODES, "w") as f:
            for x in sorted(training_nodes):
                f.write(f"{x}\n")

        with open(VALIDATION_NODES, "w") as f:
            for x in sorted(validation_nodes):
                f.write(f"{x}\n")

        with open(TESTING_NODES, "w") as f:
            for x in sorted(test_nodes):
                f.write(f"{x}\n")

    params = VehicleParameters()  # Uses default values
    estimator = EnergyEstimator(params)

    if not os.path.isfile(TRAVEL_DISTANCES):
        distance_matrix = np.zeros((len(nodes), len(nodes)), dtype=float)
        for source in tqdm(list(G.nodes)):
            times_dict, path_dict = nx.single_source_dijkstra(
                G, source, weight="travel_time"
            )
            index_source = reverse_index[source]
            for target in path_dict:
                index_target = reverse_index[target]
                if source == target:
                    energy_kwh = 0
                else:
                    path = path_dict[target]
                    time = times_dict[target]
                    energy_kwh, total_distance = estimator.get_energyConsumption(
                        G, path, time
                    )

                distance_matrix[index_source, index_target] = energy_kwh

        np.savez_compressed(TRAVEL_DISTANCES, distance_matrix)
    else:
        data = np.load(TRAVEL_DISTANCES)
        distance_matrix = data["arr_0"]

    # print(distance_matrix.shape)
    # print(distance_matrix.min())
    # print(len(G.nodes))

    # def has_negative_cycle_fw(dist):
    #     n = len(dist)

    #     for k in tqdm(range(n)):
    #         for i in range(n):
    #             for j in range(n):
    #                 dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])

    #     for i in range(n):
    #         if dist[i][i] < 0:
    #             return True

    #     return False
    # print(has_negative_cycle_fw(distance_matrix))

    # idx = np.unravel_index(np.argmin(distance_matrix), distance_matrix.shape) # np.unravel_index(np.argmax(distance_matrix), distance_matrix.shape)

    # time, path = nx.single_source_dijkstra(G, source=node_index[idx[0]], target=node_index[idx[1]], weight="travel_time")

    # print(path)
    # print(node_index[idx[0]])
    # print(node_index[idx[1]])
    # print(distance_matrix[idx])
    # import matplotlib.pyplot as plt
    # fig, ax = ox.plot_graph_route(
    #     G,
    #     path,
    #     route_linewidth=4,
    #     node_size=0,
    #     bgcolor="white"
    # )

    # plt.show()

    # # total length in meters
    # total_meters = sum(
    #     G[u][v][0]["length"] for u, v in zip(path[:-1], path[1:])
    # )

    # print(f"{total_meters:.1f} meters")
