import os

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.path.join(FILE_PATH, "../../")  # path of the GREAT folder

# location where LKH code is located, needs to be adjusted depending on the machine
# if needed, download code from here: http://webhotel4.ruc.dk/~keld/research/LKH/
# the LKH code in this location has been adjusted to only generate the candidate sets and not compute actual TSP tours (--> faster)
LKH_CANDIDATE_PATH = os.path.join(BASE_PATH, "../candidate_wrapper")

# location where LKH code is located, needs to be adjusted depending on the machine
# if needed, download code from here: http://webhotel4.ruc.dk/~keld/research/LKH/
LKH_SOLVER_PATH = os.path.join(BASE_PATH, "../lkh_wrapper")
LKH_SOLVER_PATH_CVRP = os.path.join(BASE_PATH, "../lkh_wrapper_cvrp")


# data path (where data shall be stored and loaded from)
DATA_PATH = os.path.join(BASE_PATH, "great/dataset/data")
TEST_DATA_PATH = os.path.join(DATA_PATH, "test_data")
TEST_DATA_LOAD_PATH = os.path.join(BASE_PATH, "final_models/TSP_RL")
TRAINING_NODES = os.path.join(DATA_PATH, "training_nodes.txt")
VALIDATION_NODES = os.path.join(DATA_PATH, "validation_nodes.txt")
TESTING_NODES = os.path.join(DATA_PATH, "testing_nodes.txt")
TRAVEL_DISTANCES = os.path.join(DATA_PATH, "node_travel_times.npz")
NODE_INDEX = os.path.join(DATA_PATH, "node_index.json")
NODE_INDEX_REVERSED = os.path.join(DATA_PATH, "node_index_reversed.json")
NODE_FREQUENCY = os.path.join(DATA_PATH, "node_frequency.json")
OUTPUT_GRAPH_PATH = os.path.join(DATA_PATH, "output.graphml")
OUTPUT_GRAPH_PATH_VIENNA = os.path.join(DATA_PATH, "output_vienna.graphml")
OUTPUT_GRAPH_PATH_GOTHENBURG = os.path.join(DATA_PATH, "output_gothenburg.graphml")
POPULATION_DENSITY_PATH = os.path.join(
    DATA_PATH, "GHS_POP_E2030_GLOBE_R2023A_54009_100_V1_0_R5_C8.tif"
)  # https://human-settlement.emergency.copernicus.eu/download.php?ds=pop
POPULATION_DENSITY_PATH_VIENNA = os.path.join(
    DATA_PATH, "GHS_POP_E2030_GLOBE_R2023A_54009_100_V1_0_R4_C20.tif"
)  # https://human-settlement.emergency.copernicus.eu/download.php?ds=pop
POPULATION_DENSITY_PATH_GOTHENBURG = os.path.join(
    DATA_PATH, "GHS_POP_E2030_GLOBE_R2023A_54009_100_V1_0_R3_C19.tif"
)  # https://human-settlement.emergency.copernicus.eu/download.php?ds=pop

# model path (where shall trained models be saved?)
MODEL_PATH = os.path.join(BASE_PATH, "models")

# final model path (there the trained models are saved that we ship with the repository)
FINAL_MODEL_PATH = os.path.join(BASE_PATH, "final_models")

# config paths for the different "main" scripts using hydra
BENCHMARKING_RL_CONFIGS_PATH = os.path.join(BASE_PATH, "final_models/configs")
BENCHMARKING_SL_CONFIGS_PATH = os.path.join(BASE_PATH, "final_models/TSP_SL_TOUR")
TRAIN_CONFIG_PATH = os.path.join(BASE_PATH, "config_files")


# figure path to save figures
FIGURE_PATH = os.path.join(BASE_PATH, "figures")
