# Graph Edge Attention Network (GREAT)

This repository contains code to train novel neural architectures called Greaph Edge Attention Network (GREAT) to solve the Traveling Salesman Problem (TSP), Capacitated Vehicle Routing Problem (CVRP) and Orienteering Problem (OP) on different data distributions (Euclidean and asymmetric distances) as well as the Electric Vehicle Routing Problem (EVRP)
For a detailed background, check our paper [GREAT: A graph edge attention network for the electric vehicle routing problem with asymmetric costs](https://www.sciencedirect.com/science/article/pii/S0968090X26006698)

```
@article{LISCHKA2027106184,
title = {GREAT: A graph edge attention network for the electric vehicle routing problem with asymmetric costs},
journal = {Transportation Research Part C: Emerging Technologies},
volume = {195},
pages = {106184},
year = {2027},
issn = {0968-090X},
doi = {https://doi.org/10.1016/j.trc.2026.106184},
url = {https://www.sciencedirect.com/science/article/pii/S0968090X26006698},
author = {Attila Lischka and Filip Rydin and Jiaming Wu and Morteza {Haghir Chehreghani} and Balázs Kulcsár},
keywords = {Electric vehicle routing, Asymmetric vehicle routing, Graph neural networks, Reinforcement learning, Deep learning, Sustainable transportation},
abstract = {Due to the ongoing electrification of transportation systems, energy-based routing problems such as the Electric Vehicle Routing Problem (EVRP) are becoming increasingly important. Compared to traditional routing problems based on Euclidean distances, the EVRP involves inherently asymmetric energy costs caused by road topology, including elevation changes and one-way streets. Due to regenerative braking, energy costs may even become negative on downhill segments. Existing learning-based routing approaches are typically based on graph neural networks (GNNs) or transformer architectures operating on Euclidean node coordinates, making them poorly suited for asymmetric, non-Euclidean edge-based metrics such as energy consumption. To address this limitation, we propose the Graph Edge Attention Network (GREAT), a novel GNN-related architecture that operates purely in edge space rather than on node coordinates, making it naturally compatible with asymmetric routing costs. Integrated into an end-to-end reinforcement learning framework, GREAT jointly optimizes routing and charging decisions for the EVRP. We train the model using real-world energy consumption data from San Francisco which is derived from physical road networks enriched with topological features, and evaluate generalization capabilities on datasets from San Francisco, Vienna, and Gothenburg. Across diverse battery sizes (15−40 kWh) and customer demand distributions, GREAT outperforms a strong HGS-based EVRP heuristic in most tested settings, achieving energy reductions of up to 8.78% while reducing runtime by a factor of 60. Moreover, we benchmark against a custom adaptive large neighborhood search (ALNS) that jointly optimizes routing and charging. While GREAT achieves competitive performance and a much faster runtime, we show that the ALNS can profit from a warm initialization by the GREAT solution and additionally improve performance. We further evaluate GREAT on standard (asymmetric) routing problems, including Traveling Salesman Problem, Capacitated Vehicle Routing Problem, and Orienteering Problem, where it achieves state-of-the-art performance among neural methods for non-Euclidean settings.}
}
```


## Getting started

Install the packages listed in `requirements.txt`.
You will defenitely require pytorch, pytorch geometric and numpy.

Install LKH-3 from [here](http://webhotel4.ruc.dk/~keld/research/LKH-3/).
If the GREAT repository is located in `home/GREAT` copy the LKH-3 code to `home/lkh_wrapper`.
Then, copy the script `tour_wrapper.py` into `home/lkh_wrapper` aswell.
`tour_wrapper.py` contains a python wrapper function that is used to call the LKH-3 heuristic in a subprocess. This is important when producing targets in supervised learning settings for optimal TSP edge classification and when evaluating the TSP RL models to compare them to a baseline.
Further, for running OP benchmarks, it is necessary to install the op-solver from [here](https://github.com/gkobeaga/op-solver). We followed the instructions of the docker install and our code wrapper is based on this.

## Train a new model

You can train new GREAT models by using the `train.py` script.
The hyperparameters of the model that shall be trained can be set in the `config_files/config.yaml` file.

E.g., use the following config to train a GREAT model to generate Euclidean TSP solutions:

```yaml
num_layers: 5
hidden_dim: 128
heads: 8 # attention heads
instance_size: 50 # number of cities/nodes in the routing problem instance
problem: TSP # TSP, CVRP, OP
dataset_size: 2000
batch_size: 50
epochs: 20
num_datasets: 1 ### use num_datasets many different datasets for training (use a different one each epoch)
task: RL # tour, cost or RL
lr: 0.0001 # learning rate
scale_weights: true # scale loss in tour task, as there are much fewer optimal edges than non-optimal edges
data_distribution: EUC ### EUC (euclidean), XASY (extreme asymmetric), TMAT (asymmetric but triangle inequality holds), MIX (the other three distributions mixed)
final_node_layer: false # an optional, final node nevel GNN layer in the RL case (as we need node embeddings for the decoder)
nodeless: true # completely node-less GREAT (not even temporary node variables for aggregation)
augmentation_factor: 8 # specifies by which factor data is augmented in the RL case (1 means no augmentation)
matnet: false # use MatNet instead of GREAT layers
```

Similarly, configs for OP, CVRP and EVRP can be created.

## Trained Models

We also provide trained models in the `final_models` folder. We provide models that have been trained using RL and can be used to directly construct TSP, CVRP, OP and EVRP tours.

The RL models are located in `final_models/TSP_RL`, `final_models/CVRP_RL` and `final_models/OP_RL` and can be tested running the `benchmarking_RL.py` script by specifying the config of the desired model. Similarly, `final_models/EVRP` can be tested using `benchmarking_EVRP.py`.
We also provide the optimal or heuristic solutions to test datasets in these folders that were obtained using the Gurobi solver (TSP), [HGS](https://github.com/chkwon/PyHygese) (CVRP) and [EA4OP](https://github.com/gkobeaga/op-solver) (Euclidean OP).

## Visualize the RL learning process

Visualize the similarity of the node-embeddings generated by the GREAT-encoder that are passed to the decoder in the RL setting by running `visualize_learning.py`.

<div style="text-align: center;">
    <table style="margin: auto;">
        <tr>
            <td><img src="figures/cosine_sim_30.png" style="border: 2px solid black;" width="300"/></td>
            <td><img src="figures/euc_dist_30.png" style="border: 2px solid black;" width="300"/></td>
        </tr>
        <tr>
            <td><img src="figures/cosine_sim_50.png" style="border: 2px solid black;" width="300"/></td>
            <td><img src="figures/euc_dist_50.png" style="border: 2px solid black;" width="300"/></td>
        </tr>
        <tr>
            <td><img src="figures/cosine_sim_100.png" style="border: 2px solid black;" width="300"/></td>
            <td><img src="figures/euc_dist_100.png" style="border: 2px solid black;" width="300"/></td>
        </tr>
    </table>
</div>

## Acknoledgements

Thanks to [Pointerformer](https://github.com/Pointerformer/Pointerformer). We adapted the decoder for our RL framework from this repository aswell as parts of the overall RL pipeline. We also used the [MatNet](https://github.com/yd-kwon/MatNet/tree/main/ATSP/ATSP_MatNet) architecture and code for benchmarking, as well as code from [POMO](https://github.com/yd-kwon/POMO/tree/master) to develop the RL environments for CVRP and OP.
