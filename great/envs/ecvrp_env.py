from dataclasses import dataclass

import torch

# Code based on https://github.com/yd-kwon/POMO/blob/master/NEW_py_ver/CVRP/POMO/CVRPEnv.py


@dataclass
class Reset_State:
    dists: torch.Tensor = None  # (B, problem, problem)
    demands: torch.Tensor = None
    # shape: (batch, problem)


@dataclass
class Step_State:
    BATCH_IDX: torch.Tensor = None
    POMO_IDX: torch.Tensor = None
    # shape: (batch, pomo)
    selected_count: int = None
    current_node: torch.Tensor = None
    # shape: (batch, pomo)
    ninf_mask: torch.Tensor = None
    # shape: (batch, pomo, problem+1)
    finished: torch.Tensor = None
    # shape: (batch, pomo)
    load: torch.Tensor = None
    # shape: (batch, pomo)
    charge_state: torch.Tensor = None
    # shape: (batch, pomo)


class ECVRPEnv:
    def __init__(self, distances, demands, pomo_size, num_chargers):
        # Const @Load_Problem
        ####################################
        self.batch_size = distances.size(0)
        self.problem_size = distances.size(1)
        self.pomo_size = pomo_size
        self.num_chargers = num_chargers
        # IDX.shape: (batch, pomo)
        self.dists = distances  # dists are the amount of SoC taking an edge will consume (e.g. we have a 40kWh battery and an edge consums 500Wh then the edge dist is 0.5/40 = 1.25%)
        # shape: (batch, node, node)
        self.demands = demands
        self.demands[:, : 1 + num_chargers] = (
            0  # depots abd chargers have no demand (should be zero already but just to be sure)
        )
        # shape: (B, N)

        # Dynamic-1
        ####################################
        self.selected_count = None
        self.current_node = None
        # shape: (batch, pomo)
        self.selected_node_list = None
        # shape: (batch, pomo, 0~problem)

        # Dynamic-2
        ####################################
        self.at_the_depot = None
        # shape: (batch, pomo)
        self.load = None
        # shape: (batch, pomo)
        self.visited_ninf_flag = None
        # shape: (batch, pomo, problem)
        self.ninf_mask = None
        # shape: (batch, pomo, problem)
        self.finished = None
        # shape: (batch, pomo)

        # states to return
        ####################################
        self.reset_state = Reset_State()
        self.step_state = Step_State()

        ### Skip augmentation during training ###

        self.BATCH_IDX = (
            torch.arange(self.batch_size)[:, None]
            .expand(self.batch_size, self.pomo_size)
            .to(self.dists.device)
        )
        self.POMO_IDX = (
            torch.arange(self.pomo_size)[None, :]
            .expand(self.batch_size, self.pomo_size)
            .to(self.dists.device)
        )

        self.reset_state.dists = self.dists
        self.reset_state.demands = self.demands

        self.step_state.BATCH_IDX = self.BATCH_IDX
        self.step_state.POMO_IDX = self.POMO_IDX

    def reset(self):
        self.selected_count = 0
        self.current_node = None
        # shape: (batch, pomo)
        self.selected_node_list = torch.zeros(
            (self.batch_size, self.pomo_size, 0), dtype=torch.long
        ).to(self.dists.device)
        # shape: (batch, pomo, 0~problem)

        self.charging_state_list = torch.zeros(
            (self.batch_size, self.pomo_size, 0), dtype=torch.long
        ).to(self.dists.device)
        # shape: (batch, pomo, 0~problem)

        self.at_the_depot = torch.ones(
            size=(self.batch_size, self.pomo_size), dtype=torch.bool
        ).to(self.dists.device)
        # shape: (batch, pomo)
        self.load = torch.ones(size=(self.batch_size, self.pomo_size)).to(
            self.dists.device
        )
        # shape: (batch, pomo)
        self.visited_ninf_flag = torch.zeros(
            size=(self.batch_size, self.pomo_size, self.problem_size)
        ).to(self.dists.device)
        # shape: (batch, pomo, problem)
        self.ninf_mask = torch.zeros(
            size=(self.batch_size, self.pomo_size, self.problem_size)
        ).to(self.dists.device)
        # shape: (batch, pomo, problem)
        self.finished = torch.zeros(
            size=(self.batch_size, self.pomo_size), dtype=torch.bool
        ).to(self.dists.device)
        # shape: (batch, pomo)

        self.invalid = torch.zeros(
            size=(self.batch_size, self.pomo_size), dtype=torch.bool
        ).to(self.dists.device)
        # shape: (batch, pomo)

        self.charge_state = torch.ones(size=(self.batch_size, self.pomo_size)).to(
            self.dists.device
        )
        # shape: (batch, pomo)

        self.charger_cost, _ = torch.min(
            self.dists[:, :, 1 : 1 + self.num_chargers],
            dim=2,
        )  # cost from each node to the nearest charger
        self.charger_return_cost = (
            self.dists + self.charger_cost.unsqueeze(1)
        )  # this basically encodes how much energy it needs to go to from one node to another and to the nearest charger afterwards

        reward = None
        done = False

        return self.reset_state, reward, done

    def pre_step(self):
        self.step_state.selected_count = self.selected_count
        self.step_state.current_node = self.current_node
        self.step_state.ninf_mask = self.ninf_mask
        self.step_state.finished = self.finished
        self.step_state.load = self.load
        self.step_state.charge_state = self.charge_state

        reward = None
        done = False
        return self.step_state, reward, done

    def step(self, selected):
        # selected.shape: (batch, pomo)

        # Dynamic-1
        ####################################
        if self.current_node is not None:
            self.was_at_depot = self.current_node < 1
            self.was_at_charger = (1 <= self.current_node) & (
                self.current_node < (1 + self.num_chargers)
            )
            from_indices = self.current_node
            to_indices = selected
            # Create batch indices
            batch_indices = (
                torch.arange(self.batch_size).unsqueeze(-1).expand(-1, self.pomo_size)
            )  # shape (B, G)

            # Now gather
            travelled_distance = self.dists[
                batch_indices, from_indices, to_indices
            ]  # shape (B, G)

        else:
            self.was_at_depot = torch.zeros(
                size=(self.batch_size, self.pomo_size), dtype=torch.bool
            ).to(self.dists.device)
            self.was_at_charger = torch.zeros(
                size=(self.batch_size, self.pomo_size), dtype=torch.bool
            ).to(self.dists.device)

            travelled_distance = torch.zeros(size=(self.batch_size, self.pomo_size)).to(
                self.dists.device
            )
        self.selected_count += 1
        self.current_node = selected
        # shape: (batch, pomo)
        self.selected_node_list = torch.cat(
            (self.selected_node_list, self.current_node[:, :, None]), dim=2
        )
        # shape: (batch, pomo, 0~problem)

        # Dynamic-2
        ####################################
        self.at_the_depot = selected < 1
        self.at_charger = (
            (1 <= selected) & (selected < (1 + self.num_chargers))
        )  # charger indices range from self.num_depots to self.num_depots + self.num_chargers so check if current node is in this range

        self.charge_state -= travelled_distance  # reduce  SoC by consumed energy
        ### do we need to check if self.charge_state has gotten negative or do we mask moves that would lead to this anyway (--> we mask moves that would lead to negative SoCs)
        self.charging_state_list = torch.cat(
            (self.charging_state_list, self.charge_state[:, :, None]), dim=2
        )
        self.invalid = self.invalid + (self.charge_state < 0)
        self.charge_state[self.at_charger] = (
            1  # if now at a charger, set SoC to 1 again
        )
        self.charge_state = torch.clamp(
            self.charge_state, max=1.0
        )  # SoC cannot be more than 1 (there is negative energy when going downhill, but when the battery was already full and we go down, it stays at 1)
        self.charging_state_list = torch.cat(
            (self.charging_state_list, self.charge_state[:, :, None]), dim=2
        )  # double entries do not matter, better safe SoC before and after charging to be sure it was always > 0!
        demand_list = self.demands[:, None, :].expand(
            self.batch_size, self.pomo_size, -1
        )
        # shape: (batch, pomo, problem)
        gathering_index = selected[:, :, None]
        # shape: (batch, pomo, 1)
        selected_demand = demand_list.gather(dim=2, index=gathering_index).squeeze(
            dim=2
        )
        # shape: (batch, pomo)
        self.load -= selected_demand
        self.load[self.at_the_depot] = 1  # refill loaded at the depot

        self.visited_ninf_flag[self.BATCH_IDX, self.POMO_IDX, selected] = float("-inf")
        # shape: (batch, pomo, problem)
        self.visited_ninf_flag[:, :, : 1 + self.num_chargers] = (
            0  # depots and chargers are considered unvisited
        )

        self.ninf_mask = self.visited_ninf_flag.clone()
        round_error_epsilon = 0.00001
        demand_too_large = self.load[:, :, None] + round_error_epsilon < demand_list
        # shape: (batch, pomo, problem)
        self.ninf_mask[demand_too_large] = float("-inf")
        # shape: (batch, pomo, problem)

        return_expanded = self.charger_return_cost.unsqueeze(1).expand(
            -1, self.pomo_size, -1, -1
        )  # (B, G, N, N) # copy for pomo

        # Now index
        return_expanded = return_expanded[
            self.BATCH_IDX, self.POMO_IDX, selected, :
        ]  # (B, G, N)

        distance_too_far = (
            self.charge_state.unsqueeze(-1) - return_expanded < 0 + round_error_epsilon
        )  # some error margin
        charger_too_far = distance_too_far[
            :, :, 1 : 1 + self.num_chargers
        ]  # (B,G, num_charger) Charger is too far away to reach again
        charger_too_far = torch.all(
            charger_too_far, dim=2
        )  # (B, G) all chargers are too far away

        self.ninf_mask[distance_too_far] = float("-inf")

        newly_finished = (
            (
                self.visited_ninf_flag[:, :, 1 + self.num_chargers :] == float("-inf")
            ).all(dim=2)
            & self.at_the_depot
        )  # everything apart from depot and charger has been visited and we are at the depot
        # shape: (batch, pomo)
        self.finished = self.finished + newly_finished + self.invalid
        # shape: (batch, pomo)

        # do not mask depot for finished episode and those where all chargers are too far away (== invalid solutions anyway).
        self.ninf_mask[:, :, 0][self.at_the_depot] = float("-inf")
        self.ninf_mask[:, :, 1 : 1 + self.num_chargers][self.at_charger] = float("-inf")
        self.ninf_mask[:, :, 0][self.finished + charger_too_far] = 0
        self.ninf_mask[:, :, 1:][self.finished + charger_too_far] = float(
            "-inf"
        )  # after being done, we do not leave depot 0 (not going to chargers either)
        # if we are done and at a charger, we need to go to a depot now (no jumping between chargers in the end)
        # one charger stop on the way to the depot after being done is OK, however (direct route might not even be possible.)
        almost_done = (
            self.visited_ninf_flag[:, :, 1 + self.num_chargers :] == float("-inf")
        ).all(dim=2) & self.at_charger
        self.ninf_mask[:, :, 1:][almost_done] = float("-inf")
        # do not allow indefinite jumping between depots and chargers
        self.ninf_mask[:, :, : 1 + self.num_chargers][
            self.was_at_depot & self.at_charger
        ] = float("-inf")
        self.ninf_mask[:, :, 1 : 1 + self.num_chargers][
            self.at_charger & self.was_at_charger
        ] = float("-inf")

        self.step_state.selected_count = self.selected_count
        self.step_state.current_node = self.current_node
        self.step_state.ninf_mask = self.ninf_mask
        self.step_state.finished = self.finished
        self.step_state.load = self.load
        self.step_state.charge_state = self.charge_state

        # returning values
        done = self.finished.all()
        if done:
            reward = -self._get_travel_distance()  # note the minus sign!
        else:
            reward = None

        return self.step_state, reward, done

    def _get_travel_distance(self):
        # tours: shape (B, P, t)
        # Objective 1: total distance
        indices_from = self.selected_node_list[
            :, :, :-1
        ]  # (B, P, t-1) - starting nodes of transitions
        indices_to = self.selected_node_list[
            :, :, 1:
        ]  # (B, P, t-1) - ending nodes of transitions
        indices_from_last = self.selected_node_list[
            :, :, -1
        ]  # (B, P) - last node of each tour
        indices_to_first = self.selected_node_list[
            :, :, 0
        ]  # (B, P) - first node of each tour

        all_indices_from = torch.cat(
            (indices_from, indices_from_last.unsqueeze(2)), dim=2
        )  # (B, P, t)
        all_indices_to = torch.cat(
            (indices_to, indices_to_first.unsqueeze(2)), dim=2
        )  # (B, P, t)

        # Shape (B, P, t)
        from_distances = self.dists[
            torch.arange(self.batch_size).unsqueeze(1).unsqueeze(2),
            all_indices_from,
            all_indices_to,
        ]
        total_distances = from_distances.sum(dim=2)
        # (B, P)

        ran_out_of_battery = ~(self.charging_state_list > 0).all(dim=-1)  # B, P
        total_distances[ran_out_of_battery] = 10000
        # problem_size x 1 seems to be an upper bound for the worst distance achievable (assuming each edge would consume exactly the total SoC)

        return total_distances
