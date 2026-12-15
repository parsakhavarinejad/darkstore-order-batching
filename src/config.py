from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class WarehouseConfig:
    """
    The config will be used in milp.py and warehouse.py
    """

    num_aisles = 10  # M: if number of aisles are huge, no congestion will occure. if too low, no s-shape will occure.
    aisle_length = 20  # L: vertical length of aisles
    aisle_distance = 2.5  # d_a: the ditance from center to center of two aisles. a low number for the congestion.
    depot_distance = 3.0  # d_0:
    cart_capacity = 20  # Q: the avg q in each order in instacart data is about 10 items. if Q is too low the orders are not combines with each other, and the batching problem will become meaningless. with 20-25 each batch will contain 2 to 4 orders.
    num_pickers = 4  # W: or 3 . for the congestion to form
    aisle_capacity = 1  # C_a: or 2, or None aisles capacity


@dataclass(frozen=True)
class SimConfig:
    """
    The config will be used in simulator.py
    """

    pick_time_triangular = (
        4,
        8,
        12,
    )  # tau_bar: a tuple with 3 entities. low, mode, high. seconds per each item.
    speed_triangular = (
        0.8,
        1,
        1.2,
    )  # v_bar: a tuple with 3 entities. low, mode, high. meter/seconds
    num_scenarios_opt, num_scenarios_eval = (
        20,
        100,
    )  # R_opt and R_eval for optimization execution length and for final evaluation.
    base_seed, eval_seed = 42, 100
    deterministic_mode = False
    data_seed = 42

    @property
    def mean_pick_time(self):
        return sum(self.pick_time_triangular) / 3

    @property
    def mean_speed(self):
        return sum(self.speed_triangular) / 3


@dataclass(frozen=True)
class DataConfig:
    min_order_items, max_order_items = 1, 12  # must be less that Q
    instance_sizes = [15, 50, 100, 200]
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
    INSTANCES_DIR = PROJECT_ROOT / "data" / "instances"
    RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class AlgoConfig:
    pop_size = 30
    max_generations = 100
    time_limit_sec = 60
    crossover_rate = 0.8
    mutation_rate = 0.2
    elitism_count = 2
    vns_top_k = 5
    milp_time_limit_sec = 300
    milp_num_workers = 8
