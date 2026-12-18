import time
from ortools.linear_solver import pywraplp

from baseline import deterministic_lpt_makespan, greedy_batching
from config import AlgoConfig, DataConfig, SimConfig, WarehouseConfig
from data_loader import load_instance
from warehouse import Order, Warehouse


def generate_feasible_batches(
    orders: list[Order],
    warehouse: Warehouse,
) -> list[tuple[tuple[int, ...], float]]:
    """
    Generates all non-empty feasible batches (subsets of orders with total items <= Q)
    along with their deterministic S-Shape picking time t_B.
    """
    capacity = warehouse.wh_cfg.cart_capacity
    feasible_batches: list[tuple[tuple[int, ...], float]] = []

    def backtrack(
        start_idx: int, current_indices: list[int], current_items: int
    ) -> None:
        for idx in range(start_idx, len(orders)):
            new_items = current_items + len(orders[idx].items)
            if new_items > capacity:
                continue

            current_indices.append(idx)
            batch_orders = [orders[i] for i in current_indices]
            t_b = warehouse.compute_batch_time(batch_orders)
            feasible_batches.append((tuple(current_indices), t_b))

            backtrack(idx + 1, current_indices, new_items)
            current_indices.pop()

    backtrack(0, [], 0)
    return feasible_batches


def solve_milp(
    orders: list[Order],
    warehouse: Warehouse,
    wh_cfg: WarehouseConfig,
    algo_cfg: AlgoConfig,
) -> dict:
    """
    Solves the deterministic (congestion-free) Makespan Order Batching Problem
    to optimality using OR-Tools SCIP.
    """
    t_start = time.perf_counter()

    feasible_batches = generate_feasible_batches(orders, warehouse)
    num_batches = len(feasible_batches)
    num_orders = len(orders)
    num_pickers = wh_cfg.num_pickers

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP solver is unavailable in OR-Tools.")

    solver.SetTimeLimit(int(algo_cfg.milp_time_limit_sec * 1000))
    solver.SetNumThreads(algo_cfg.milp_num_workers)

    # Decision variables
    c_max = solver.NumVar(0.0, solver.infinity(), "C_max")
    x = {
        (b_idx, p): solver.BoolVar(f"x_{b_idx}_{p}")
        for b_idx in range(num_batches)
        for p in range(num_pickers)
    }

    # Map each order index to the list of batch indices containing it
    order_to_batches: list[list[int]] = [[] for _ in range(num_orders)]
    for b_idx, (order_indices, _) in enumerate(feasible_batches):
        for i in order_indices:
            order_to_batches[i].append(b_idx)

    # Constraint 1: Each order is assigned to exactly one batch and one picker
    for i in range(num_orders):
        solver.Add(
            solver.Sum(
                x[(b_idx, p)]
                for b_idx in order_to_batches[i]
                for p in range(num_pickers)
            )
            == 1,
            f"cover_order_{i}",
        )

    # Constraint 2: Picker workload <= C_max
    picker_loads = []
    for p in range(num_pickers):
        load_p = solver.Sum(
            t_b * x[(b_idx, p)] for b_idx, (_, t_b) in enumerate(feasible_batches)
        )
        picker_loads.append(load_p)
        solver.Add(load_p <= c_max, f"makespan_picker_{p}")

    # Constraint 3: Symmetry breaking (picker 0 >= picker 1 >= ... >= picker W-1)
    for p in range(num_pickers - 1):
        solver.Add(picker_loads[p] >= picker_loads[p + 1], f"sym_break_{p}")

    # Objective: Minimize C_max
    solver.Minimize(c_max)

    status_code = solver.Solve()
    solve_time = time.perf_counter() - t_start

    status_map = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }
    status = status_map.get(status_code, f"UNKNOWN({status_code})")

    if status_code not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return {
            "status": status,
            "makespan": None,
            "best_bound": None,
            "batches": [],
            "picker_assignments": {},
            "num_feasible_batches": num_batches,
            "solve_time_sec": solve_time,
        }

    batches: list[list[Order]] = []
    picker_assignments: dict[int, list[list[Order]]] = {
        p: [] for p in range(num_pickers)
    }

    for b_idx, (order_indices, _) in enumerate(feasible_batches):
        for p in range(num_pickers):
            if x[(b_idx, p)].solution_value() > 0.5:
                batch_orders = [orders[i] for i in order_indices]
                batches.append(batch_orders)
                picker_assignments[p].append(batch_orders)

    return {
        "status": status,
        "makespan": c_max.solution_value(),
        "best_bound": solver.Objective().BestBound(),
        "batches": batches,
        "picker_assignments": picker_assignments,
        "num_feasible_batches": num_batches,
        "solve_time_sec": solve_time,
    }


if __name__ == "__main__":
    wh_cfg = WarehouseConfig()
    sim_cfg = SimConfig()
    data_cfg = DataConfig()
    algo_cfg = AlgoConfig()

    warehouse = Warehouse(wh_cfg, sim_cfg)
    orders = load_instance(data_cfg.INSTANCES_DIR / "instance_15.json")

    # 1. Solve exact MILP
    milp_res = solve_milp(orders, warehouse, wh_cfg, algo_cfg)
    assert milp_res["status"] in (
        "OPTIMAL",
        "FEASIBLE",
    ), f"MILP failed: {milp_res['status']}"

    # Verify MILP solution integrity
    assigned_ids = [o.order_id for b in milp_res["batches"] for o in b]
    original_ids = [o.order_id for o in orders]
    assert len(assigned_ids) == len(original_ids), "Order count mismatch!"
    assert set(assigned_ids) == set(original_ids), "Missing or duplicate orders!"
    assert all(
        warehouse.is_feasible(b) for b in milp_res["batches"]
    ), "Infeasible batch!"

    actual_picker_loads = [
        sum(warehouse.compute_batch_time(b) for b in milp_res["picker_assignments"][p])
        for p in range(wh_cfg.num_pickers)
    ]
    assert (
        abs(max(actual_picker_loads) - milp_res["makespan"]) < 1e-4
    ), "Makespan mismatch!"

    # 2. Compare against Greedy baseline
    greedy_batches = greedy_batching(orders, warehouse)
    greedy_makespan = deterministic_lpt_makespan(
        greedy_batches, warehouse, wh_cfg.num_pickers
    )
    milp_lpt_makespan = deterministic_lpt_makespan(
        milp_res["batches"], warehouse, wh_cfg.num_pickers
    )

    print(f"Status: {milp_res['status']}")
    print(f"Feasible batches generated (|B|): {milp_res['num_feasible_batches']}")
    print(f"Solve time: {milp_res['solve_time_sec']:.2f}s")
    print(f"Number of selected batches: {len(milp_res['batches'])}")
    print(f"MILP Picker loads: {[round(load, 2) for load in actual_picker_loads]}")
    print(f"MILP Optimal Makespan (Lower Bound): {milp_res['makespan']:.2f}s")
    print(f"MILP Batches under LPT rule:         {milp_lpt_makespan:.2f}s")
    print(f"Greedy Baseline Makespan (LPT):      {greedy_makespan:.2f}s")

    if milp_res["status"] == "OPTIMAL":
        gap_pct = (greedy_makespan - milp_res["makespan"]) / milp_res["makespan"] * 100
        print(f"Greedy gap to MILP lower bound:      +{gap_pct:.2f}%")
