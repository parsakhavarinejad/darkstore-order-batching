from config import DataConfig, SimConfig, WarehouseConfig
from data_loader import load_instance
from warehouse import Order, Warehouse


def greedy_batching(orders: list[Order], warehouse: Warehouse) -> list[list[Order]]:
    """
    Seed-based savings greedy batching:
    1. Starts each new batch with the largest remaining order (seed).
    2. Repeatedly adds the feasible order that causes the minimum increase in batch time.
    """
    unassigned = sorted(orders, key=lambda o: len(o.items), reverse=True)
    batches: list[list[Order]] = []

    while unassigned:
        seed_order = unassigned.pop(0)
        current_batch = [seed_order]
        current_time = warehouse.compute_batch_time(current_batch)

        while True:
            best_order = None
            best_index = -1
            min_delta = float("inf")
            best_new_time = current_time

            for index, candidate in enumerate(unassigned):
                candidate_batch = current_batch + [candidate]
                if not warehouse.is_feasible(candidate_batch):
                    continue

                new_time = warehouse.compute_batch_time(candidate_batch)
                delta = new_time - current_time

                if delta < min_delta:
                    min_delta = delta
                    best_order = candidate
                    best_index = index
                    best_new_time = new_time

            if best_order is None:
                break

            current_batch.append(best_order)
            unassigned.pop(best_index)
            current_time = best_new_time

        batches.append(current_batch)

    return batches


def deterministic_lpt_makespan(
    batches: list[list[Order]],
    warehouse: Warehouse,
    num_pickers: int,
) -> float:
    """
    Evaluates Makespan without congestion using LPT (Longest Processing Time)
    dispatching to the first available picker.
    """
    if not batches:
        return 0.0

    batch_times = sorted(
        (warehouse.compute_batch_time(b) for b in batches),
        reverse=True,
    )
    picker_loads = [0.0] * num_pickers

    for t_b in batch_times:
        min_picker_idx = min(range(num_pickers), key=lambda i: picker_loads[i])
        picker_loads[min_picker_idx] += t_b

    return max(picker_loads)


if __name__ == "__main__":
    wh_cfg = WarehouseConfig()
    sim_cfg = SimConfig()
    data_cfg = DataConfig()

    warehouse = Warehouse(wh_cfg, sim_cfg)
    orders = load_instance(data_cfg.INSTANCES_DIR / "instance_50.json")

    batches = greedy_batching(orders, warehouse)

    # Verification checks
    assigned_ids = [order.order_id for batch in batches for order in batch]
    original_ids = [order.order_id for order in orders]
    assert len(assigned_ids) == len(original_ids), "Order count mismatch!"
    assert set(assigned_ids) == set(original_ids), "Missing or duplicate orders!"
    assert all(warehouse.is_feasible(b) for b in batches), "Infeasible batch found!"

    makespan = deterministic_lpt_makespan(batches, warehouse, wh_cfg.num_pickers)

    print(f"Total orders: {len(orders)}")
    print(f"Number of batches: {len(batches)}")
    for idx, batch in enumerate(batches, start=1):
        n_items = sum(len(o.items) for o in batch)
        t_b = warehouse.compute_batch_time(batch)
        print(f"  Batch {idx}: {len(batch)} orders, {n_items} items, t_B = {t_b:.2f}s")
    print(f"Deterministic LPT Makespan ({wh_cfg.num_pickers} pickers): {makespan:.2f}s")
