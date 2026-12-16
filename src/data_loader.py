from config import DataConfig, WarehouseConfig, SimConfig
import pandas as pd
import numpy as np
import random
from warehouse import Item, Order, Warehouse
from dataclasses import asdict
from pathlib import Path
import json

data_path = DataConfig.RAW_DATA_DIR
instance_dir = DataConfig.INSTANCES_DIR


# There are roughly 50k skus and 134 aisles but our dark store only contains M=10 aisles with the length of L=20.
def build_product_locations(
    raw_data_dir=DataConfig.RAW_DATA_DIR,
    wh_cfg=None,
    seed=42,
):
    wh_cfg = wh_cfg or WarehouseConfig()
    rng = random.Random(seed)

    product_df = pd.read_csv(
        raw_data_dir / "products.csv",
        usecols=["product_id", "aisle_id"],
    ).sort_values("product_id")

    locations = {}
    for row in product_df.itertuples(index=False):
        aisle = int((int(row.aisle_id) - 1) * wh_cfg.num_aisles / 134) + 1
        aisle = min(aisle, wh_cfg.num_aisles)
        depth = round(rng.uniform(0, wh_cfg.aisle_length), 2)
        locations[int(row.product_id)] = (aisle, depth)

    return locations


def load_instacart_orders(
    n_orders,
    product_locations,
    raw_data_dir=DataConfig.RAW_DATA_DIR,
    data_cfg=None,
    seed=42,
):
    data_cfg = data_cfg or DataConfig()
    rng = random.Random(seed)

    orders_df = pd.read_csv(
        raw_data_dir / "orders.csv",
        usecols=["order_id", "order_hour_of_day"],
    )
    crowded_ids = set(
        orders_df.loc[
            (orders_df["order_hour_of_day"] > 10)
            & (orders_df["order_hour_of_day"] < 16),
            "order_id",
        ]
    )

    opt_df = pd.read_csv(
        raw_data_dir / "order_products__train.csv",
        usecols=["order_id", "product_id"],
    )
    opt_df = opt_df[opt_df["order_id"].isin(crowded_ids)]

    order_gp = opt_df.groupby("order_id")["product_id"].apply(list)

    valid_order_ids = sorted(
        oid
        for oid, pids in order_gp.items()
        if data_cfg.min_order_items <= len(pids) <= data_cfg.max_order_items
    )

    selected_ids = rng.sample(valid_order_ids, n_orders)

    orders = []
    for oid in selected_ids:
        items = [
            Item(
                product_id=int(pid),
                aisle=product_locations[int(pid)][0],
                depth=product_locations[int(pid)][1],
            )
            for pid in order_gp[oid]
            if int(pid) in product_locations
        ]
        orders.append(Order(order_id=int(oid), items=items))

    return orders


def save_instance(orders, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(order) for order in orders]
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_instance(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        Order(
            order_id=int(entry["order_id"]),
            items=[Item(**item) for item in entry["items"]],
        )
        for entry in data
    ]


# Test
if __name__ == "__main__":
    wh_cfg = WarehouseConfig()
    sim_cfg = SimConfig()
    data_cfg = DataConfig()

    required_files = [
        data_cfg.RAW_DATA_DIR / "products.csv",
        data_cfg.RAW_DATA_DIR / "orders.csv",
        data_cfg.RAW_DATA_DIR / "order_products__train.csv",
    ]
    product_locations = build_product_locations(data_cfg.RAW_DATA_DIR, wh_cfg, seed=42)

    for n in data_cfg.instance_sizes:
        orders = load_instacart_orders(
            n, product_locations, data_cfg.RAW_DATA_DIR, data_cfg, seed=42 + n
        )
        out_path = data_cfg.INSTANCES_DIR / f"instance_{n}.json"
        save_instance(orders, out_path)

    sample_path = data_cfg.INSTANCES_DIR / "instance_15.json"
    loaded_orders = load_instance(sample_path)

    item_counts = [len(o.items) for o in loaded_orders]
    all_aisles = [it.aisle for o in loaded_orders for it in o.items]
    all_depths = [it.depth for o in loaded_orders for it in o.items]

    assert len(loaded_orders) == 15
    assert data_cfg.min_order_items <= min(item_counts)
    assert max(item_counts) <= data_cfg.max_order_items
    assert 1 <= min(all_aisles) and max(all_aisles) <= wh_cfg.num_aisles
    assert 0 <= min(all_depths) and max(all_depths) <= wh_cfg.aisle_length

    warehouse = Warehouse(wh_cfg, sim_cfg)
    sample_time = warehouse.compute_batch_time(loaded_orders[:2])

    print(f"Loaded orders: {len(loaded_orders)}")
    print(f"Items per order: min={min(item_counts)}, max={max(item_counts)}")
    print(f"Aisles range: [{min(all_aisles)}, {max(all_aisles)}]")
    print(f"Batch time (first 2 orders): {sample_time:.2f}s")
