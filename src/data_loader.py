from config import DataConfig, WarehouseConfig, SimConfig
import pandas as pd
import numpy as np
import random

np.random.default_rng(SimConfig.data_seed)
data_path = DataConfig.RAW_DATA_DIR
instance_dir = DataConfig.INSTANCES_DIR


# There are roughly 50k skus and 134 aisles but our dark store only contains M=10 aisles with the length of L=20.
def build_product_locations():
    # Reads products.csv and returns a fixed cordination for each (aisle, depth) as a dict for each product_id.
    product_path = data_path / "product.csv"
    product_df = pd.read_csv(product_path)

    product_df = product_df.sort_values(
        by=["aisle_id", "department_id"], ascending=[True, True]
    )

    unique_products = product_df["product_id"].unique()

    product_locations = pd.DataFrame(
        {
            "product_id": unique_products,
            "new_aisle_id": [
                int((aisle_id - 1) * WarehouseConfig.num_aisles / 134) + 1
                for aisle_id in product_df.drop_duplicates("product_id")["aisle_id"]
            ],
            "depth": [round(random.uniform(0, 20), 2) for _ in unique_products],
        }
    )

    product_df = product_df.drop(
        columns=["new_aisle_id", "depth"], errors="ignore"
    ).merge(product_locations, on="product_id", how="left")

    return product_df


def load_instacart_orders():
    order_products_train_path = data_path / "order_products__train.csv"
    opt_df = pd.read_csv(order_products_train_path)

    order_gp = opt_df.groupby("order_id")["product_id"].apply(list)

    interval_order_quantity = []

    for order_id in order_gp.index:
        if (
            DataConfig.min_order_items
            <= len(order_gp[order_id])
            <= DataConfig.max_order_items
        ):
            interval_order_quantity.append(order_id)


def generate_synthetic_orders():
    pass


def save_instance():
    pass


def load_instance():
    pass


# Test
if __name__ == "__main__":
    load_instacart_orders()
