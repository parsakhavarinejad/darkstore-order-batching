from config import WarehouseConfig, SimConfig
from dataclasses import dataclass


@dataclass
class Item:
    product_id: int
    aisle: int
    depth: float


@dataclass
class Order:
    order_id: int
    items: list[Item]


class Warehouse:
    def __init__(self, wh_cfg, sim_cfg):
        self.wh_cfg = wh_cfg
        self.sim_cfg = sim_cfg

    def is_feasible(self, orders):
        total_items = sum(len(order.items) for order in orders)
        return 0 < total_items <= self.wh_cfg.cart_capacity

    def compute_batch_time(self, orders):
        all_items = list(item for order in orders for item in order.items)
        if len(all_items) == 0:
            return 0.0

        all_aisles = set(item.aisle for item in all_items)

        k_b = len(all_aisles)
        a_max = max(all_aisles)

        D_horizon = 2 * (
            self.wh_cfg.depot_distance + (a_max - 1) * self.wh_cfg.aisle_distance
        )

        if k_b % 2 == 0:
            D_ver = k_b * self.wh_cfg.aisle_length
        else:
            items_with_max_a = list(
                item.depth for item in all_items if item.aisle == a_max
            )
            y_max = max(items_with_max_a)
            D_ver = (k_b - 1) * self.wh_cfg.aisle_length + 2 * y_max

        pick_time_triangular = self.sim_cfg.mean_pick_time
        speed_triangular = self.sim_cfg.mean_speed

        return (D_horizon + D_ver) / speed_triangular + pick_time_triangular * len(
            all_items
        )


# Test
if __name__ == "__main__":
    wr_cng = WarehouseConfig()
    sim_cng = SimConfig()

    warehouse = Warehouse(wr_cng, sim_cng)
    order1 = Order(1, [Item(101, 1, 18), Item(102, 3, 5)])
    order2 = Order(2, [Item(103, 3, 12), Item(104, 5, 4)])

    orders = [order1]
    print(warehouse.compute_batch_time(orders))
