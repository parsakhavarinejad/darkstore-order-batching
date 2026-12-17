from warehouse import Item, Order, Warehouse


def greedy_batching(orders, warehouse=None):
    unassigned = orders
    n_items = {it.order_id: len(it.items) for it in unassigned}

    # sort n_items
    sorted_orders_items = dict(sorted(n_items.items(), key=lambda item: item[1]))


# Test
order1 = Order(1, [Item(101, 1, 18), Item(102, 3, 5)])
order2 = Order(2, [Item(103, 3, 12), Item(104, 5, 4)])
greedy_batching([order1, order2])
