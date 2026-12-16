from warehouse import Item, Order, Warehouse

def greedy_batching(orders, warehouse=None):
    unassigned = orders
    n_items = {it[0]: len(it[1]) for it in unassigned}
    print(n_items)

# Test
order1 = Order(1, [Item(101, 1, 18), Item(102, 3, 5)])
order2 = Order(2, [Item(103, 3, 12), Item(104, 5, 4)])
greedy_batching([order1, order2])
