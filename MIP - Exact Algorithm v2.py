"""
MIP_Exact_Integrated_v8 (Single File Version)
Exact MIP for the Heterogeneous Drone–Truck Routing Problem (HDTRP)
✅ Truck must serve real customers (no self-loops)
✅ Drones launch only from truck-visited nodes
✅ Both drone types include service time
✅ Objective = truck travel + waiting time
✅ Visualization: Truck (blue), Drone 1 (orange), Drone 2 (green)
"""

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# Plot Function (now inside same file)
# =============================================================================
def plot_routes(coordinates, truck_route_coords, drone_routes_by_drone,
                num_drones_type1=None, num_drones_type2=None,
                title="", filename="plot.png"):

    plt.figure(figsize=(8, 8))
    plt.scatter(coordinates[:, 0], coordinates[:, 1], color='skyblue', label='Customers', s=25)
    plt.scatter(0, 0, color='red', s=60, label='Depot')

    # Truck route (blue)
    for (start, end) in truck_route_coords:
        plt.plot([start[0], end[0]], [start[1], end[1]], color='blue', linewidth=2.0, label='Truck Route')

    # Drone type 1 (orange)
    if len(drone_routes_by_drone) > 0:
        for (start, end) in drone_routes_by_drone[0]:
            plt.plot([start[0], end[0]], [start[1], end[1]],
                     linestyle='--', color='orange', linewidth=1.5, label='Drone Type 1')

    # Drone type 2 (green)
    if len(drone_routes_by_drone) > 1:
        for (start, end) in drone_routes_by_drone[1]:
            plt.plot([start[0], end[0]], [start[1], end[1]],
                     linestyle='--', color='green', linewidth=1.5, label='Drone Type 2')

    # Final layout
    plt.title(title)
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='best')

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlim(-1.0, 4.0)
    plt.ylim(-1.0, 4.0)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# =============================================================================
# Instance Definition
# =============================================================================
num_customers = 50
start_depot = (0.0, 0.0)
end_depot = (0.0, 0.0)

customer_coords = [
    (0.3, 0.5), (0.8, 1.2), (1.0, 0.9), (1.5, 0.3), (2.0, 1.4),
    (2.5, 0.7), (2.8, 1.5), (1.2, 2.6), (2.4, 2.2), (0.6, 2.8),
    (0.4, 1.9), (1.1, 2.0), (2.9, 0.5), (2.7, 2.9), (1.8, 2.7),
    (1.4, 1.5), (0.9, 0.4), (2.2, 1.8), (2.6, 0.2), (0.7, 2.4),
    (1.3, 0.7), (1.7, 2.1), (0.5, 1.1), (0.9, 2.5), (2.1, 0.9),
    (2.3, 2.7), (1.0, 1.8), (1.9, 1.2), (2.8, 2.0), (0.4, 0.8),
    (0.6, 1.4), (1.5, 2.4), (1.2, 0.3), (2.5, 1.0), (2.0, 2.5),
    (0.3, 2.7), (0.7, 0.6), (1.8, 0.5), (2.9, 1.3), (1.6, 1.0),
    (2.4, 1.6), (0.2, 1.5), (1.0, 2.9), (1.4, 2.2), (2.7, 1.9),
    (2.2, 2.4), (0.8, 0.2), (1.9, 2.8), (0.5, 2.1), (2.6, 2.6)
]





coordinates = np.array([start_depot] + customer_coords + [end_depot], dtype=float)
num_nodes = len(coordinates)

# =============================================================================
# Parameters
# =============================================================================
truck_speed = 45.0
truck_service_time = 2.0 / 60  # hours

drone_speed_1 = 40.0
drone_battery_1 = 0.25  # 15 min
drone_speed_2 = 25.0
drone_battery_2 = 0.5   # 30 min
drone_service_time = 0.75 / 60  # 45 seconds

num_drones_type1 = 2
num_drones_type2 = 2

# Distance matrices
dist = np.zeros((num_nodes, num_nodes))
truck_time = np.zeros((num_nodes, num_nodes))
dr_time_1 = np.zeros((num_nodes, num_nodes))
dr_time_2 = np.zeros((num_nodes, num_nodes))

for i in range(num_nodes):
    for j in range(num_nodes):
        dist[i, j] = np.hypot(coordinates[i, 0] - coordinates[j, 0],
                              coordinates[i, 1] - coordinates[j, 1])
        if i != j:
            truck_time[i, j] = dist[i, j] / truck_speed + truck_service_time
            dr_time_1[i, j] = 2 * dist[i, j] / drone_speed_1 + drone_service_time
            dr_time_2[i, j] = 2 * dist[i, j] / drone_speed_2 + drone_service_time

# =============================================================================
# Model Definition
# =============================================================================
model = gp.Model("HDTRP_Exact_Integrated_v8")
model.Params.TimeLimit = 200
model.Params.MIPGap = 0.1

x = model.addVars(num_nodes, num_nodes, vtype=GRB.BINARY, name="x")
y1 = model.addVars(num_nodes, num_nodes, vtype=GRB.BINARY, name="y1")
y2 = model.addVars(num_nodes, num_nodes, vtype=GRB.BINARY, name="y2")
t = model.addVars(num_nodes, vtype=GRB.CONTINUOUS, lb=0, name="t")
wait = model.addVars(num_nodes, vtype=GRB.CONTINUOUS, lb=0, name="wait")

model.setObjective(
    gp.quicksum(truck_time[i, j] * x[i, j] for i in range(num_nodes) for j in range(num_nodes) if i != j)
    + gp.quicksum(wait[i] for i in range(num_nodes)),
    GRB.MINIMIZE
)

# =============================================================================
# Constraints
# =============================================================================
model.addConstr(gp.quicksum(x[0, j] for j in range(1, num_nodes)) == 1)
model.addConstr(gp.quicksum(x[j, num_nodes - 1] for j in range(num_nodes - 1)) == 1)

for i in range(1, num_nodes - 1):
    model.addConstr(
        gp.quicksum(x[i, j] for j in range(num_nodes) if j != i)
        - gp.quicksum(x[j, i] for j in range(num_nodes) if j != i) == 0
    )

for i in range(1, num_nodes - 1):
    model.addConstr(
        gp.quicksum(x[j, i] for j in range(num_nodes) if j != i)
        + gp.quicksum(y1[j, i] for j in range(num_nodes) if j != i)
        + gp.quicksum(y2[j, i] for j in range(num_nodes) if j != i)
        == 1
    )

for i in range(num_nodes):
    for j in range(num_nodes):
        if dr_time_1[i, j] > drone_battery_1:
            y1[i, j].ub = 0
        if dr_time_2[i, j] > drone_battery_2:
            y2[i, j].ub = 0

M = 1000
for i in range(num_nodes):
    for j in range(num_nodes):
        if i != j:
            model.addConstr(t[j] >= t[i] + truck_time[i, j] + wait[i] - M * (1 - x[i, j]))

for i in range(num_nodes):
    model.addConstr(wait[i] >= gp.quicksum((dr_time_1[i, j] - truck_time[i, j]) * y1[i, j] for j in range(num_nodes)))
    model.addConstr(wait[i] >= gp.quicksum((dr_time_2[i, j] - truck_time[i, j]) * y2[i, j] for j in range(num_nodes)))

for i in range(1, num_nodes - 1):
    for j in range(num_nodes):
        model.addConstr(y1[i, j] <= gp.quicksum(x[i, k] for k in range(num_nodes) if k != i))
        model.addConstr(y2[i, j] <= gp.quicksum(x[i, k] for k in range(num_nodes) if k != i))

for i in range(num_nodes):
    model.addConstr(gp.quicksum(y1[i, j] for j in range(num_nodes)) <= num_drones_type1)
    model.addConstr(gp.quicksum(y2[i, j] for j in range(num_nodes)) <= num_drones_type2)

# =============================================================================
# Solve
# =============================================================================
print("Solving HDTRP v8 (Truck + Active Drones + No Self-loops)...")
model.optimize()

# =============================================================================
# Results
# =============================================================================
if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
    print("\n--- RESULTS ---")
    print(f"Objective Value: {model.objVal:.4f} hours")

    truck_edges = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if x[i, j].X > 0.5 and i != j]
    drone_edges_1 = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if y1[i, j].X > 0.5]
    drone_edges_2 = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if y2[i, j].X > 0.5]

    print(f"Truck edges: {truck_edges}")
    print(f"Drone type 1 missions: {drone_edges_1}")
    print(f"Drone type 2 missions: {drone_edges_2}")

    truck_route_coords = [(coordinates[i], coordinates[j]) for (i, j) in truck_edges]
    drone_routes_by_drone = [
        [(coordinates[i], coordinates[j]) for (i, j) in drone_edges_1],
        [(coordinates[i], coordinates[j]) for (i, j) in drone_edges_2]
    ]

    plot_routes(
        coordinates=np.array(coordinates),
        truck_route_coords=truck_route_coords,
        drone_routes_by_drone=drone_routes_by_drone,
        num_drones_type1=num_drones_type1,
        num_drones_type2=num_drones_type2,
        title="MIP Exact v8 (Truck + Active Drones)",
        filename="MIP_Exact_v8_Plot.png"
    )

    print("\nRoute visualization saved as 'MIP_Exact_v8_Plot.png'.")
else:
    print("No feasible or optimal solution found.")
