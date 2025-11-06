import numpy as np
import random
from typing import Literal, Tuple, List
from plot_routes import plot_routes

# =============================================================================
# Reproducibility (optional)
# =============================================================================
# Uncomment to make the synthetic generator deterministic at import time
# random.seed(25)
# np.random.seed(25)

import numpy as np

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


# Convert to array (depot + customers + depot)
coordinates = np.array([start_depot] + customer_coords + [end_depot], dtype=float)

# =============================================================================
# Demand (each customer has demand = 1)
# =============================================================================
customer_demands = np.zeros(num_customers + 2, dtype=int)
for i in range(1, num_customers + 1):
    customer_demands[i] = 1


# =============================================================================
# Fleet definition
# =============================================================================
num_drones_type1: int = 2
num_drones_type2: int = 2
num_drones: int = num_drones_type1 + num_drones_type2

# Truck parameters
truck_speed: float = 45.0             # km/h
truck_service_time: float = 2.0 / 60  # hours (2 minutes)

# Drone parameters (Type 1)
drone_speed_type1: float = 40.0                # km/h
drone_battery_life_type1: float = 0.25          # hours (15 minutes)
drone_service_time_type1: float = 0.75 / 60     # hours (45 seconds)

# Drone parameters (Type 2)
drone_speed_type2: float = 25.0                # km/h
drone_battery_life_type2: float = 0.5         # hours (30 minutes)
drone_service_time_type2: float = 0.75 / 60     # hours (45 seconds)

# =============================================================================
# Demand & Capacity (parameterized)
# =============================================================================
# Simple integer demands per customer (1..5).
# Replace with real instance values when reading Solomon/HDTRP datasets.
customer_demands = np.zeros(num_customers + 2, dtype=int)
for i in range(1, num_customers + 1):
    customer_demands[i] = np.random.randint(1, 6)  # demand units

# Demand scaling: capacity = scale * total_demand (default 40%)
DEMAND_SCALE: float = 0.40
truck_capacity: int = int(round(DEMAND_SCALE * customer_demands.sum()))

def set_demand_scale(scale: float) -> None:
    """
    Set demand scaling factor in [0, +inf), and recompute the implied truck capacity.
    capacity = scale * sum(customer_demands)
    Example: set_demand_scale(0.6) -> capacity is 60% of total demand.
    """
    global DEMAND_SCALE, truck_capacity
    DEMAND_SCALE = max(0.0, float(scale))
    truck_capacity = int(round(DEMAND_SCALE * customer_demands.sum()))

# =============================================================================
# Distance metrics & travel matrices
# =============================================================================
Metric = Literal["euclidean", "manhattan"]

_METRIC_TRUCK: Metric = "euclidean"
_METRIC_DRONE: Metric = "euclidean"

def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

def _manhattan(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))

def _dist(a: np.ndarray, b: np.ndarray, metric: Metric) -> float:
    return _euclidean(a, b) if metric == "euclidean" else _manhattan(a, b)

num_nodes: int = num_customers + 2
travel_time_truck = np.zeros((num_nodes, num_nodes), dtype=float)
time_required_drone = np.zeros((num_drones, num_nodes, num_nodes), dtype=float)
battery_consumption_drone = np.zeros((num_drones, num_nodes, num_nodes), dtype=float)

def _recompute_matrices() -> None:
    """Recompute truck/drone time and battery matrices with current metrics."""
    global travel_time_truck, time_required_drone, battery_consumption_drone
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                travel_time_truck[i, j] = 0.0
                for l in range(num_drones):
                    time_required_drone[l, i, j] = 0.0
                    battery_consumption_drone[l, i, j] = 0.0
                continue

            # Truck leg time (single-trip distance + truck service time at j)
            d_truck = _dist(coordinates[i], coordinates[j], _METRIC_TRUCK)
            travel_time_truck[i, j] = (d_truck / truck_speed) + truck_service_time

            # Drone mission time (ROUND-TRIP distance; takeoff/landing at truck stop i)
            d_drone = 2.0 * _dist(coordinates[i], coordinates[j], _METRIC_DRONE)

            # Type 1 drones
            for l in range(num_drones_type1):
                time_required_drone[l, i, j] = (d_drone / drone_speed_type1) + drone_service_time_type1
                battery_consumption_drone[l, i, j] = (d_drone / drone_speed_type1) / drone_battery_life_type1

            # Type 2 drones
            for l in range(num_drones_type1, num_drones):
                time_required_drone[l, i, j] = (d_drone / drone_speed_type2) + drone_service_time_type2
                battery_consumption_drone[l, i, j] = (d_drone / drone_speed_type2) / drone_battery_life_type2

def set_distance_metric(truck: Metric = "euclidean", drone: Metric = "euclidean") -> None:
    """
    Set distance metrics for truck and drone. Recomputes the matrices in-place.
    Usage:
        set_distance_metric(truck="euclidean", drone="euclidean")
        set_distance_metric(truck="manhattan")  # A/B test vs euclidean
    """
    global _METRIC_TRUCK, _METRIC_DRONE
    _METRIC_TRUCK = truck
    _METRIC_DRONE = drone
    _recompute_matrices()

# Build initial matrices once with defaults
_recompute_matrices()

# =============================================================================
# Construct a feasible initial solution (truck waits at launch points)
# =============================================================================
def create_corrected_solution(num_customers: int,
                              num_drones: int,
                              travel_time_truck: np.ndarray,
                              time_required_drone: np.ndarray,
                              battery_consumption_drone: np.ndarray
                              ) -> Tuple[List[int], List[Tuple[int, int, int, int]], float]:
    """
    Create an initial solution:
      - Truck follows NN heuristic over unserved customers, visiting each customer/stop once.
      - At each truck stop, each drone can perform at most ONE mission (single take-off) from that stop.
      - Per-drone total battery budget across the whole tour is limited to 1.0 (no charging model).
      - Truck waits until the longest drone mission launched at that stop is completed.
    Returns:
      (truck_route, drone_deliveries, objective)
      where drone_deliveries = list of (drone_id, launch_node, customer_node, visit_index)
    """
    unvisited_customers = set(range(1, num_customers + 1))
    truck_route: List[int] = [0]
    drone_deliveries: List[Tuple[int, int, int, int]] = []
    battery_used = np.zeros(num_drones, dtype=float)

    current_truck_node = 0

    while unvisited_customers:
        # 1) Next truck stop: nearest neighbor by truck travel time
        next_truck_stop = min(unvisited_customers, key=lambda c: travel_time_truck[current_truck_node][c])
        truck_route.append(next_truck_stop)
        unvisited_customers.remove(next_truck_stop)
        current_truck_node = next_truck_stop

        # 2) From this stop: allow at most one mission per drone (greedy by shortest mission time)
        visit_idx = len(truck_route) - 1
        customers_from_here = list(unvisited_customers)
        drones_available = [True] * num_drones

        while True:
            best = None  # (mission_time, l, cust)
            for cust in customers_from_here:
                for l in range(num_drones):
                    if not drones_available[l]:
                        continue
                    m_time = time_required_drone[l, current_truck_node, cust]
                    m_batt = battery_consumption_drone[l, current_truck_node, cust]
                    # Feasible if mission battery <= 1.0 AND total budget doesn't exceed 1.0
                    if m_batt <= 1.0 and (battery_used[l] + m_batt) <= 1.0:
                        if (best is None) or (m_time < best[0]):
                            best = (m_time, l, cust)
            if best is None:
                break

            _, l_best, cust_best = best
            drone_deliveries.append((l_best, current_truck_node, cust_best, visit_idx))
            unvisited_customers.remove(cust_best)
            customers_from_here.remove(cust_best)
            battery_used[l_best] += battery_consumption_drone[l_best, current_truck_node, cust_best]
            drones_available[l_best] = False
            if not any(drones_available):
                break

    # Close the truck tour at end depot
    truck_route.append(num_customers + 1)

    # Objective = truck travel time + waiting time at each stop
    total_truck_travel = 0.0
    for i in range(len(truck_route) - 1):
        total_truck_travel += travel_time_truck[truck_route[i], truck_route[i + 1]]

    total_wait = 0.0
    for visit_idx, stop_node in enumerate(truck_route):
        per_drone_time = np.zeros(num_drones, dtype=float)
        any_launch = False
        for (l, launch, dest, v_idx) in drone_deliveries:
            if v_idx == visit_idx:
                per_drone_time[l] += time_required_drone[l, launch, dest]
                any_launch = True
        if any_launch:
            total_wait += float(np.max(per_drone_time))

    objective_value = total_truck_travel + total_wait
    return truck_route, drone_deliveries, objective_value

def map_indices_to_coordinates(route: List[int], coordinates: np.ndarray):
    """Convert node index list to coordinate pairs for plotting segments."""
    coord_route = []
    for i in range(len(route) - 1):
        start_node_idx = route[i]
        end_node_idx = route[i + 1]
        coord_route.append((coordinates[start_node_idx], coordinates[end_node_idx]))
    return coord_route

# =============================================================================
# Quick demo if run directly
# =============================================================================
if __name__ == '__main__':
    # Example: A/B metric switch (uncomment to try)
    # set_distance_metric(truck="euclidean", drone="euclidean")
    # set_distance_metric(truck="manhattan", drone="euclidean")

    final_truck_route, drone_assignments, objective = create_corrected_solution(
        num_customers,
        num_drones,
        travel_time_truck,
        time_required_drone,
        battery_consumption_drone
    )

    print("--- CORRECTED INITIAL SOLUTION ---")
    print(f"Total Time (Objective): {objective:.3f} hours")
    print(f"Truck Route ({len(final_truck_route) - 2} stops): {' -> '.join(map(str, final_truck_route))}")
    print(f"Drone Assignments: {len(drone_assignments)} tasks")
    for (drone_id, launch_node, dest_node, v_idx) in sorted(drone_assignments, key=lambda d: d[3]):
        print(f"  - Drone {drone_id}: Visit#{v_idx} - Node {launch_node} -> Customer {dest_node}")

    # Prepare data for plotting
    truck_route_for_plot = map_indices_to_coordinates(final_truck_route, coordinates)
    drone_routes_for_plot = [[] for _ in range(num_drones)]
    for (drone_id, launch_node_idx, dest_node_idx, _) in drone_assignments:
        launch_coords = coordinates[launch_node_idx]
        dest_coords = coordinates[dest_node_idx]
        drone_routes_for_plot[drone_id].append((launch_coords, dest_coords))

    # Plot
    plot_routes(
        coordinates,
        truck_route_for_plot,
        drone_routes_for_plot,
        num_drones_type1,
        "Corrected Initial Solution (Truck Waiting Model)"
    )
    print("\nVisual plot of the initial solution is now being displayed...")
