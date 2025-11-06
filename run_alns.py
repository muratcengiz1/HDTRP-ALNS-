# run_alns.py (UPDATED – CLI args for demand-scale, metrics, unlimited/capacitated, summary printing)
# Includes Shaw destroy, k=3 regret, path_removal, drone_rescheduler, 2-opt LS, hotter SA.

import argparse
import random
import math
import matplotlib.pyplot as plt

import initial_solution as IS  # import as module to pick up dynamic changes (capacity/metrics)
from operators import (
    Solution,
    random_removal, worst_removal, shaw_relatedness_removal, path_removal,   # destroy (+ path_removal)
    best_insertion, two_regret_insertion, k_regret_insertion, drone_rescheduler,  # repair (+ drone_rescheduler)
    two_opt_truck
)
from plot_routes import plot_routes


# Named wrapper so it has a stable __name__ for the roulette wheel
def k3_regret_insertion(solution, removed_customers, problem_data):
    return k_regret_insertion(solution, removed_customers, problem_data, k=3)


def parse_args():
    p = argparse.ArgumentParser(description="ALNS for Truck & Drone (with CLI for capacity and metrics)")
    p.add_argument("--iters", type=int, default=2000, help="Number of ALNS iterations.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--demand-scale", type=float, default=0.40,
                   help="Capacity = scale * sum(demand). Example: 0.6 means 60%% of total demand.")
    p.add_argument("--metric-truck", choices=["euclidean", "manhattan"], default="euclidean",
                   help="Distance metric for the truck.")
    p.add_argument("--metric-drone", choices=["euclidean", "manhattan"], default="euclidean",
                   help="Distance metric for drones.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--unlimited", action="store_true", help="Disable truck capacity (single truck, unlimited).")
    mode.add_argument("--capacitated", action="store_true", help="Enforce truck capacity (default).")
    p.add_argument("--no-plot", action="store_true", help="Do not generate plots (headless run).")
    p.add_argument("--save-prefix", type=str, default="",
                   help="Optional prefix for output files (plots). Example: run1_ -> run1_final.png")
    return p.parse_args()


def run_alns(max_iterations=2000, seed=42, demand_scale=0.40,
             unlimited=False, metric_truck="euclidean", metric_drone="euclidean"):
    """Runs the main ALNS algorithm with configurable capacity and metrics."""
    print("--- STARTING ALNS ALGORITHM ---")

    if seed is not None:
        random.seed(seed)

    # Configure instance-level parameters dynamically
    IS.set_demand_scale(demand_scale)
    IS.set_distance_metric(truck=metric_truck, drone=metric_drone)

    # Build problem data (capacity can be toggled to None for unlimited case)
    problem_data = {
        "num_customers": IS.num_customers,
        "num_drones": IS.num_drones,
        "num_drones_type1": IS.num_drones_type1,
        "coordinates": IS.coordinates,
        "travel_time_truck": IS.travel_time_truck,
        "time_required_drone": IS.time_required_drone,
        "battery_consumption_drone": IS.battery_consumption_drone,
        "customer_demands": IS.customer_demands,
        "truck_capacity": None if unlimited else IS.truck_capacity,
    }

    # 1) Initial solution (from initial_solution.py)
    route, deliveries, objective = IS.create_corrected_solution(
        IS.num_customers, IS.num_drones, IS.travel_time_truck,
        IS.time_required_drone, IS.battery_consumption_drone
    )
    initial_sol = Solution(route, deliveries, objective)

    current_solution = initial_sol
    best_solution = initial_sol.copy()
    print(f"Initial Solution Objective Value: {best_solution.objective:.4f}")

    # 2) Operator sets (includes Shaw + path_removal destroy, k=3 regret + drone_rescheduler repair)
    destroy_operators = [
        random_removal,
        worst_removal,
        #shaw_relatedness_removal,
        #path_removal,            # <-- NEW
    ]
    repair_operators  = [
        best_insertion,
        two_regret_insertion,
        k3_regret_insertion,
        drone_rescheduler,       # <-- NEW
    ]
    op_weights = {op.__name__: 1.0 for op in destroy_operators + repair_operators}

    # 3) SA parameters – hotter start, slower cooling for more exploration
    temperature = max(1e-6, best_solution.objective * 0.5)  # was 0.1
    cooling_rate = 0.995                                    # was 0.995

    objective_history = [best_solution.objective]

    # 4) ALNS loop
    for i in range(1, max_iterations + 1):
        # Operator selection (roulette wheel by weights)
        destroy_op = random.choices(
            destroy_operators, weights=[op_weights[o.__name__] for o in destroy_operators]
        )[0]
        repair_op = random.choices(
            repair_operators, weights=[op_weights[o.__name__] for o in repair_operators]
        )[0]

        # Working copy
        temp_solution = current_solution.copy()

        # Stronger perturbation: remove 10%–30% of customers
        num_to_remove = random.randint(
            max(2, int(0.10 * IS.num_customers)),
            max(4, int(0.30 * IS.num_customers))
        )

        # Destroy + Repair
        destroyed, removed = destroy_op(temp_solution, num_to_remove, **problem_data)
        new_solution = repair_op(destroyed, removed, problem_data)

        # Local search on the truck route (2-opt)
        new_solution = two_opt_truck(new_solution, problem_data)

        # Invalid / infinite objective protection
        if not math.isfinite(new_solution.objective):
            # failed attempt → cool and continue
            temperature *= cooling_rate
            objective_history.append(best_solution.objective)
            continue

        # Acceptance criterion (SA)
        if new_solution.objective < current_solution.objective:
            current_solution = new_solution
            # Small reward for success
            op_weights[destroy_op.__name__] += 0.1
            op_weights[repair_op.__name__] += 0.1
            if new_solution.objective < best_solution.objective:
                best_solution = new_solution.copy()
        else:
            delta = new_solution.objective - current_solution.objective
            accept_prob = math.exp(-delta / max(1e-9, temperature))
            if random.random() < accept_prob:
                current_solution = new_solution
            # Small penalty for failure
            op_weights[destroy_op.__name__] = max(0.1, op_weights[destroy_op.__name__] * 0.999)
            op_weights[repair_op.__name__] = max(0.1, op_weights[repair_op.__name__] * 0.999)

        # Cooling and record keeping
        temperature *= cooling_rate
        objective_history.append(best_solution.objective)

        if i % 100 == 0:
            print(
                f"Iter {i}/{max_iterations} | Best Objective: {best_solution.objective:.4f} | "
                f"T={temperature:.4f}"
            )

    return best_solution, objective_history, problem_data


def plot_history(history, filename="objective_history.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(history)
    plt.title("Improvement of Objective Function Value")
    plt.xlabel("Iteration")
    plt.ylabel("Best Objective Value")
    plt.grid(True)
    plt.savefig(filename)
    plt.close()


def summarize(solution: Solution, problem):
    """Small summary for reporting/ablation tables."""
    route = solution.truck_route
    deliveries = solution.drone_deliveries
    num_drones = problem["num_drones"]

    # Truck stops (excluding depots)
    truck_stops = max(0, len(route) - 2)

    # Drone stats
    drone_tasks = len(deliveries)
    drone_customers = {d[2] for d in deliveries}  # dest_node
    served_customers = set(route[1:-1]) | drone_customers
    drone_ratio = (len(drone_customers) / max(1, len(served_customers)))

    summary = {
        "objective": solution.objective,
        "truck_stops": truck_stops,
        "drone_tasks": drone_tasks,
        "drone_ratio": drone_ratio,
        "served_customers": len(served_customers),
    }

    # Capacity utilization (if enforced)
    if problem.get("truck_capacity") is not None:
        # approximate truck-served load: customers on the truck route not served by drones
        truck_only_customers = [c for c in route[1:-1] if c not in drone_customers]
        load = int(sum(IS.customer_demands[c] for c in truck_only_customers))
        cap = int(problem["truck_capacity"])
        summary.update({
            "truck_load": load,
            "truck_capacity": cap,
            "capacity_util": (load / cap) if cap > 0 else 0.0
        })
    else:
        summary["truck_capacity"] = None

    return summary


if __name__ == '__main__':
    args = parse_args()

    # Determine capacity mode
    unlimited = True if args.unlimited and not args.capacitated else False

    final_solution, history, problem = run_alns(
        max_iterations=args.iters,
        seed=args.seed,
        demand_scale=args.demand_scale,
        unlimited=unlimited,
        metric_truck=args.metric_truck,
        metric_drone=args.metric_drone
    )

    print("\n--- ALNS COMPLETED ---")
    print(f"Initial Objective Value: {history[0]:.4f}")
    print(f"Final Objective Value: {final_solution.objective:.4f}")

    # Summary
    info = summarize(final_solution, problem)
    print("\n--- SUMMARY ---")
    for k, v in info.items():
        print(f"{k}: {v}")

    # Plotting
    if not args.no_plot:
        prefix = args.save_prefix
        # Plotting data (deliveries with visit_idx!)
        truck_route_for_plot = IS.map_indices_to_coordinates(final_solution.truck_route, problem['coordinates'])

        drone_routes_for_plot = [[] for _ in range(problem['num_drones'])]
        for delivery in final_solution.drone_deliveries:
            if len(delivery) == 4:
                drone_id, launch_node, dest_node, _ = delivery
            else:
                # Old format support
                drone_id, launch_node, dest_node = delivery
            launch_coords = problem['coordinates'][launch_node]
            dest_coords = problem['coordinates'][dest_node]
            drone_routes_for_plot[drone_id].append((launch_coords, dest_coords))

        plot_routes(
            problem['coordinates'],
            truck_route_for_plot,
            drone_routes_for_plot,
            problem['num_drones_type1'],
            f"Final Optimized Route (ALNS Result) [{args.metric_truck}/{args.metric_drone}]",
            filename=f"{prefix}final_solution_plot.png" if prefix else "final_solution_plot.png"
        )
        print(f"Final route saved as '{prefix}final_solution_plot.png'." if prefix else "Final route saved as 'final_solution_plot.png'.")

        plot_history(history, filename=f"{prefix}objective_history.png" if prefix else "objective_history.png")
        print(f"Objective function history saved as '{prefix}objective_history.png'." if prefix else "Objective function history saved as 'objective_history.png'.")
