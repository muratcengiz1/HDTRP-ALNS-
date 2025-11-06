# plot_routes.py (Dynamic scaling + auto show)

import matplotlib.pyplot as plt
import numpy as np


def plot_routes(coordinates, truck_route_coords, drone_routes_by_drone, num_drones_type1, title,
                filename="route_plot.png"):
    """Visualizes the given routes and saves them to a file with dynamic scaling."""
    plt.figure(figsize=(10, 10))
    truck_color = 'blue'
    type1_drone_color = 'darkorange'
    type2_drone_color = 'green'

    # Plot all customer points
    plt.scatter(coordinates[1:-1, 0], coordinates[1:-1, 1], c='gray', marker='o', label='Customers')

    # Plot the depot
    plt.scatter(coordinates[0, 0], coordinates[0, 1], c='red', marker='s', s=150, label='Depot', zorder=5)

    # Truck route
    for i, (start, end) in enumerate(truck_route_coords):
        label = "Truck Route" if i == 0 else ""
        plt.plot([start[0], end[0]], [start[1], end[1]],
                 marker='o', color=truck_color, label=label, zorder=3, linewidth=2)

    # Drone routes
    drone_type_1_labeled = False
    drone_type_2_labeled = False
    for l, drone_routes in enumerate(drone_routes_by_drone):
        if not drone_routes:
            continue

        if l < num_drones_type1:
            color = type1_drone_color
            drone_type_label = "Drone Type 1"
            is_labeled = drone_type_1_labeled
        else:
            color = type2_drone_color
            drone_type_label = "Drone Type 2"
            is_labeled = drone_type_2_labeled

        for i, (start, end) in enumerate(drone_routes):
            label = drone_type_label if not is_labeled and i == 0 else ""
            plt.plot([start[0], end[0]], [start[1], end[1]],
                     marker='x', linestyle='--', color=color, label=label, zorder=4, linewidth=1.5)

        if drone_routes and not is_labeled:
            if l < num_drones_type1:
                drone_type_1_labeled = True
            else:
                drone_type_2_labeled = True

    # === Dynamic scaling for axes ===
    xmin, xmax = coordinates[:, 0].min(), coordinates[:, 0].max()
    ymin, ymax = coordinates[:, 1].min(), coordinates[:, 1].max()

    pad_x = (xmax - xmin) * 0.1 if xmax > xmin else 0.1
    pad_y = (ymax - ymin) * 0.1 if ymax > ymin else 0.1

    plt.xlim(xmin - pad_x, xmax + pad_x)
    plt.ylim(ymin - pad_y, ymax + pad_y)

    plt.xticks(np.linspace(xmin, xmax, 8))
    plt.yticks(np.linspace(ymin, ymax, 8))

    plt.title(title, fontsize=16)
    plt.xlabel("X Coordinate (km)", fontsize=12)
    plt.ylabel("Y Coordinate (km)", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)

    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), fontsize=10)

    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()

    # Save and show
    plt.savefig(filename)
    plt.show()
    plt.close()
