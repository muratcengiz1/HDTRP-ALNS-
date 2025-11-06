# operators.py (UPDATED: + path_removal destroy, + drone_rescheduler repair)

import random
import math
import numpy as np

EPS = 1e-9  # tie-breaking tolerance


class Solution:
    """
    Holds a solution (route, tasks, cost).
    drone_deliveries elements are: (drone_id, launch_node, customer_node, visit_idx)
    """

    def __init__(self, truck_route, drone_deliveries, objective=0.0):
        self.truck_route = list(truck_route)
        self.drone_deliveries = list(drone_deliveries)
        self.objective = float(objective)

    def copy(self):
        return Solution(self.truck_route.copy(), self.drone_deliveries.copy(), self.objective)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _reindex_drone_deliveries(truck_route, drone_deliveries):
    """Recompute visit_idx based on current truck_route; drop tasks whose launch is not in route."""
    index_of = {node: i for i, node in enumerate(truck_route)}
    new_delivs = []
    for item in drone_deliveries:
        if len(item) == 3:  # legacy: (l, launch, cust)
            l, launch, cust = item
            v_idx = index_of.get(launch, None)
            if v_idx is not None:
                new_delivs.append((l, launch, cust, v_idx))
        else:
            l, launch, cust, _ = item
            v_idx = index_of.get(launch, None)
            if v_idx is not None:
                new_delivs.append((l, launch, cust, v_idx))
    return new_delivs


def _battery_used(deliveries, battery_consumption_drone):
    bu = None
    for (l, launch, cust, _) in deliveries:
        if bu is None:
            bu = np.zeros(battery_consumption_drone.shape[0], dtype=float)
        bu[l] += battery_consumption_drone[l][launch][cust]
    if bu is None:
        bu = np.zeros(battery_consumption_drone.shape[0], dtype=float)
    return bu


def _used_mask_per_visit(truck_route, deliveries, num_drones):
    used = {i: np.zeros(num_drones, dtype=bool) for i in range(len(truck_route))}
    for (l, _, _, v_idx) in deliveries:
        if 0 <= v_idx < len(truck_route):
            used[v_idx][l] = True
    return used


def _euclid(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


# ---------------------------------------------------------------------
# Objective and validity
# ---------------------------------------------------------------------

def calculate_objective(truck_route, drone_deliveries, **problem_data):
    """
    Z = truck travel time + sum over stops of max per-drone task time.
    Returns +inf if constraints are violated.
    """
    travel_time_truck = problem_data['travel_time_truck']
    time_required_drone = problem_data['time_required_drone']
    battery_consumption_drone = problem_data['battery_consumption_drone']
    num_customers = problem_data['num_customers']
    num_drones = problem_data['num_drones']

    customer_demands = problem_data.get('customer_demands', None)
    truck_capacity = problem_data.get('truck_capacity', None)
    require_full_cover = problem_data.get('require_full_cover', False)

    # Route validity
    if not truck_route or truck_route[0] != 0 or truck_route[-1] != num_customers + 1:
        return float('inf')

    # Reindex drone tasks according to current route
    drone_deliveries = _reindex_drone_deliveries(truck_route, drone_deliveries)

    # Coverage and overlaps
    truck_customers = set(truck_route[1:-1])
    drone_customers = {c for (_, _, c, _) in drone_deliveries}
    if len(truck_customers & drone_customers) > 0:
        return float('inf')
    if require_full_cover:
        served = truck_customers | drone_customers
        if served != set(range(1, num_customers + 1)):
            return float('inf')

    # Capacity feasibility (single-tour load on truck)
    if customer_demands is not None and truck_capacity is not None:
        total_truck_load = sum(customer_demands[i] for i in truck_customers)
        if total_truck_load > truck_capacity + 1e-12:
            return float('inf')

    # Drone constraints per visit + total battery per drone
    used = _used_mask_per_visit(truck_route, drone_deliveries, num_drones)
    bu = np.zeros(num_drones, dtype=float)
    for (l, launch, cust, v_idx) in drone_deliveries:
        if not (0 <= v_idx < len(truck_route)):
            return float('inf')
        if truck_route[v_idx] != launch:
            return float('inf')
        if cust in (0, num_customers + 1):
            return float('inf')
        # at most one task per drone per stop
        if used[v_idx][l] and sum(1 for x in drone_deliveries if x[3] == v_idx and x[0] == l) > 1:
            return float('inf')
        bu[l] += battery_consumption_drone[l][launch][cust]
        if bu[l] > 1.0 + 1e-12:
            return float('inf')

    # Truck travel time
    truck_travel_time = 0.0
    for i in range(len(truck_route) - 1):
        a, b = truck_route[i], truck_route[i + 1]
        truck_travel_time += travel_time_truck[a][b]

    # Waiting at each stop
    total_waiting_time = 0.0
    for v_idx, _ in enumerate(truck_route):
        per_drone_time = np.zeros(num_drones, dtype=float)
        has_any = False
        for (l, launch, cust, vv) in drone_deliveries:
            if vv == v_idx:
                per_drone_time[l] += time_required_drone[l][launch][cust]
                has_any = True
        if has_any:
            total_waiting_time += float(np.max(per_drone_time))

    return truck_travel_time + total_waiting_time


# ---------------------------------------------------------------------
# DESTROY operators
# ---------------------------------------------------------------------

def random_removal(solution: Solution, num_to_remove: int, **kwargs):
    """Remove a random subset of customers (from both truck and drone sets)."""
    destroyed = solution.copy()

    all_customers = list(set(solution.truck_route[1:-1]) | {d[2] for d in solution.drone_deliveries})
    if not all_customers:
        return destroyed, []

    num_to_remove = min(max(1, num_to_remove), len(all_customers))
    removed_customers = random.sample(all_customers, num_to_remove)

    # Remove from truck
    destroyed.truck_route = [n for n in destroyed.truck_route if n not in removed_customers]

    # Remove drone tasks whose customer is removed or whose launch is not in route
    kept = []
    route_nodes = set(destroyed.truck_route)
    for (l, launch, cust, v_idx) in destroyed.drone_deliveries:
        if cust in removed_customers:
            continue
        if launch not in route_nodes:
            continue
        kept.append((l, launch, cust, v_idx))
    destroyed.drone_deliveries = _reindex_drone_deliveries(destroyed.truck_route, kept)

    return destroyed, removed_customers


def worst_removal(solution: Solution, num_to_remove: int, **kwargs):
    """Remove customers with highest marginal cost (truck detour + drone task time)."""
    travel_time_truck = kwargs['travel_time_truck']
    time_required_drone = kwargs['time_required_drone']

    destroyed = solution.copy()
    costs = []

    # Truck detour contributions
    for i in range(1, len(solution.truck_route) - 1):
        prev, cust, nxt = solution.truck_route[i - 1], solution.truck_route[i], solution.truck_route[i + 1]
        detour = (travel_time_truck[prev][cust] + travel_time_truck[cust][nxt]) - travel_time_truck[prev][nxt]
        costs.append((detour, cust))

    # Drone task times
    for (drone, launch, cust, _) in solution.drone_deliveries:
        costs.append((time_required_drone[drone][launch][cust], cust))

    if not costs:
        return destroyed, []

    costs.sort(key=lambda x: x[0], reverse=True)
    num_to_remove = min(max(1, num_to_remove), len(costs))
    removed_customers = [cust for _, cust in costs[:num_to_remove]]

    # Remove and reindex
    destroyed.truck_route = [n for n in destroyed.truck_route if n not in removed_customers]
    kept = []
    route_nodes = set(destroyed.truck_route)
    for (l, launch, cust, v_idx) in destroyed.drone_deliveries:
        if cust in removed_customers:
            continue
        if launch not in route_nodes:
            continue
        kept.append((l, launch, cust, v_idx))
    destroyed.drone_deliveries = _reindex_drone_deliveries(destroyed.truck_route, kept)

    return destroyed, removed_customers


def shaw_relatedness_removal(solution: Solution, num_to_remove: int, **kwargs):
    """Shaw (relatedness) removal tailored for T&D using Euclidean + route position + mode similarity."""
    coordinates = kwargs['coordinates']
    destroyed = solution.copy()

    truck_customers = list(set(solution.truck_route[1:-1]))
    drone_customers = list({c for (_, _, c, _) in solution.drone_deliveries})
    all_customers = list(set(truck_customers) | set(drone_customers))

    if not all_customers:
        return destroyed, []

    pos_in_route = {node: idx for idx, node in enumerate(solution.truck_route)}

    def _mode(c):
        t = c in set(truck_customers)
        d = c in set(drone_customers)
        return 2 if (t and d) else (0 if t else 1)

    w1, w2, w3 = 1.0, 0.2, 1.0

    seed = random.choice(all_customers)
    removed = [seed]

    def relatedness(i, j):
        pi, pj = pos_in_route.get(i, None), pos_in_route.get(j, None)
        r1 = _euclid(coordinates[i], coordinates[j])                      # spatial closeness
        r2 = abs(pi - pj) if (pi is not None and pj is not None) else 0.0  # route proximity
        r3 = 1.0 if _mode(i) == _mode(j) else 0.0                           # same-mode bonus
        return w1 * r1 + w2 * r2 + w3 * r3

    candidates = set(all_customers) - set(removed)
    target = min(max(1, num_to_remove), len(all_customers))
    while len(removed) < target and candidates:
        best_c, best_val = None, None
        for c in candidates:
            val = min(relatedness(c, r) for r in removed)
            if (best_val is None or
                val < best_val - EPS or
                (abs(val - best_val) <= EPS and random.random() < 0.5)):
                best_val = val
                best_c = c
        removed.append(best_c)
        candidates.remove(best_c)

    destroyed.truck_route = [n for n in destroyed.truck_route if n not in removed]
    kept = []
    route_nodes = set(destroyed.truck_route)
    for (l, launch, cust, v_idx) in destroyed.drone_deliveries:
        if cust in removed:
            continue
        if launch not in route_nodes:
            continue
        kept.append((l, launch, cust, v_idx))
    destroyed.drone_deliveries = _reindex_drone_deliveries(destroyed.truck_route, kept)

    return destroyed, removed


def path_removal(solution: Solution, num_to_remove: int, **kwargs):
    """
    Segment-ruin (path removal) destroy operator.
    - Kamyon rotası üzerindeki ardışık bir müşteri segmentini söküp çıkarır.
    - Bu müşterilere bağlı drone görevlerini de (müşteri veya launch düştüyse) siler.
    """
    destroyed = solution.copy()

    # İç müşteri düğümleri (depotlar hariç)
    inner = destroyed.truck_route[1:-1]
    if not inner:
        return destroyed, []

    # Kaç müşteri sökülecek?
    k = min(max(1, num_to_remove), len(inner))

    # Başlangıç indexini rastgele seç (segment: start .. start+k-1)
    start = random.randint(0, len(inner) - k)
    segment = set(inner[start:start + k])

    # Kamyon rotasından segmenti çıkar
    new_route = [destroyed.truck_route[0]] + [n for n in inner if n not in segment] + [destroyed.truck_route[-1]]
    destroyed.truck_route = new_route

    # Drone görevlerini filtrele:
    # - Müşteri segmentteyse sil
    # - Launch artık rotada yoksa sil
    route_nodes = set(destroyed.truck_route)
    kept = []
    for (l, launch, cust, v_idx) in destroyed.drone_deliveries:
        if cust in segment:
            continue
        if launch not in route_nodes:
            continue
        kept.append((l, launch, cust, v_idx))

    destroyed.drone_deliveries = _reindex_drone_deliveries(destroyed.truck_route, kept)
    removed_customers = list(segment)
    return destroyed, removed_customers


# ---------------------------------------------------------------------
# REPAIR operators (with randomness on ties)
# ---------------------------------------------------------------------

def _trial_truck_insert(temp, cust, pos, current_delivs, problem_data, capacity_precheck=True):
    customer_demands = problem_data.get('customer_demands', None)
    truck_capacity = problem_data.get('truck_capacity', None)

    trial_route = temp.truck_route[:pos] + [cust] + temp.truck_route[pos:]

    if capacity_precheck and customer_demands is not None and truck_capacity is not None:
        truck_nodes = set(trial_route[1:-1])
        total_load = sum(customer_demands[i] for i in truck_nodes)
        if total_load > truck_capacity + 1e-12:
            return None, float('inf')

    trial_delivs = _reindex_drone_deliveries(trial_route, current_delivs)
    cost = calculate_objective(trial_route, trial_delivs, **{**problem_data, 'require_full_cover': False})
    return (trial_route, trial_delivs), cost


def _trial_drone_insert(temp, cust, v_idx, l, current_delivs, problem_data):
    num_drones = problem_data['num_drones']
    battery_consumption_drone = problem_data['battery_consumption_drone']

    bu = _battery_used(current_delivs, battery_consumption_drone)
    used = _used_mask_per_visit(temp.truck_route, current_delivs, num_drones)

    if not (0 <= v_idx < len(temp.truck_route)):
        return None, float('inf')
    launch = temp.truck_route[v_idx]
    if launch in (0, problem_data['num_customers'] + 1):
        return None, float('inf')
    if used[v_idx][l]:
        return None, float('inf')
    mb = battery_consumption_drone[l][launch][cust]
    if mb <= 0 or (bu[l] + mb) > 1.0 + 1e-12:
        return None, float('inf')

    trial_delivs = current_delivs + [(l, launch, cust, v_idx)]
    cost = calculate_objective(temp.truck_route, trial_delivs, **{**problem_data, 'require_full_cover': False})
    return (temp.truck_route, trial_delivs), cost


def best_insertion(destroyed_solution: Solution, removed_customers: list, problem_data: dict):
    """Greedy best-cost insertion over truck positions + drone tasks, with random tie-breaking."""
    temp = destroyed_solution.copy()

    for cust in removed_customers:
        current_delivs = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)

        # Collect candidates
        truck_candidates = []  # (pos, cost)
        for pos in range(1, len(temp.truck_route)):
            res, cost = _trial_truck_insert(temp, cust, pos, current_delivs, problem_data)
            if np.isfinite(cost):
                truck_candidates.append((pos, cost))

        drone_candidates = []  # (v_idx, l, cost)
        for v_idx in range(len(temp.truck_route)):
            for l in range(problem_data['num_drones']):
                res, cost = _trial_drone_insert(temp, cust, v_idx, l, current_delivs, problem_data)
                if np.isfinite(cost):
                    drone_candidates.append((v_idx, l, cost))

        # Pick best with randomness on ties within EPS
        best_move = None
        best_cost = float('inf')

        if truck_candidates:
            truck_candidates.sort(key=lambda x: x[1])
            best_cost = truck_candidates[0][1]
            near = [c for c in truck_candidates if c[1] <= best_cost + EPS]
            pos = random.choice(near)[0]
            best_move = ('truck', pos, best_cost)

        if drone_candidates:
            drone_candidates.sort(key=lambda x: x[2])
            d_best = drone_candidates[0][2]
            d_near = [c for c in drone_candidates if c[2] <= d_best + EPS]
            v_idx, l, _ = random.choice(d_near)
            if best_move is None or d_best + EPS < best_cost:
                best_move = ('drone', v_idx, l, d_best)

        # Apply
        if best_move is None:
            pos = len(temp.truck_route) - 1
            temp.truck_route.insert(pos, cust)
            temp.drone_deliveries = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)
        elif best_move[0] == 'truck':
            _, pos, _ = best_move
            temp.truck_route.insert(pos, cust)
            temp.drone_deliveries = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)
        else:
            _, v_idx, l, _ = best_move
            launch_node = temp.truck_route[v_idx]
            temp.drone_deliveries.append((l, launch_node, cust, v_idx))

    temp.drone_deliveries = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)
    temp.objective = calculate_objective(
        temp.truck_route, temp.drone_deliveries, **{**problem_data, 'require_full_cover': True}
    )
    return temp


def k_regret_insertion(destroyed_solution: Solution, removed_customers: list, problem_data: dict, k: int = 3):
    """
    General k-regret insertion with random tie-breaking.
    For each candidate customer, consider its top-k cheapest insertion costs
    (over both truck positions and drone tasks). Regret = sum_{i=2..k}(c_i - c_1).
    Insert the customer with maximal regret; break ties by smallest c1 (with randomness).
    Robust to INF/NaN by falling back to the best-scored candidate.
    """
    temp = destroyed_solution.copy()

    remaining = list(removed_customers)
    while remaining:
        scores = []  # (regret, c1, cust, topk)
        for cust in remaining:
            current_delivs = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)
            costs = []  # entries: (kind, data, cost)

            # Truck insertions
            for pos in range(1, len(temp.truck_route)):
                res, cost = _trial_truck_insert(temp, cust, pos, current_delivs, problem_data)
                if np.isfinite(cost):
                    costs.append(('truck', pos, cost))

            # Drone insertions
            for v_idx in range(len(temp.truck_route)):
                for l in range(problem_data['num_drones']):
                    res, cost = _trial_drone_insert(temp, cust, v_idx, l, current_delivs, problem_data)
                    if np.isfinite(cost):
                        costs.append(('drone', (v_idx, l), cost))

            if not costs:
                # ensure we have at least one placeholder move (forces insertion)
                costs = [('truck', len(temp.truck_route) - 1, float('inf'))]

            costs.sort(key=lambda x: x[2])
            # randomize within EPS around best cost to avoid determinism
            bestc = costs[0][2]
            first_ties = [x for x in costs if x[2] <= bestc + EPS]
            random.shuffle(first_ties)
            rest = [x for x in costs if x[2] > bestc + EPS]
            costs = first_ties + rest

            topk = costs[:max(1, k)]
            c1 = topk[0][2]
            regret = sum(x[2] - c1 for x in topk[1:]) if len(topk) > 1 else 0.0
            scores.append((regret, c1, cust, topk))

        # Choose with regret then c1; handle INF/NaN robustly
        scores.sort(key=lambda x: (-x[0], x[1]))
        best_regret, best_c1 = scores[0][0], scores[0][1]
        if math.isfinite(best_regret) and math.isfinite(best_c1):
            ties = [s for s in scores if abs(s[0] - best_regret) <= EPS and abs(s[1] - best_c1) <= EPS]
            chosen = random.choice(ties) if ties else scores[0]
        else:
            chosen = scores[0]  # safe fallback

        _, _, chosen_cust, topk = chosen

        # Apply the best (cheapest) move among its top-k
        best_move = topk[0]
        kind = best_move[0]
        if kind == 'truck':
            pos = best_move[1]
            current_delivs = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)
            temp.truck_route.insert(pos, chosen_cust)
            temp.drone_deliveries = _reindex_drone_deliveries(temp.truck_route, current_delivs)
        else:
            v_idx, l = best_move[1]
            launch_node = temp.truck_route[v_idx]
            temp.drone_deliveries.append((l, launch_node, chosen_cust, v_idx))

        remaining.remove(chosen_cust)

    temp.drone_deliveries = _reindex_drone_deliveries(temp.truck_route, temp.drone_deliveries)
    temp.objective = calculate_objective(
        temp.truck_route, temp.drone_deliveries, **{**problem_data, 'require_full_cover': True}
    )
    return temp


def two_regret_insertion(destroyed_solution: Solution, removed_customers: list, problem_data: dict):
    return k_regret_insertion(destroyed_solution, removed_customers, problem_data, k=2)


def drone_rescheduler(solution: Solution, removed_customers, problem_data):
    """
    Problem-specific repair operator:
    - Öncelik: Çıkarılmış müşterileri kamyon duraklarına DRONE teslimatı olarak
      ekleyip toplam bekleme (per-stop max per-drone time) artışını minimize etmek.
    - Drone ekleme mümkün değilse kamyona (truck insertion) ekler.
    - Her müşteri için tüm (visit, drone) kombinasyonlarını tarar, en düşük objektifli
      hamleyi uygular. Gerekirse kamyon insertion'a düşer.
    """
    if not removed_customers:
        return solution

    temp = solution.copy()

    # Müşteri sırası: isteğe bağlı olarak rastgele ya da "en zor" müşteriler önce. Basit: karıştır.
    random.shuffle(removed_customers)

    for cust in removed_customers:
        best_move = None   # ('drone', v_idx, l, new_delivs) veya ('truck', pos, (new_rt, new_del))
        best_cost = float('inf')

        # Mevcut görevler (kopya ile denenecek)
        current_delivs = list(temp.drone_deliveries)

        # --- DRONE denemeleri ---
        for v_idx in range(len(temp.truck_route)):
            for l in range(problem_data['num_drones']):
                res, new_cost = _trial_drone_insert(temp, cust, v_idx, l, current_delivs, problem_data)
                if math.isfinite(new_cost) and new_cost + EPS < best_cost:
                    best_cost = new_cost
                    # res: (route_same, trial_delivs)
                    if res is not None:
                        best_move = ('drone', v_idx, l, res[1])

        # --- TRUCK denemeleri (fallback veya daha iyi olduğu için) ---
        for pos in range(1, len(temp.truck_route)):  # depolar arasına ekleme
            res, new_cost = _trial_truck_insert(temp, cust, pos, current_delivs, problem_data)
            if math.isfinite(new_cost) and new_cost + EPS < best_cost:
                best_cost = new_cost
                if res is not None:
                    best_move = ('truck', pos, res)  # res: (new_rt, new_del)

        # --- En iyi hamleyi uygula ---
        if best_move is None:
            # Hiçbiri feasible değilse güvenli fallback: tour sonuna truck ekle
            pos = len(temp.truck_route) - 1
            res, _ = _trial_truck_insert(temp, cust, pos, current_delivs, problem_data, capacity_precheck=False)
            if res is not None:
                new_rt, new_del = res
                temp.truck_route = new_rt
                temp.drone_deliveries = _reindex_drone_deliveries(new_rt, new_del)
                temp.objective = calculate_objective(new_rt, temp.drone_deliveries, **{**problem_data, 'require_full_cover': True})
            continue

        if best_move[0] == 'drone':
            _, v_idx, l, new_delivs = best_move
            temp.drone_deliveries = _reindex_drone_deliveries(temp.truck_route, new_delivs)
            temp.objective = calculate_objective(
                temp.truck_route, temp.drone_deliveries, **{**problem_data, 'require_full_cover': True}
            )
        else:
            _, pos, res = best_move
            new_rt, new_del = res
            temp.truck_route = new_rt
            temp.drone_deliveries = _reindex_drone_deliveries(new_rt, new_del)
            temp.objective = calculate_objective(
                new_rt, temp.drone_deliveries, **{**problem_data, 'require_full_cover': True}
            )

    return temp


# ---------------------------------------------------------------------
# Simple local search: 2-opt over truck route
# ---------------------------------------------------------------------

def two_opt_truck(solution: Solution, problem_data: dict):
    rt = solution.truck_route
    if len(rt) <= 4:
        return solution

    best = solution.copy()
    best_cost = calculate_objective(
        best.truck_route, best.drone_deliveries, **{**problem_data, 'require_full_cover': True}
    )
    improved = True

    while improved:
        improved = False
        n = len(rt)
        for i in range(1, n - 2):
            for k in range(i + 1, n - 1):
                new_rt = rt[:i] + rt[i:k+1][::-1] + rt[k+1:]
                new_del = _reindex_drone_deliveries(new_rt, best.drone_deliveries)
                cost = calculate_objective(
                    new_rt, new_del, **{**problem_data, 'require_full_cover': True}
                )
                if cost + 1e-12 < best_cost:
                    best_cost = cost
                    rt = new_rt
                    best = Solution(rt, new_del, best_cost)
                    improved = True
                    break
            if improved:
                break

    return best
