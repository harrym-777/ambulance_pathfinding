import heapq
import math
import time
import random
import osmnx as ox
import matplotlib.pyplot as plt

ROAD_SPEED = { #in mph
    "motorway": 70,
    "trunk": 60,
    "primary": 50,
    "secondary": 40,
    "tertiary": 30,
    "residential": 20,
    "unclassified": 25
}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def heuristic(u, v, G):
    lat1, lon1 = G.nodes[u]["y"], G.nodes[u]["x"]
    lat2, lon2 = G.nodes[v]["y"], G.nodes[v]["x"]

    dist_km = haversine_km(lat1, lon1, lat2, lon2)

    fastest_mph = max(ROAD_SPEED.values())
    dist_miles = dist_km * 0.621371

    return (dist_miles / fastest_mph) * 60  # minutes


# -----------------------------
# EDGE TRAVEL TIME
# -----------------------------
def get_edge_time(data):
    road = data.get("highway", "unclassified")

    if isinstance(road, list):
        road = road[0]

    speed = ROAD_SPEED.get(road, 25)

    length_km = data.get("length", 0) / 1000
    length_miles = length_km * 0.621371

    return (length_miles / speed) * 60  # minutes


# -----------------------------
# A* ALGORITHM (FIXED)
# -----------------------------
def a_star(G, start, goal):

    open_set = [(0, start)]
    came_from = {start: None}

    g_score = {start: 0}
    visited = set()
    explored = []

    while open_set:

        _, current = heapq.heappop(open_set)

        if current in visited:
            continue

        visited.add(current)
        explored.append(current)

        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            return path[::-1], g_score[goal], explored

        for neighbour, data in G[current].items():
            for _, edge_data in data.items():

                travel_time = get_edge_time(edge_data)
                tentative_g = g_score[current] + travel_time

                if neighbour not in g_score or tentative_g < g_score[neighbour]:
                    g_score[neighbour] = tentative_g
                    came_from[neighbour] = current

                    f_score = tentative_g + heuristic(neighbour, goal, G)
                    heapq.heappush(open_set, (f_score, neighbour))

    return None, None, explored


# -----------------------------
# INCIDENT GENERATION (FIXED)
# -----------------------------
def random_edge_node(G):
    u, v, k = random.choice(list(G.edges(keys=True)))
    return random.choice([u, v])


# -----------------------------
# PRINT SUMMARY
# -----------------------------
def print_summary(path, time_taken, explored, runtime):
    print("\n--- Route Summary ---")
    print(f"Estimated travel time: {time_taken:.2f} minutes")
    print(f"Nodes explored: {len(explored)}")
    print(f"Runtime: {runtime:.4f} seconds")


# -----------------------------
# PLOTTING
# -----------------------------
def plot_route(G, path, start, goal):

    fig, ax = ox.plot_graph_route(
        G,
        path,
        route_linewidth=4,
        node_size=0,
        show=False,
        close=False
    )

    x_start = G.nodes[start]["x"]
    y_start = G.nodes[start]["y"]

    x_goal = G.nodes[goal]["x"]
    y_goal = G.nodes[goal]["y"]

    ax.scatter(x_start, y_start, c="blue", s=100, label="Incident")
    ax.scatter(x_goal, y_goal, c="red", s=100, label="Hospital")

    ax.legend()
    plt.show()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":

    print("Loading hospital location...")

    gdf = ox.geocode_to_gdf("Trafford General Hospital, Manchester, UK")
    point = gdf.geometry.iloc[0].centroid
    hospital_lat, hospital_lon = point.y, point.x

    print("Downloading road network...")

    G = ox.graph_from_point(
        (hospital_lat, hospital_lon),
        dist=3000,
        network_type="drive",
        simplify=True
    )

    G = ox.truncate.largest_component(G, strongly=True)

    goal = ox.nearest_nodes(G, hospital_lon, hospital_lat)
    start = random_edge_node(G)

    print("Running A* search...")

    t0 = time.time()
    path, total_time, explored = a_star(G, start, goal)
    runtime = time.time() - t0

    if path is None:
        print("No route found")
    else:
        print_summary(path, total_time, explored, runtime)
        plot_route(G, path, start, goal)