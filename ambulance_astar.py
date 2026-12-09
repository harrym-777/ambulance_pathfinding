import heapq
import math
import time
import random
import osmnx as ox
import matplotlib.pyplot as plt

ROAD_SPEED = { #speeds in mph
    "motorway": 70,
    "trunk": 60,
    "primary": 50,
    "secondary": 40,
    "tertiary": 30,
    "residential": 20,
    "unclassified": 25
}


def haversine_km(lat1, lon1, lat2, lon2): #more accurate than euclidean, could have used either though really since i had to limit the map size to smaller than i wanted
    R = 6371 #earth's radius
    p1, p2 = math.radians(lat1), math.radians(lat2) #convert to radians
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2 #haversine formula - trig
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a)) #converts to distance


def heuristic(u, v, G): #heuristic assuming max speed and straight line so will be admissible for A* as it will never overestimate the true cost
    lat1, lon1 = G.nodes[u]["y"], G.nodes[u]["x"]
    lat2, lon2 = G.nodes[v]["y"], G.nodes[v]["x"]

    dist_km = haversine_km(lat1, lon1, lat2, lon2) #straight line distance

    fastest_mph = max(ROAD_SPEED.values())
    dist_miles = dist_km * 0.621371

    return (dist_miles / fastest_mph) * 60 #gets time taken in minutes


def get_edge_time(data): #time taken to traverse an edge
    road = data.get("highway", "unclassified")

    if isinstance(road, list):
        road = road[0] #takes first road type, can be multiple

    speed = ROAD_SPEED.get(road, 25) #default 25mph if not in dictionary

    length_km = data.get("length", 0) / 1000
    length_miles = length_km * 0.621371

    return (length_miles / speed) * 60 #gets time taken in minutes


def a_star(G, start, goal):

    open_set = [(0, start)]
    came_from = {start: None} #to rebuild path

    g_score = {start: 0}
    visited = set()
    explored = []

    while open_set:

        _, current = heapq.heappop(open_set) #removes node with lowest priority

        if current in visited: #if node has already been visited then skip
            continue

        visited.add(current)
        explored.append(current)

        if current == goal: #stop search, optimal route found, rebuild path
            path = []
            while current is not None: #works back from goal to start using came_from
                path.append(current)
                current = came_from[current]
            return path[::-1], g_score[goal], explored #reverse path so it goes from start to goal, return time taken and explored nodes

        for neighbour, data in G[current].items(): #data is a dict of dicts, outer for neighbours, inner for multiple edges
            for _, edge_data in data.items(): #check all edges between same nodes

                travel_time = get_edge_time(edge_data)
                tentative_g = g_score[current] + travel_time #time to reach neighbour through current node

                if neighbour not in g_score or tentative_g < g_score[neighbour]: #if its best so far, update scores and add to priority queue
                    g_score[neighbour] = tentative_g
                    came_from[neighbour] = current

                    f_score = tentative_g + heuristic(neighbour, goal, G) #estimated total time to reach goal through neighbour
                    heapq.heappush(open_set, (f_score, neighbour))

    return None, None, explored #if loop finishes without finding goal then there is no route


def random_edge_node(G): #gets random edge, returns one of the nodes as the incident location
    u, v, k = random.choice(list(G.edges(keys=True)))
    return random.choice([u, v])


def print_summary(path, time_taken, explored, runtime):
    print("\n--- Route Summary ---")
    print(f"Estimated travel time: {time_taken:.2f} minutes")
    print(f"Nodes explored: {len(explored)}")
    print(f"Runtime: {runtime:.4f} seconds")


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


if __name__ == "__main__": #only runs if executed directly

    print("Loading hospital location...")

    gdf = ox.geocode_to_gdf("Trafford General Hospital, Manchester, UK")
    point = gdf.geometry.iloc[0].centroid #ensures one central coordinate
    hospital_lat, hospital_lon = point.y, point.x

    print("Downloading road network...")

    G = ox.graph_from_point( #downloads road network within 3km in each direction from hospital, roughly 36km squared area, trying to make it larger causes the api to time out
        (hospital_lat, hospital_lon),
        dist=3000,
        network_type="drive",
        simplify=True
    )

    G = ox.truncate.largest_component(G, strongly=True) #removes smaller disconnected components so the incident wont be unreachable and improves performance

    goal = ox.nearest_nodes(G, hospital_lon, hospital_lat) #node closest to hospital
    start = random_edge_node(G) #random incident location

    print("Running A* search...")

    t0 = time.time()
    path, total_time, explored = a_star(G, start, goal)
    runtime = time.time() - t0 #time taken to run A* algorithm

    if path is None:
        print("No route found")
    else: #if a route was found, print summary and plot it
        print_summary(path, total_time, explored, runtime)
        plot_route(G, path, start, goal)
