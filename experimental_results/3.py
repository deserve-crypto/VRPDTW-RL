import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict
from matplotlib.patches import Circle

# ==============================
# 1. 参数设置
# ==============================
o, p = 20, 20                 # 网格大小 o*p
num_tasks = 25                # 任务点数量
obstacle_ratio = 0.10         # 障碍比例

# 速度
v_usv, v_uav = 1.0, 2.0

# 感知范围
s_usv, s_uav = 2.5, 2.0

# 最大通道数（一次悬停最多覆盖任务点数）
n_usv, n_uav = 6, 3

# 悬停时间（固定）
m_usv, m_uav = 2, 2

# 最大通信距离
l_comm = 6.0

# 能耗系数（可调）
k_move_usv = 1.0
k_move_uav = 1.5
k_hover_usv = 0.8
k_hover_uav = 0.5

# 强化学习参数
episodes = 300
alpha = 0.5
gamma = 0.9
epsilon = 0.2

# USV最大访问悬停点数（防止路径无限长）
MAX_USV_STOPS = 12

# UAV每次 sortie 最多访问悬停点数量（可调）
MAX_UAV_VISIT = 6

# ==============================
# 2. 初始化离散网格、障碍、任务点、起终点
# ==============================
grid_points = [(i, j) for i in range(o) for j in range(p)]

num_obstacles = int(obstacle_ratio * o * p)
obstacles = set(random.sample(grid_points, num_obstacles))

available_points = [pt for pt in grid_points if pt not in obstacles]

task_points = random.sample(available_points, num_tasks)

start_point = random.choice(available_points)
end_point = random.choice([pt for pt in available_points if pt != start_point])
start_point = (0,0)
end_point = (12,12)
# ==============================
# 3. 给每个离散点编号（用于输出）
# ==============================
point_id = {pt: idx for idx, pt in enumerate(available_points)}
id_point = {idx: pt for pt, idx in point_id.items()}

# ==============================
# 4. 基本工具函数
# ==============================
def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def travel_energy_usv(a, b):
    return k_move_usv * dist(a, b)

def travel_energy_uav(a, b):
    return k_move_uav * dist(a, b)

def hover_energy_usv():
    return k_hover_usv * m_usv

def hover_energy_uav():
    return k_hover_uav * m_uav


# ==============================
# 5. 覆盖关系预计算
# ==============================
cover_by_usv = defaultdict(list)
cover_by_uav = defaultdict(list)

for h in available_points:
    for j in task_points:
        if dist(h, j) <= s_usv:
            cover_by_usv[h].append(j)
        if dist(h, j) <= s_uav:
            cover_by_uav[h].append(j)


# ==============================
# 6. UAV Sortie构造（发射/回收点=USV节点）
# ==============================
def build_uav_sortie(usv_node, uncovered_tasks):
    feasible_uav_nodes = [u for u in available_points if dist(usv_node, u) <= l_comm]

    sortie_path = [usv_node]
    covered_now = set()

    for _ in range(MAX_UAV_VISIT):
        best_u = None
        best_gain = 0
        best_cover = None

        for u in feasible_uav_nodes:
            can_cover = [t for t in cover_by_uav[u] if t in uncovered_tasks and t not in covered_now]
            gain = min(len(can_cover), n_uav)
            if gain > best_gain:
                best_gain = gain
                best_u = u
                best_cover = can_cover

        if best_gain == 0:
            break

        sortie_path.append(best_u)

        for t in best_cover[:n_uav]:
            covered_now.add(t)

    sortie_path.append(usv_node)

    return sortie_path, covered_now


# ==============================
# 7. USV Q-learning
# ==============================
Q_usv = defaultdict(lambda: defaultdict(float))
reward_history = []  # RL训练曲线数据

def choose_action(state, candidate_actions, eps=0.2):
    if len(candidate_actions) == 0:
        return None
    if random.random() < eps:
        return random.choice(candidate_actions)
    else:
        return max(candidate_actions, key=lambda a: Q_usv[state][a])

def evaluate_solution(usv_path):
    uncovered = set(task_points)
    uav_sorties = []
    total_energy = 0.0

    usv_covered_map = defaultdict(list)  # usv_hover_node -> tasks
    uav_covered_map = defaultdict(list)  # uav_hover_node -> tasks

    for i in range(len(usv_path)-1):
        total_energy += travel_energy_usv(usv_path[i], usv_path[i+1])

    for h in usv_path[1:-1]:
        total_energy += hover_energy_usv()

        # USV覆盖
        usv_cover = [t for t in cover_by_usv[h] if t in uncovered]
        selected_usv_tasks = usv_cover[:n_usv]
        for t in selected_usv_tasks:
            uncovered.remove(t)
        usv_covered_map[h].extend(selected_usv_tasks)

        # UAV sortie覆盖
        sortie_path, covered_by_sortie = build_uav_sortie(h, uncovered)

        if len(sortie_path) > 2:
            for k in range(len(sortie_path)-1):
                total_energy += travel_energy_uav(sortie_path[k], sortie_path[k+1])

            num_hover_points = len(sortie_path) - 2
            total_energy += num_hover_points * hover_energy_uav()

            # 记录 UAV 每个悬停点覆盖哪些任务
            for node in sortie_path[1:-1]:
                possible_tasks = [t for t in cover_by_uav[node] if t in uncovered]
                selected_tasks = possible_tasks[:n_uav]
                for t in selected_tasks:
                    uncovered.remove(t)
                uav_covered_map[node].extend(selected_tasks)

            uav_sorties.append(sortie_path)

    covered_tasks = set(task_points) - uncovered
    return total_energy, uav_sorties, covered_tasks, usv_covered_map, uav_covered_map


# ==============================
# 8. 强化学习训练USV路径
# ==============================
best_usv_path = None
best_energy = float("inf")
best_uav_sorties = None
best_usv_map = None
best_uav_map = None

for ep in range(episodes):
    current = start_point
    usv_path = [current]

    for step in range(MAX_USV_STOPS):
        candidate_actions = random.sample(available_points, min(40, len(available_points)))
        candidate_actions = [a for a in candidate_actions if a != current]

        action = choose_action(current, candidate_actions, epsilon)
        if action is None:
            break

        usv_path.append(action)
        current = action

        if dist(current, end_point) < 2:
            break

    usv_path.append(end_point)

    energy, uav_sorties, covered_tasks, usv_map, uav_map = evaluate_solution(usv_path)

    reward =  - energy
    reward_history.append(-reward)  # 记录训练奖励曲线

    # reward = len(covered_tasks) * 50 - energy
    # reward_history.append(reward)  # 记录训练奖励曲线

    for i in range(len(usv_path)-2):
        s = usv_path[i]
        a = usv_path[i+1]
        s_next = usv_path[i+1]

        Q_usv[s][a] = (1-alpha) * Q_usv[s][a] + alpha * (reward + gamma * max(Q_usv[s_next].values(), default=0))

    if len(covered_tasks) == len(task_points) and energy < best_energy:
        best_energy = energy
        best_usv_path = usv_path
        best_uav_sorties = uav_sorties
        best_usv_map = usv_map
        best_uav_map = uav_map

if best_usv_path is None:
    best_usv_path = usv_path
    best_energy, best_uav_sorties, covered_tasks, best_usv_map, best_uav_map = evaluate_solution(best_usv_path)


# ==============================
# 9. 输出悬停点信息
# ==============================
usv_hover_points = best_usv_path[1:-1]
uav_hover_points = list(best_uav_map.keys())

print("\n==================== (1) Hover Point Coordinates and IDs ====================")
print("\n[USV Hover Points]")
for idx, pt in enumerate(usv_hover_points, 1):
    print(f"USV-H{idx}: ID={point_id[pt]}, Coord={pt}, Covered Tasks={len(best_usv_map[pt])}")

print("\n[UAV Hover Points]")
for idx, pt in enumerate(uav_hover_points, 1):
    print(f"UAV-H{idx}: ID={point_id[pt]}, Coord={pt}, Covered Tasks={len(best_uav_map[pt])}")


# ==============================
# 10. 输出访问顺序
# ==============================
print("\n==================== (2) Visiting Sequence ====================")
print("\n[USV Visiting Path Sequence]")
for k, node in enumerate(best_usv_path):
    print(f"Step {k}: ID={point_id.get(node, 'N/A')}, Coord={node}")

print("\n[UAV Sorties Visiting Sequence]")
for sortie_id, sortie in enumerate(best_uav_sorties):
    print(f"\n--- UAV Sortie {sortie_id+1} ---")
    for k, node in enumerate(sortie):
        print(f"  Step {k}: ID={point_id.get(node, 'N/A')}, Coord={node}")


# ==============================
# 11. 输出 UAV/USV 覆盖任务点明细
# ==============================
print("\n==================== (3) Coverage Details ====================")
print("\n[USV Coverage]")
for h, tasks in best_usv_map.items():
    print(f"USV Hover Node ID={point_id[h]}, Coord={h} covers tasks: {tasks}")

print("\n[UAV Coverage]")
for h, tasks in best_uav_map.items():
    print(f"UAV Hover Node ID={point_id[h]}, Coord={h} covers tasks: {tasks}")


# ==============================
# 12. 绘图（增加覆盖圈）
# ==============================
fig, ax = plt.subplots(figsize=(11, 11))

# 可行点
for pt in available_points:
    ax.scatter(pt[0], pt[1], c="lightblue", s=25, marker="s", alpha=0.15)

# 障碍点
for pt in obstacles:
    ax.scatter(pt[0], pt[1], c="black", s=30)

# 任务点
tx, ty = zip(*task_points)
ax.scatter(tx, ty, c="red", s=90, label="Task Points")

# 起点终点
ax.scatter(start_point[0], start_point[1], c="cyan", s=180, marker="*", label="Start")
ax.scatter(end_point[0], end_point[1], c="magenta", s=180, marker="*", label="End")

# USV路径
usv_x, usv_y = zip(*best_usv_path)
ax.plot(usv_x, usv_y, c="blue", linewidth=2.5, label="USV Path")
ax.scatter(usv_x, usv_y, c="blue", s=90, marker="o", label="USV Hover Nodes")

# USV覆盖圈（蓝色圈）
for idx, h in enumerate(best_usv_map.keys()):
    circle = Circle((h[0], h[1]), s_usv, fill=False, linestyle="-", linewidth=2, alpha=0.4,
                    edgecolor="blue", label="USV Sensing Range" if idx == 0 else "")
    ax.add_patch(circle)

# UAV sorties
launch_recovery_points = set()

for idx, sortie in enumerate(best_uav_sorties):
    sx, sy = zip(*sortie)
    ax.plot(sx, sy, c="green", linestyle="--", linewidth=2,
            label="UAV Sortie" if idx == 0 else "")

    ax.scatter(sx[1:-1], sy[1:-1], c="green", s=70, marker="^",
               label="UAV Hover Nodes" if idx == 0 else "")

    launch_recovery_points.add(sortie[0])

# UAV覆盖圈（绿色圈）
for idx, h in enumerate(best_uav_map.keys()):
    circle = Circle((h[0], h[1]), s_uav, fill=False, linestyle="--", linewidth=2, alpha=0.5,
                    edgecolor="green", label="UAV Sensing Range" if idx == 0 else "")
    ax.add_patch(circle)

# 标记发射/回收点
for idx, pt in enumerate(launch_recovery_points):
    ax.scatter(pt[0], pt[1], c="orange", s=240, marker="P",
               label="Launch/Recovery Point" if idx == 0 else "")
    ax.text(pt[0]+0.2, pt[1]+0.2, f"LR-{point_id[pt]}", fontsize=10, color="orange")

ax.set_title("USV-UAV Cooperative LRP with Coverage Visualization\n(USV Blue Range, UAV Green Range)")
ax.grid(True)
ax.legend()
plt.show()


# ==============================
# 13. 绘制 RL 训练曲线
# ==============================
plt.figure(figsize=(10,5))
plt.plot(range(1, episodes+1), reward_history, color='purple')
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("USV Q-learning Training Curve")
plt.grid(True)
plt.show()


print("\n========= Best Solution Summary =========")
print("Best Energy:", best_energy)
print("USV Path Length:", len(best_usv_path))
print("Number of UAV sorties:", len(best_uav_sorties) if best_uav_sorties else 0)