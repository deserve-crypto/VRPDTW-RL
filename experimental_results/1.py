# import numpy as np
# import matplotlib.pyplot as plt
# import random
#
# # =====================
# # 1. 参数设置
# # =====================
# GRID_O = 10  # 离散网格行数
# GRID_P = 10  # 离散网格列数
# NUM_TASKS = 15  # 任务点数量
# MAX_EPISODES = 500  # RL训练轮数
# ALPHA = 0.1  # 学习率
# GAMMA = 0.9  # 折扣因子
# EPSILON = 0.2  # epsilon-greedy概率
#
# # 无人船/无人机参数
# USV_SPEED = 1.0
# UAV_SPEED = 2.0
# USV_RANGE = 1.5  # 覆盖半径
# UAV_RANGE = 2.0
# USV_CAP = 3  # 单次悬停最大任务数
# UAV_CAP = 2
# UAV_MAX_SORTIE = 3  # UAV一次出动最多访问悬停点数
#
# # =====================
# # 2. 离散候选点生成
# # =====================
# candidate_points = [(i, j) for i in range(GRID_O) for j in range(GRID_P)]
#
# # 随机生成任务点
# tasks = random.sample(candidate_points, NUM_TASKS)
#
# # 随机选取USV起点和终点
# usv_start = random.choice(candidate_points)
# usv_end = random.choice(candidate_points)
#
# # =====================
# # 3. Q-Learning环境类
# # =====================
# class LRPEnv:
#     def __init__(self, candidates, tasks, usv_start, usv_end):
#         self.candidates = candidates
#         self.tasks = tasks
#         self.usv_start = usv_start
#         self.usv_end = usv_end
#         self.reset()
#
#     def reset(self):
#         self.usv_pos = self.usv_start
#         self.uav_pos = self.usv_start
#         self.covered_tasks = set()
#         self.visited_points = []
#         return self.usv_pos
#
#     def distance(self, a, b):
#         return np.linalg.norm(np.array(a)-np.array(b))
#
#     def get_valid_actions(self, pos):
#         return self.candidates  # 所有离散点都可以访问
#
#     def step(self, action):
#         reward = 0
#         done = False
#         self.visited_points.append(action)
#
#         # USV移动到action点
#         move_cost = self.distance(self.usv_pos, action) * USV_SPEED
#         self.usv_pos = action
#         reward -= move_cost  # 移动消耗能量为负奖励
#
#         # 计算USV悬停覆盖任务点
#         tasks_in_range = [t for t in self.tasks if t not in self.covered_tasks and self.distance(t, self.usv_pos) <= USV_RANGE]
#         tasks_covered_now = tasks_in_range[:USV_CAP]
#         self.covered_tasks.update(tasks_covered_now)
#         reward += len(tasks_covered_now)*10  # 每覆盖一个任务点加正奖励
#
#         # UAV sortie（简单一次出动访问UAV_CAP悬停点）
#         uav_points = [pt for pt in self.candidates if self.distance(pt, self.usv_pos)<=2*UAV_RANGE]
#         sortie_points = random.sample(uav_points, min(UAV_MAX_SORTIE,len(uav_points)))
#         for pt in sortie_points:
#             tasks_in_uav = [t for t in self.tasks if t not in self.covered_tasks and self.distance(t, pt)<=UAV_RANGE]
#             tasks_covered_now = tasks_in_uav[:UAV_CAP]
#             self.covered_tasks.update(tasks_covered_now)
#             reward += len(tasks_covered_now)*5  # UAV覆盖奖励较小
#
#         # 检查是否全部任务完成
#         if len(self.covered_tasks) == len(self.tasks) and self.usv_pos == self.usv_end:
#             done = True
#             reward += 50  # 完成任务奖励
#
#         return self.usv_pos, reward, done
#
# # =====================
# # 4. Q-Learning训练
# # =====================
# env = LRPEnv(candidate_points, tasks, usv_start, usv_end)
#
# # 状态为USV位置，动作为下一个悬停点
# Q = {pt: {a:0 for a in candidate_points} for pt in candidate_points}
#
# for episode in range(MAX_EPISODES):
#     state = env.reset()
#     done = False
#     while not done:
#         if random.random() < EPSILON:
#             action = random.choice(env.get_valid_actions(state))
#         else:
#             action = max(Q[state], key=Q[state].get)
#         next_state, reward, done = env.step(action)
#         # Q值更新
#         best_next = max(Q[next_state].values())
#         Q[state][action] += ALPHA * (reward + GAMMA*best_next - Q[state][action])
#         state = next_state
#
# # =====================
# # 5. 使用训练结果生成路径
# # =====================
# state = env.reset()
# done = False
# usv_path = [state]
# while not done:
#     action = max(Q[state], key=Q[state].get)
#     next_state, reward, done = env.step(action)
#     usv_path.append(next_state)
#     state = next_state
#
# # =====================
# # 6. 绘图
# # =====================
# plt.figure(figsize=(8,8))
# # 网格点
# grid_x, grid_y = zip(*candidate_points)
# plt.scatter(grid_x, grid_y, c='lightgray', label='候选悬停点')
# # 任务点
# task_x, task_y = zip(*tasks)
# plt.scatter(task_x, task_y, c='red', marker='*', s=150, label='任务点')
# # USV路径
# path_x, path_y = zip(*usv_path)
# plt.plot(path_x, path_y, c='blue', linewidth=2, label='USV路径')
# plt.scatter([usv_start[0]], [usv_start[1]], c='green', s=100, label='USV起点')
# plt.scatter([usv_end[0]], [usv_end[1]], c='orange', s=100, label='USV终点')
# plt.title('无人船-无人机协同路径规划与感知悬停点')
# plt.legend()
# plt.grid(True)
# plt.show()



# import numpy as np
# import matplotlib.pyplot as plt
# import random
#
# # ==============================
# # 参数设置
# # ==============================
# o, p = 10, 10                   # 网格划分
# num_tasks = 15                  # 随机任务点数量
# v_usv, v_uav = 1.0, 2.0         # 无人船/无人机速度
# s_usv, s_uav = 1.5, 2.0         # 感知范围
# n_usv, n_uav = 3, 3             # 最大同时感知任务数
# m_usv, m_uav = 1, 1             # 悬停时间
# communication_range = 5.0        # UAV-USV通信距离
# episodes = 200                   # RL迭代次数
# alpha, gamma, epsilon = 0.5, 0.9, 0.1  # Q-learning参数
#
# # ==============================
# # 网格和任务点初始化
# # ==============================
# grid_points = [(i, j) for i in range(o) for j in range(p)]
# # 随机障碍点
# num_obstacles = int(0.1*o*p)
# obstacles = random.sample(grid_points, num_obstacles)
# available_points = [pt for pt in grid_points if pt not in obstacles]
#
# # 随机任务点
# task_points = random.sample(available_points, num_tasks)
#
# # 随机初始和终止位置
# start_point = random.choice(available_points)
# end_point = random.choice([pt for pt in available_points if pt != start_point])
#
# # ==============================
# # 简单距离函数
# # ==============================
# def dist(a, b):
#     return np.linalg.norm(np.array(a)-np.array(b))
#
# # ==============================
# # Q-learning 初始化
# # ==============================
# Q_usv = {}  # 状态:点, 动作:下一个可选点
# Q_uav = {}  # UAV状态:当前位置, 动作:下一个可选悬停点
#
# # 初始化Q表
# for pt in available_points:
#     Q_usv[pt] = {a: 0.0 for a in available_points if a != pt}
#     Q_uav[pt] = {a: 0.0 for a in available_points if a != pt}
#
# # ==============================
# # 简化RL环境和训练
# # ==============================
# def choose_action(Q_table, state, epsilon):
#     if random.random() < epsilon:
#         return random.choice(list(Q_table[state].keys()))
#     else:
#         return max(Q_table[state], key=Q_table[state].get)
#
# # 奖励函数: 覆盖更多任务点, 距离短, UAV保持通信
# def reward_usv(path, task_points):
#     covered = sum(any(dist(pt, h)<=s_usv for h in path) for pt in task_points)
#     length = sum(dist(path[i], path[i+1]) for i in range(len(path)-1))
#     return covered*10 - length
#
# def reward_uav(path, usv_path, task_points):
#     covered = sum(any(dist(pt, h)<=s_uav for h in path) for pt in task_points)
#     # UAV始终靠近USV
#     comm_penalty = sum(max(dist(path[i], usv_path[i])-communication_range,0) for i in range(len(path)))
#     length = sum(dist(path[i], path[i+1]) for i in range(len(path)-1))
#     return covered*10 - length - comm_penalty*5
#
# # ==============================
# # 训练循环（简化版）
# # ==============================
# usv_path = [start_point]
# for ep in range(episodes):
#     state = start_point
#     path = [state]
#     remaining_tasks = set(task_points)
#     while len(path)<min(10,len(available_points)):
#         action = choose_action(Q_usv, state, epsilon)
#         path.append(action)
#         # 奖励
#         r = reward_usv(path, task_points)
#         # 更新Q
#         Q_usv[state][action] = (1-alpha)*Q_usv[state][action] + alpha*(r + gamma*max(Q_usv[action].values()))
#         state = action
#     if reward_usv(path, task_points) > reward_usv(usv_path, task_points):
#         usv_path = path
#
# # UAV sortie规划（一次出动覆盖多个悬停点）
# uav_path = [usv_path[0]]
# remaining_tasks = set(task_points)
# for h in usv_path:
#     # 选择最近的可覆盖任务点
#     candidates = [t for t in remaining_tasks if dist(h, t)<=s_uav]
#     for t in candidates[:n_uav]:
#         uav_path.append(t)
#         remaining_tasks.remove(t)
# uav_path.append(usv_path[-1])  # 返回无人船终点
#
# # ==============================
# # 绘制结果
# # ==============================
# # ==============================
# # 绘制结果（增强版：圈出每次感知的任务点）
# # ==============================
# plt.figure(figsize=(9,9))
#
# # 网格点
# for pt in available_points:
#     plt.scatter(pt[0], pt[1], c='lightblue', s=50, marker='s', alpha=0.2)
#
# # 障碍点
# for pt in obstacles:
#     plt.scatter(pt[0], pt[1], c='black', s=80, marker='s')
#
# # 任务点（红色实心）
# task_x, task_y = zip(*task_points)
# plt.scatter(task_x, task_y, c='red', s=80, label='Task Points')
#
# # ==============================
# # 绘制USV路径
# # ==============================
# usv_x, usv_y = zip(*usv_path)
# plt.plot(usv_x, usv_y, c='blue', linewidth=2.5, label='USV Path')
# plt.scatter(usv_x, usv_y, c='blue', s=120, marker='o', label='USV Hover Points')
#
# # 在USV悬停点标注编号，并圈出每次USV覆盖的任务点
# for idx, h in enumerate(usv_path):
#     plt.text(h[0]+0.1, h[1]+0.1, f"S{idx+1}", fontsize=10, color="blue")
#
#     # 找出该悬停点覆盖的任务点
#     covered_tasks = [t for t in task_points if dist(h, t) <= s_usv]
#
#     # 圈出覆盖任务点（蓝色空心圈）
#     if covered_tasks:
#         cx, cy = zip(*covered_tasks)
#         plt.scatter(cx, cy, s=220, facecolors='none', edgecolors='blue', linewidths=2)
#
#
# # ==============================
# # 绘制UAV路径
# # ==============================
# uav_x, uav_y = zip(*uav_path)
# plt.plot(uav_x, uav_y, c='green', linestyle='--', linewidth=2.5, label='UAV Path')
# plt.scatter(uav_x, uav_y, c='green', s=120, marker='^', label='UAV Hover Points')
#
# # UAV悬停点标注编号，并圈出每次UAV覆盖的任务点
# for idx, h in enumerate(uav_path):
#     plt.text(h[0]+0.1, h[1]-0.2, f"A{idx+1}", fontsize=10, color="green")
#
#     # 找出该悬停点覆盖的任务点
#     covered_tasks = [t for t in task_points if dist(h, t) <= s_uav]
#
#     # 圈出覆盖任务点（绿色空心圈）
#     if covered_tasks:
#         cx, cy = zip(*covered_tasks)
#         plt.scatter(cx, cy, s=260, facecolors='none', edgecolors='green', linewidths=2)
#
#
# # ==============================
# # 起点终点
# # ==============================
# plt.scatter(start_point[0], start_point[1], c='cyan', s=200, marker='*', label='Start')
# plt.scatter(end_point[0], end_point[1], c='magenta', s=200, marker='*', label='End')
#
# plt.title("USV-UAV Collaborative Sensing (Each Hover Coverage Highlighted)")
# plt.legend()
# plt.grid(True)
# plt.show()

# import numpy as np
# import matplotlib.pyplot as plt
# import random
# from collections import defaultdict
#
# # ==============================
# # 1. 参数设置
# # ==============================
# o, p = 20, 20                 # 网格大小 o*p
# num_tasks = 25                # 任务点数量
# obstacle_ratio = 0.10         # 障碍比例
#
# # 速度（这里只用于时间计算，可扩展为速度相关能耗）
# v_usv, v_uav = 1.0, 2.0
#
# # 感知范围
# s_usv, s_uav = 2.5, 2.0
#
# # 最大通道数（一次悬停最多覆盖任务点数）
# n_usv, n_uav = 4, 3
#
# # 悬停时间（固定）
# m_usv, m_uav = 2, 2
#
# # 最大通信距离（全过程约束）
# l_comm = 6.0
#
# # 能耗系数（可调）
# k_move_usv = 1.0
# k_move_uav = 1.5
# k_hover_usv = 0.8
# k_hover_uav = 0.5
#
# # 强化学习参数
# episodes = 300
# alpha = 0.5
# gamma = 0.9
# epsilon = 0.2
#
# # USV最大访问悬停点数（防止路径无限长）
# MAX_USV_STOPS = 12
#
# # UAV每次 sortie 最多访问悬停点数量（可调）
# MAX_UAV_VISIT = 6
#
#
# # ==============================
# # 2. 初始化离散网格、障碍、任务点、起终点
# # ==============================
# grid_points = [(i, j) for i in range(o) for j in range(p)]
#
# num_obstacles = int(obstacle_ratio * o * p)
# obstacles = set(random.sample(grid_points, num_obstacles))
#
# available_points = [pt for pt in grid_points if pt not in obstacles]
#
# task_points = random.sample(available_points, num_tasks)
#
# start_point = random.choice(available_points)
# end_point = random.choice([pt for pt in available_points if pt != start_point])
#
#
# # ==============================
# # 3. 基本工具函数
# # ==============================
# def dist(a, b):
#     return np.linalg.norm(np.array(a) - np.array(b))
#
# def travel_energy_usv(a, b):
#     return k_move_usv * dist(a, b)
#
# def travel_energy_uav(a, b):
#     return k_move_uav * dist(a, b)
#
# def hover_energy_usv():
#     return k_hover_usv * m_usv
#
# def hover_energy_uav():
#     return k_hover_uav * m_uav
#
#
# # ==============================
# # 4. 覆盖关系预计算（任务点是否被某悬停点覆盖）
# # ==============================
# cover_by_usv = defaultdict(list)   # h -> tasks covered
# cover_by_uav = defaultdict(list)   # h -> tasks covered
#
# for h in available_points:
#     for j in task_points:
#         if dist(h, j) <= s_usv:
#             cover_by_usv[h].append(j)
#         if dist(h, j) <= s_uav:
#             cover_by_uav[h].append(j)
#
#
# # ==============================
# # 5. UAV Sortie构造（从USV节点出发闭环，满足通信约束）
# # ==============================
# def build_uav_sortie(usv_node, uncovered_tasks):
#     """
#     UAV sortie 从 usv_node 出发并返回 usv_node。
#     sortie访问若干 UAV 悬停点，每个点可覆盖最多 n_uav 个任务点。
#     并要求所有访问点 dist(usv_node, u)<=l_comm (全过程通信约束离散化)。
#     """
#     # 可通信的候选悬停点集合
#     feasible_uav_nodes = [u for u in available_points if dist(usv_node, u) <= l_comm]
#
#     sortie_path = [usv_node]
#     covered_now = set()
#
#     # 贪心：每次选择能覆盖最多未覆盖任务点的悬停点
#     for _ in range(MAX_UAV_VISIT):
#         best_u = None
#         best_gain = 0
#         best_cover = None
#
#         for u in feasible_uav_nodes:
#             can_cover = [t for t in cover_by_uav[u] if t in uncovered_tasks and t not in covered_now]
#             gain = min(len(can_cover), n_uav)
#             if gain > best_gain:
#                 best_gain = gain
#                 best_u = u
#                 best_cover = can_cover
#
#         if best_gain == 0:
#             break
#
#         # 选择该点加入sortie
#         sortie_path.append(best_u)
#
#         # UAV悬停覆盖任务（最多 n_uav）
#         for t in best_cover[:n_uav]:
#             covered_now.add(t)
#
#     # 返回USV回收点
#     sortie_path.append(usv_node)
#
#     return sortie_path, covered_now
#
#
# # ==============================
# # 6. USV Q-learning (状态=当前位置，动作=下一停靠点)
# # ==============================
# Q_usv = defaultdict(lambda: defaultdict(float))
#
# def choose_action(state, candidate_actions, eps=0.2):
#     if len(candidate_actions) == 0:
#         return None
#     if random.random() < eps:
#         return random.choice(candidate_actions)
#     else:
#         return max(candidate_actions, key=lambda a: Q_usv[state][a])
#
# def evaluate_solution(usv_path):
#     """
#     给定USV路径，构造UAV sorties并计算总能耗。
#     返回：(总能耗, UAV sorties, 覆盖任务集合)
#     """
#     uncovered = set(task_points)
#     uav_sorties = []
#     total_energy = 0.0
#
#     # USV移动能耗
#     for i in range(len(usv_path)-1):
#         total_energy += travel_energy_usv(usv_path[i], usv_path[i+1])
#
#     # 在每个USV停靠点执行：USV覆盖 + UAV sortie覆盖
#     for h in usv_path[1:-1]:  # 去掉起点终点也可以悬停，但这里按中间节点为服务节点
#         # USV自身悬停能耗
#         total_energy += hover_energy_usv()
#
#         # USV覆盖任务（最多 n_usv）
#         usv_cover = [t for t in cover_by_usv[h] if t in uncovered]
#         for t in usv_cover[:n_usv]:
#             uncovered.remove(t)
#
#         # UAV sortie
#         sortie_path, covered_by_sortie = build_uav_sortie(h, uncovered)
#
#         # sortie若访问了至少一个UAV节点，则产生能耗
#         if len(sortie_path) > 2:
#             # UAV飞行能耗
#             for k in range(len(sortie_path)-1):
#                 total_energy += travel_energy_uav(sortie_path[k], sortie_path[k+1])
#
#             # UAV悬停能耗：每访问一个UAV悬停点（除去起点/终点USV节点）
#             num_hover_points = len(sortie_path) - 2
#             total_energy += num_hover_points * hover_energy_uav()
#
#             # 更新覆盖
#             for t in covered_by_sortie:
#                 if t in uncovered:
#                     uncovered.remove(t)
#
#             uav_sorties.append(sortie_path)
#
#     covered_tasks = set(task_points) - uncovered
#     return total_energy, uav_sorties, covered_tasks
#
#
# # ==============================
# # 7. 强化学习训练USV路径
# # ==============================
# best_usv_path = None
# best_energy = float("inf")
# best_uav_sorties = None
#
# for ep in range(episodes):
#
#     current = start_point
#     usv_path = [current]
#
#     # 用于鼓励覆盖更多任务
#     visited = set()
#     visited.add(current)
#
#     for step in range(MAX_USV_STOPS):
#         # 候选动作：可行点集合中随机抽样部分（否则动作空间太大）
#         candidate_actions = random.sample(available_points, min(40, len(available_points)))
#         candidate_actions = [a for a in candidate_actions if a != current]
#
#         action = choose_action(current, candidate_actions, epsilon)
#         if action is None:
#             break
#
#         usv_path.append(action)
#         current = action
#
#         # 提前终止：如果已经足够接近终点
#         if dist(current, end_point) < 2:
#             break
#
#     usv_path.append(end_point)
#
#     # 计算能耗与覆盖
#     energy, uav_sorties, covered_tasks = evaluate_solution(usv_path)
#
#     # reward：覆盖越多越好，能耗越小越好
#     reward = len(covered_tasks) * 50 - energy
#
#     # 更新Q值（对路径进行逐步更新）
#     for i in range(len(usv_path)-2):
#         s = usv_path[i]
#         a = usv_path[i+1]
#         s_next = usv_path[i+1]
#
#         Q_usv[s][a] = (1-alpha) * Q_usv[s][a] + alpha * (reward + gamma * max(Q_usv[s_next].values(), default=0))
#
#     # 更新最优解
#     if len(covered_tasks) == len(task_points) and energy < best_energy:
#         best_energy = energy
#         best_usv_path = usv_path
#         best_uav_sorties = uav_sorties
#
# # 若训练未找到覆盖全部任务的路径，则取覆盖最多的
# if best_usv_path is None:
#     best_usv_path = usv_path
#     best_energy, best_uav_sorties, covered_tasks = evaluate_solution(best_usv_path)
#
#
# # ==============================
# # 8. 绘图
# # ==============================
# plt.figure(figsize=(10, 10))
#
# # 可行点
# for pt in available_points:
#     plt.scatter(pt[0], pt[1], c="lightblue", s=25, marker="s", alpha=0.2)
#
# # 障碍点
# for pt in obstacles:
#     plt.scatter(pt[0], pt[1], c="black", s=30)
#
# # 任务点
# tx, ty = zip(*task_points)
# plt.scatter(tx, ty, c="red", s=90, label="Task Points")
#
# # 起点终点
# plt.scatter(start_point[0], start_point[1], c="cyan", s=160, marker="*", label="Start")
# plt.scatter(end_point[0], end_point[1], c="magenta", s=160, marker="*", label="End")
#
# # USV路径
# usv_x, usv_y = zip(*best_usv_path)
# plt.plot(usv_x, usv_y, c="blue", linewidth=2.5, label="USV Path")
# plt.scatter(usv_x, usv_y, c="blue", s=90, marker="o", label="USV Hover Nodes")
#
# # UAV sorties（每条sortie单独画）
# if best_uav_sorties is not None:
#     for idx, sortie in enumerate(best_uav_sorties):
#         sx, sy = zip(*sortie)
#         plt.plot(sx, sy, c="green", linestyle="--", linewidth=2,
#                  label="UAV Sortie" if idx == 0 else "")
#         plt.scatter(sx[1:-1], sy[1:-1], c="green", s=70, marker="^",
#                     label="UAV Hover Nodes" if idx == 0 else "")
#
# plt.title("USV-UAV Cooperative LRP: Hover Location + Routing (Energy Minimization)")
# plt.grid(True)
# plt.legend()
# plt.show()
#
# print("========= Best Solution =========")
# print("Best Energy:", best_energy)
# print("USV Path Length:", len(best_usv_path))
# print("Number of UAV sorties:", len(best_uav_sorties) if best_uav_sorties else 0)



import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict


# ==============================
# 1. 参数设置
# ==============================
o, p = 20, 20                 # 网格大小 o*p
num_tasks = 25                # 任务点数量
obstacle_ratio = 0.10         # 障碍比例

# 速度（这里只用于时间计算，可扩展为速度相关能耗）
v_usv, v_uav = 1.0, 2.0

# 感知范围
s_usv, s_uav = 2.5, 2.0

# 最大通道数（一次悬停最多覆盖任务点数）
n_usv, n_uav = 4, 3

# 悬停时间（固定）
m_usv, m_uav = 2, 2

# 最大通信距离（全过程约束）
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

# task_points = random.sample(available_points, num_tasks)
task_points =[(1, 19), (17, 11), (7, 4), (5, 10), (5, 2), (19, 15), (15, 2), (13, 4), (8, 18), (8, 8), (11, 5), (0, 17), (13, 1), (11, 11), (11, 17), (11, 0), (19, 2), (14, 17), (14, 8), (17, 6), (11, 7), (17, 3), (8, 17), (9, 9), (16, 5)]

# start_point = random.choice(available_points)
# end_point = random.choice([pt for pt in available_points if pt != start_point])
start_point = (0, 0)
end_point = (0, 12)
print(start_point,end_point)

# ==============================
# 3. 给每个离散点编号（用于输出）
# ==============================
point_id = {pt: idx for idx, pt in enumerate(available_points)}  # 点 -> 编号
id_point = {idx: pt for pt, idx in point_id.items()}            # 编号 -> 点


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

    sortie_path.append(usv_node)  # 回收点

    return sortie_path, covered_now


# ==============================
# 7. USV Q-learning
# ==============================
Q_usv = defaultdict(lambda: defaultdict(float))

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

    for i in range(len(usv_path)-1):
        total_energy += travel_energy_usv(usv_path[i], usv_path[i+1])

    for h in usv_path[1:-1]:
        total_energy += hover_energy_usv()

        usv_cover = [t for t in cover_by_usv[h] if t in uncovered]
        for t in usv_cover[:n_usv]:
            uncovered.remove(t)

        sortie_path, covered_by_sortie = build_uav_sortie(h, uncovered)

        if len(sortie_path) > 2:
            for k in range(len(sortie_path)-1):
                total_energy += travel_energy_uav(sortie_path[k], sortie_path[k+1])

            num_hover_points = len(sortie_path) - 2
            total_energy += num_hover_points * hover_energy_uav()

            for t in covered_by_sortie:
                if t in uncovered:
                    uncovered.remove(t)

            uav_sorties.append(sortie_path)

    covered_tasks = set(task_points) - uncovered
    return total_energy, uav_sorties, covered_tasks


# ==============================
# 8. 强化学习训练USV路径
# ==============================
best_usv_path = None
best_energy = float("inf")
best_uav_sorties = None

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

    energy, uav_sorties, covered_tasks = evaluate_solution(usv_path)

    reward = len(covered_tasks) * 50 - energy

    for i in range(len(usv_path)-2):
        s = usv_path[i]
        a = usv_path[i+1]
        s_next = usv_path[i+1]

        Q_usv[s][a] = (1-alpha) * Q_usv[s][a] + alpha * (reward + gamma * max(Q_usv[s_next].values(), default=0))

    if len(covered_tasks) == len(task_points) and energy < best_energy:
        best_energy = energy
        best_usv_path = usv_path
        best_uav_sorties = uav_sorties

if best_usv_path is None:
    best_usv_path = usv_path
    best_energy, best_uav_sorties, covered_tasks = evaluate_solution(best_usv_path)


# ==============================
# 9. 输出悬停点信息
# ==============================
usv_hover_points = best_usv_path[1:-1]
uav_hover_points = set()
for sortie in best_uav_sorties:
    for node in sortie[1:-1]:
        uav_hover_points.add(node)

print("\n==================== (1) Hover Point Coordinates and IDs ====================")

print("\n[USV Hover Points]")
for idx, pt in enumerate(usv_hover_points, 1):
    print(f"USV-H{idx}: ID={point_id[pt]}, Coord={pt}")

print("\n[UAV Hover Points]")
uav_hover_points = list(uav_hover_points)
for idx, pt in enumerate(uav_hover_points, 1):
    print(f"UAV-H{idx}: ID={point_id[pt]}, Coord={pt}")


# ==============================
# 10. 输出访问顺序
# ==============================
print("\n==================== (2) Visiting Sequence ====================")

print("\n[USV Visiting Path Sequence]")
for k, node in enumerate(best_usv_path):
    print(f"Step {k}: ID={point_id.get(node, 'N/A')}, Coord={node}")

print("\n[UAV Sorties Visiting Sequence]")
for sortie_id, sortie in enumerate(best_uav_sorties, 1):
    print(f"\n--- UAV Sortie {sortie_id} ---")
    for k, node in enumerate(sortie):
        print(f"  Step {k}: ID={point_id.get(node, 'N/A')}, Coord={node}")


# ==============================
# 11. 绘图
# ==============================
plt.figure(figsize=(10, 10))

# 可行点
for pt in available_points:
    plt.scatter(pt[0], pt[1], c="lightblue", s=25, marker="s", alpha=0.2)

# 障碍点
for pt in obstacles:
    plt.scatter(pt[0], pt[1], c="black", s=30)

# 任务点
tx, ty = zip(*task_points)
plt.scatter(tx, ty, c="red", s=90, label="Task Points")

# 起点终点
plt.scatter(start_point[0], start_point[1], c="cyan", s=180, marker="*", label="Start")
plt.scatter(end_point[0], end_point[1], c="magenta", s=180, marker="*", label="End")

# USV路径
usv_x, usv_y = zip(*best_usv_path)
plt.plot(usv_x, usv_y, c="blue", linewidth=2.5, label="USV Path")
plt.scatter(usv_x, usv_y, c="blue", s=90, marker="o", label="USV Hover Nodes")

# UAV sorties
launch_recovery_points = set()

for idx, sortie in enumerate(best_uav_sorties):
    sx, sy = zip(*sortie)
    plt.plot(sx, sy, c="green", linestyle="--", linewidth=2,
             label="UAV Sortie" if idx == 0 else "")

    # UAV悬停点（除去发射回收点）
    plt.scatter(sx[1:-1], sy[1:-1], c="green", s=70, marker="^",
                label="UAV Hover Nodes" if idx == 0 else "")

    # 发射点和回收点（同一点）
    launch_recovery_points.add(sortie[0])

# 标记发射回收点
for idx, pt in enumerate(launch_recovery_points):
    plt.scatter(pt[0], pt[1], c="orange", s=220, marker="P",
                label="Launch/Recovery Point" if idx == 0 else "")
    plt.text(pt[0]+0.2, pt[1]+0.2, f"LR-{point_id[pt]}", fontsize=10, color="orange")

plt.title("USV-UAV Cooperative LRP (Energy Minimization)\nUSV Path (Blue) & UAV Sorties (Green)")
plt.grid(True)
plt.legend()
plt.show()

print("\n========= Best Solution Summary =========")
print("Best Energy:", best_energy)
print("USV Path Length:", len(best_usv_path))
print("Number of UAV sorties:", len(best_uav_sorties) if best_uav_sorties else 0)
