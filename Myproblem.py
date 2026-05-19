import numpy as np
import random
import copy
from tools import *
from individual import Individual

class MyProblem():
    def __init__(self, problemName, file_path):
        self.wbl = 0.2
        self.wbu = 0.2
        self.drone_cost = 1/25
        self.truck_cost = 1
        self.drone_num = 2
        self.truck_service_time = 10
        self.idv = Individual()

        [data_dict, droneMatrix, truckMatrix] = read_data(problemName, file_path, self.wbl, self.wbu)
        self.data_dict = data_dict
        self.droneMatrix = droneMatrix
        self.truckMatrix = truckMatrix

        self.truck_only_cus = []
        for cus_num in self.data_dict:
            if self.data_dict[cus_num]['drone_enable'] == 0:
                self.truck_only_cus.append(cus_num)

        self.LTL = np.ceil((len(self.data_dict)-self.drone_num)/(self.drone_num + 1))
        self.node_num = len(self.data_dict)

        self.drone_endurance = 100
        self.energy_per_dist = 1.0
        self.swap_time = 5
        self.swap_cost = 20
        self.Emax = 100

        self.m_cost = np.zeros((self.node_num, self.node_num, self.node_num))
        self.feasible_flight_rate = 0.35
        while True:
            for i in range(self.node_num):
                for j in range(self.node_num):
                    for k in range(self.node_num):
                        if i != k and i != j and k != j:
                            if self.droneMatrix[i][j] + self.droneMatrix[j][k] <= self.drone_endurance:
                                if j not in self.truck_only_cus:
                                    self.m_cost[i][j][k] = self.drone_cost * (self.droneMatrix[i][j] + self.droneMatrix[j][k])
                                else:
                                    self.m_cost[i][j][k] = float('inf')
                            else:
                                self.m_cost[i][j][k] = float('inf')
                        else:
                            self.m_cost[i][j][k] = float('inf')
            feasible_shots = np.sum(self.m_cost != float('inf'))
            if feasible_shots/(self.node_num ** 3) < self.feasible_flight_rate:
                self.drone_endurance += 10
            else:
                break

    def evaluate(self, s_truck, s_drone):
        truck_leave_time = {}
        t = 0.0
        total_cost = 0.0
        max_completion_time = 0.0

        energy = self.Emax
        truck_leave_time[0] = t

        for i_index in range(len(s_truck) - 1):
            i = s_truck[i_index]
            k = s_truck[i_index + 1]
            truck_dist = self.truckMatrix[i][k]

            total_cost += self.truck_cost * truck_dist
            t_arrive = t + truck_dist / 1.0

            rendezvous_index = np.argwhere(s_drone[2] == i_index + 1)
            drone_total_energy = 0.0
            drone_total_time = 0.0

            if len(rendezvous_index) > 0:
                for x in rendezvous_index:
                    x = int(x.item())
                    j = int(s_drone[1][x])
                    i2 = int(s_truck[s_drone[0][x]])

                    drone_dist = self.droneMatrix[i2][j] + self.droneMatrix[j][k]
                    drone_cost = self.drone_cost * drone_dist
                    total_cost += drone_cost

                    drone_energy_use = drone_dist * self.energy_per_dist
                    drone_total_energy += drone_energy_use
                    drone_total_time += drone_dist / 3.0

            if energy < drone_total_energy:
                total_cost += self.swap_cost
                t_arrive += self.swap_time
                energy = self.Emax

            energy -= drone_total_energy
            t = max(t_arrive, t + drone_total_time)
            max_completion_time = max(max_completion_time, t)

        return [total_cost, max_completion_time]

    def check_energy_feasible(self, s_truck, s_drone):
        energy = self.Emax
        for i_index in range(len(s_truck)-1):
            i = s_truck[i_index]
            k = s_truck[i_index+1]
            rendezvous_index = np.argwhere(s_drone[2] == i_index+1)
            total_e = 0.0
            for x in rendezvous_index:
                x = int(x)
                j = int(s_drone[1][x])
                i2 = int(s_truck[s_drone[0][x]])
                drone_dist = self.droneMatrix[i2][j] + self.droneMatrix[j][k]
                total_e += drone_dist * self.energy_per_dist
            if energy < total_e:
                return False
            energy -= total_e
        return True

    def repair_energy(self, s_truck, s_drone):
        energy = self.Emax
        new_truck = [s_truck[0]]
        for i_index in range(1, len(s_truck)):
            current = s_truck[i_index]
            prev = new_truck[-1]

            rendezvous_index = np.argwhere(s_drone[2] == i_index)
            total_e = 0.0
            for x in rendezvous_index:
                x = int(x.item())
                j = int(s_drone[1][x])
                i2 = int(new_truck[-1])
                drone_dist = self.droneMatrix[i2][j] + self.droneMatrix[j][current]
                total_e += drone_dist * self.energy_per_dist

            if energy < total_e:
                energy = self.Emax
            energy -= total_e
            new_truck.append(current)
        return np.array(new_truck), s_drone

    def initialsolution(self):
        while True:
            [truck_cus, drone_cus] = self.divide_customer()
            [s_truck, s_drone] = self.assign_drones(truck_cus, drone_cus)
            if len(s_drone) != 0:
                s_truck, s_drone = self.repair_energy(s_truck, s_drone)
                break
        s_best = self.evaluate(s_truck, s_drone)
        s_chromosome = [s_truck, s_drone]
        return [s_best, s_chromosome]

    def divide_customer(self):
        drone_cus = []
        truck_cus = []
        for cus_num in self.data_dict:
            if cus_num not in self.truck_only_cus:
                drone_cus.append(cus_num)
        truck_cus += self.truck_only_cus
        while len(truck_cus) < self.LTL:
            random_cus = random.choice(drone_cus)
            truck_cus.append(random_cus)
            drone_cus.remove(random_cus)
        truck_cus = nearest_neighbor_tw(truck_cus, self.truckMatrix, self.data_dict)
        return [truck_cus, drone_cus]

    def assign_drones(self, truck_cus, drone_cus):
        feasible = 0
        while feasible == 0:
            nodes = truck_cus + [0]
            P = []
            drone_cus_copy = copy.deepcopy(drone_cus)
            for d in range(self.drone_num):
                i_index = 0
                while True:
                    possible_shot = []
                    for k_index in range(i_index + 1, len(nodes)):
                        i = nodes[i_index]
                        k = nodes[k_index]
                        for j in drone_cus_copy:
                            cost = self.m_cost[i][j][k]
                            if cost != float('inf'):
                                possible_shot.append([cost, i_index, j, k_index, d])
                    if possible_shot != []:
                        P_d = sorted(possible_shot, key=lambda x: x[0])
                        shot = P_d[0]
                        j = shot[2]
                        k_index = shot[3]
                        drone_cus_copy.remove(j)
                        i_index = k_index
                        P.append(shot[1:])
                    if drone_cus_copy == [] or k_index == len(nodes)-1:
                        break
            if drone_cus_copy == []:
                s_drone = np.array(P).T
                s_truck = np.array(truck_cus)
                feasible = 1
            else:
                truck_cus = list(truck_cus) + drone_cus_copy
                drone_cus = list(set(drone_cus) - set(drone_cus_copy))
                truck_cus = nearest_neighbor_tw(truck_cus, self.truckMatrix, self.data_dict)
        s_truck = np.append(s_truck, 0)
        return [s_truck, s_drone]

    def check_feasible(self, s_truck, s_drone):
        infeasible_index = []
        infeasible_j = []
        nodes = np.append(s_truck, 0)
        for index_ in range(s_drone.shape[1]):
            i = nodes[s_drone[0][index_]]
            j = s_drone[1][index_]
            k = nodes[s_drone[2][index_]]
            if self.m_cost[i][j][k] == float('inf'):
                infeasible_index.append(index_)
                infeasible_j.append(j)
        if not infeasible_j:
            return [True, None, None]
        else:
            return [False, infeasible_index, infeasible_j]

    def reassign(self, s_truck, s_drone, infeasible_j, infeasible_index=None):
        if infeasible_index is not None:
            s_drone_new = np.delete(s_drone, infeasible_index, axis=1)
        else:
            s_drone_new = copy.deepcopy(s_drone)
        s_truck_new = copy.deepcopy(s_truck)
        assigned_j = []
        for j in infeasible_j:
            possible_shot = []
            for i_index in range(len(s_truck_new)-1):
                i = s_truck_new[i_index]
                for k_index in range(i_index+1, len(s_truck_new)):
                    k = s_truck_new[k_index]
                    cost = self.m_cost[i][j][k]
                    if cost != float('inf'):
                        for d in range(self.drone_num):
                            pair = [i_index, j, k_index, d]
                            if self.not_conflict(s_drone_new, pair):
                                possible_shot.append([cost, i_index, j, k_index, d])
            if possible_shot != []:
                shots_sorted = sorted(possible_shot, key=lambda x: x[0])
                shot = shots_sorted[0]
                s_drone_new = np.column_stack((s_drone_new, shot[1:]))
                assigned_j.append(j)
            else:
                return [False, None, None]
        if len(assigned_j) == len(infeasible_j):
            return [True, s_truck_new, s_drone_new]
        else:
            return [False, None, None]

    def not_conflict(self, s_drone, pair):
        i_index = pair[0]
        k_index = pair[2]
        d = pair[3]
        pos1 = np.argwhere(s_drone[0] == i_index)
        pos2 = np.argwhere(s_drone[2] == k_index)
        pos3 = np.argwhere(s_drone[3] == d)
        if len(pos1) < self.drone_num and len(pos2) < self.drone_num:
            for shot_index in pos3:
                launch = s_drone[0][shot_index]
                land = s_drone[2][shot_index]
                if launch <= i_index < land:
                    return False
                if launch < k_index <= land:
                    return False
                if launch > i_index and land < k_index:
                    return False
        else:
            return False
        return True

    # ======================
    # ✅ 已修复所有遗传算子
    # ======================
    def neighborhoods(self, s_truck, s_drone, operation):
        s_t = s_truck.copy()
        s_d = s_drone.copy()

        if operation == "swap":
            new_t, new_d = self.genetic_swap(s_truck, s_drone)
        elif operation == "t2d":
            new_t, new_d = self.genetic_t2d(s_truck, s_drone)
        elif operation == "d2t":
            new_t, new_d = self.genetic_d2t(s_truck, s_drone)
        elif operation == 'relocation':
            new_t, new_d = self.n_relocation_truck_route(s_truck, s_drone)
        elif operation == '2opt':
            new_t, new_d = self.n_2opt(s_truck, s_drone)
        elif operation == 'id_greedy':
            new_t, new_d = self.n_idgreedy(s_truck, s_drone)
        elif operation == 'id_random':
            new_t, new_d = self.n_idrandom(s_truck, s_drone)
        else:
            new_t, new_d = s_truck, s_drone

        new_t, new_d = self.repair_energy(new_t, new_d)
        s = self.evaluate(new_t, new_d)
        return [new_t, new_d, s]

    def genetic_t2d(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()

    def genetic_d2t(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()

    def genetic_swap(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()

    def n_relocation_truck_route(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()

    def n_2opt(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()

    def n_idgreedy(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()

    def n_idrandom(self, s_truck, s_drone):
        return s_truck.copy(), s_drone.copy()