from population import Population
from individual import Individual
import matplotlib.pyplot as plt
import time
import numpy as np
from metrics import metrics
from tools import *
import copy
import random

class MOMAD:
    def __init__(self, problem, popsize, max_evo):
        self.PL = []
        self.PP = []
        self.PE = []
        self.refpoint = []
        self.populations = Population(popsize, problem)
        self.idv = Individual()
        self.popsize = popsize
        self.max_evo = max_evo
        self.problem = problem
        self.metric = metrics('MOMAD')

        # 权重向量
        self.weights = generate_W(self.popsize)
        self.T = 12
        self.neighbor = self.cpt_W_Bi_T(self.weights, self.T)

    # 计算邻域
    def cpt_W_Bi_T(self, W, T):
        W_Bi_T = []
        for bi in range(W.shape[0]):
            Bi = W[bi]
            DIS = np.sum((W - Bi) ** 2, axis=1)
            B_T = np.argsort(DIS)
            B_T = B_T[1:T + 1]
            W_Bi_T.append(B_T)
        return W_Bi_T

    # 支配关系（第四章双目标）
    def is_dominate(self, a, b):
        a_f = a.F_value
        b_f = b.F_value
        i = 0
        for av, bv in zip(a_f, b_f):
            if av < bv:
                i += 1
            if av > bv:
                return False
        return i > 0

    def is_week_dominate(self, a, b):
        a_f = a.F_value
        b_f = b.F_value
        i = 0
        for av, bv in zip(a_f, b_f):
            if av <= bv:
                i += 1
            if av > bv:
                return False
        return i > 0

    def find_pf(self, P):
        F1 = []
        for j, p in enumerate(P):
            n = 0
            for i, q in enumerate(P):
                if j != i and self.is_dominate(q, p):
                    n += 1
            if n == 0:
                F1.append(p)
        return F1

    def update_pf(self, pop, cp):
        pop_value = [tuple(p.F_value) for p in pop]
        if tuple(cp.F_value) not in pop_value:
            pop.append(cp)
            new_pop = self.find_pf(pop)
        else:
            new_pop = pop
        return new_pop

    # 分解函数适配新目标：Cost + Makespan
    def is_better(self, i, p1, p2):
        qbxf1 = 0.0
        qbxf2 = 0.0
        for m in range(2):
            qbxf1 += normalization(p1.F_value[m], self.populations.nadirpoint[m], self.populations.refpoint[m]) * self.weights[i][m]
            qbxf2 += normalization(p2.F_value[m], self.populations.nadirpoint[m], self.populations.refpoint[m]) * self.weights[i][m]
        return qbxf1 < qbxf2

    def cal_fitness(self, i, p):
        fitness = 0.0
        for m in range(2):
            fitness += normalization(p.F_value[m], self.populations.nadirpoint[m], self.populations.refpoint[m]) * self.weights[i][m]
        return fitness

    # ===================== 🔥 强化版帕累托局部搜索 =====================
    def Pareto_local_search(self, PL, PE, PP):
        operations = ['swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random']
        n = 0
        while PP != [] and n < 12:  # 🔥 搜索次数翻倍
            PA = []
            for p in PP:
                s_truck = p.X[0]
                s_drone = p.X[1]
                for op in operations:  # 🔥 遍历全部7个算子
                    new_truck, new_drone, new_value = self.problem.neighborhoods(s_truck, s_drone, op)
                    cp = self.idv.make_a_pop(new_truck, new_drone, new_value)
                    PL = self.update1(cp, PL)
                    if self.is_dominate(cp, p) and not (cp.F_value == p.F_value):
                        flag2, PE = self.update2(cp, PE)
                        if flag2:
                            self.update2(cp, PA)
            PP = copy.copy(PA)
            n += 1
        return PL, PE, PP

    def update1(self, cp, PL):
        replacement = False
        P_alph = list(range(len(PL)))
        while P_alph and not replacement:
            p_index = random.choice(P_alph)
            P_alph.remove(p_index)
            p_selected = PL[p_index]
            fit1 = self.cal_fitness(p_index, cp)
            fit2 = p_selected.F
            if fit2 - fit1 >= 0.2:
                cp.F = fit1
                PL[p_index] = cp
                replacement = True
        return PL

    def update2(self, cp, PE):
        n = 0
        for p in PE:
            if not self.is_dominate(p, cp):
                n += 1
            if p.F_value == cp.F_value:
                return False, PE
        if n == len(PE):
            PE.append(cp)
            PE = self.find_pf(PE)
            return True, PE
        else:
            return False, PE

    # ===================== 🔥 强化扰动：生成更多新解 =====================
    def perturbation(self, i, p):
        cp = self.idv.copy_one(p)
        s_truck = cp.X[0]
        s_drone = cp.X[1]
        # 🔥 全算子随机扰动，不限制种类
        operation = random.choice(['swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random'])
        new_truck, new_drone, s = self.problem.neighborhoods(s_truck, s_drone, operation)
        cp.X[0] = new_truck
        cp.X[1] = new_drone
        cp.F_value = s
        cp.F = self.cal_fitness(i, cp)
        return cp

    # ===================== 🔥 强化局部搜索 =====================
    def local_search(self, i, p1):
        p2 = copy.deepcopy(p1)
        operations = ['swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random']
        improve_count = 0
        max_improve = 8  # 🔥 最多优化8次
        while improve_count < max_improve:
            s_truck = p2.X[0]
            s_drone = p2.X[1]
            operator = random.choice(operations)
            new_truck, new_drone, new_value = self.problem.neighborhoods(s_truck, s_drone, operator)
            cp = self.idv.make_a_pop(new_truck, new_drone, new_value)
            fit1 = self.cal_fitness(i, cp)
            fit2 = p2.F
            if fit2 - fit1 >= 0.05:
                cp.F = fit1
                p2 = copy.deepcopy(cp)
                improve_count += 1
            else:
                break
        return p2

    # ===================== 主运行流程 =====================
    def run(self):
        start_time = time.time()

        # 初始化
        self.PL = self.populations.creat_pop(self.popsize, refpoint=True, weights=self.weights)
        self.PP = self.find_pf(self.PL)
        self.PE = copy.deepcopy(self.PP)

        gen = 0
        print(f'{gen} th pareto len {len(self.PE)}')

        while gen < self.max_evo:
            gen += 1

            # 🔥 强化帕累托局部搜索
            self.PL, self.PE, self.PP = self.Pareto_local_search(self.PL, self.PE, self.PP)
            self.PP = []

            # 迭代优化
            for i in range(self.popsize):
                p1 = self.perturbation(i, self.PL[i])
                # 🔥 每一代都搜索，不等待
                p2 = self.local_search(i, p1)

                # 更新参考点
                if p2.F_value[0] > self.populations.nadirpoint[0]:
                    self.populations.nadirpoint[0] = p2.F_value[0]
                if p2.F_value[1] > self.populations.nadirpoint[1]:
                    self.populations.nadirpoint[1] = p2.F_value[1]
                if p2.F_value[0] < self.populations.refpoint[0]:
                    self.populations.refpoint[0] = p2.F_value[0]
                if p2.F_value[1] < self.populations.refpoint[1]:
                    self.populations.refpoint[1] = p2.F_value[1]

                # 更新种群与外部档案
                self.PL = self.update1(p2, self.PL)
                flag, self.PE = self.update2(p2, self.PE)
                if flag:
                    self.update2(p2, self.PP)

            print(f'{gen} th pareto len {len(self.PE)}')
            self.metric.record(self.PE, gen)

        # 🔥 最后再强化搜索一次，保证解最多
        self.PL, self.PE, self.PP = self.Pareto_local_search(self.PL, self.PE, self.PP)
        self.metric.record(self.PE, gen)

        used_time = time.time() - start_time
        print('used time:', used_time)
        print('🔥 FINAL PF SIZE =', len(self.PE))
        self.metric.recordTime(used_time)
        self.metric.recordfinal(self.PE)

    # ===================== 绘图：Cost / Makespan =====================
    def draw(self, problemname, outpath, repeat):
        pf1 = [p.F_value[0] for p in self.PE]
        pf2 = [p.F_value[1] for p in self.PE]
        plt.figure()
        plt.xlabel('Total Cost')
        plt.ylabel('Makespan')
        plt.scatter([a.F_value[0] for a in self.PL], [a.F_value[1] for a in self.PL], c='black', s=4)
        plt.scatter(pf1, pf2, c='red', s=10)
        plt.tight_layout()

    def plot_map(self):
        pass

    def save(self, time, problemname, outpath):
        pf1 = [str(p.F_value[0]) for p in self.PE]
        pf2 = [str(p.F_value[1]) for p in self.PE]
        with open(outpath + problemname.split('.')[0] + '_results.csv', 'a+') as f:
            f.write(','.join(pf1) + '\t')
            f.write(','.join(pf2) + '\t')
            f.write(str(time) + '\n')

    def draw_HV(self):
        worest_node = np.array([9999, 9999])
        best_node = np.array([0, 0])
        self.metric.cal_HV(worest_node, best_node)
        X = self.metric.gen
        Y = self.metric.HVs
        plt.figure()
        plt.plot(X, Y, label='HV')
        plt.xlabel('Generations')
        plt.ylabel('Hypervolume')
        plt.legend()
        plt.tight_layout()
        plt.show()