from population import Population
from individual import Individual
import matplotlib.pyplot as plt
import time
import numpy as np
from metrics import metrics
from tools import *
import copy
import random


class MOEAD:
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
        self.metric = metrics('MOEAD')

        # 权重向量
        self.weights = generate_W(self.popsize)
        self.T = 8  # 🔥 扩大邻域，搜索更强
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

    # 分解函数：适配【成本 + 完工时间】
    def is_better(self, i, p1, p2):
        qbxf1 = 0
        qbxf2 = 0
        for m in range(2):
            qbxf1 += normalization(p1.F_value[m], self.populations.nadirpoint[m], self.populations.refpoint[m]) * \
                     self.weights[i][m]
            qbxf2 += normalization(p2.F_value[m], self.populations.nadirpoint[m], self.populations.refpoint[m]) * \
                     self.weights[i][m]
        return qbxf1 < qbxf2

    # ===================== 🔥 强化版局部搜索：一次试所有算子 =====================
    def impove_solution(self, i, p):
        best_y = p
        operations = ['swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random']

        # 🔥 一次遍历所有算子，找最优解
        for op in operations:
            cp = self.idv.copy_one(p)
            s_truck = cp.X[0]
            s_drone = cp.X[1]

            new_truck, new_drone, s_new = self.problem.neighborhoods(s_truck, s_drone, op)
            cp.X[0] = new_truck
            cp.X[1] = new_drone
            cp.F_value = s_new

            if self.is_better(i, cp, best_y):
                best_y = cp

        return best_y

    # ===================== 主运行流程 =====================
    def run(self):
        start_time = time.time()

        # 初始化种群
        self.PL = self.populations.creat_pop(self.popsize, refpoint=True, weights=self.weights)
        self.PE = self.find_pf(self.PL)

        gen = 0
        print('%s th pareto len %s:' % (gen, len(self.PE)))

        while gen < self.max_evo:
            gen += 1
            for pi, p in enumerate(self.PL):
                Bi = self.neighbor[pi]
                k = np.random.randint(self.T)
                l = np.random.randint(self.T)
                ik = Bi[k]
                il = Bi[l]
                Xk = self.PL[ik]
                Xl = self.PL[il]

                # 交叉产生子代
                Y = self.populations.reproduction(Xk, Xl)
                if len(Y) == 1:
                    y = Y[0]
                else:
                    y1, y2 = Y[0], Y[1]
                    y = y1 if self.is_better(pi, y1, y2) else y2

                # 🔥 强化局部搜索
                y = self.impove_solution(pi, y)

                # 更新参考点
                if y.F_value[0] > self.populations.nadirpoint[0]:
                    self.populations.nadirpoint[0] = y.F_value[0]
                if y.F_value[1] > self.populations.nadirpoint[1]:
                    self.populations.nadirpoint[1] = y.F_value[1]
                if y.F_value[0] < self.populations.refpoint[0]:
                    self.populations.refpoint[0] = y.F_value[0]
                if y.F_value[1] < self.populations.refpoint[1]:
                    self.populations.refpoint[1] = y.F_value[1]

                # 更新邻域
                for j in Bi:
                    if self.is_better(j, y, self.PL[j]):
                        self.PL[j] = y

                # 更新外部档案
                self.PE = self.update_pf(self.PE, y)

            print('%s th pareto len %s:' % (gen, len(self.PE)))
            self.metric.record(self.PE, gen)

        used_time = time.time() - start_time
        print('used time:', used_time)
        print('🔥 FINAL PF SIZE =', len(self.PE))
        self.metric.recordTime(used_time)
        self.metric.recordfinal(self.PE)

    # ===================== 绘图（Cost / Makespan）=====================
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