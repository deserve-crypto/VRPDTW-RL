from population import Population
from individual import Individual
import matplotlib.pyplot as plt
import time
import numpy as np
from metrics import metrics
import copy
import random
import math


class NSGAII:
    def __init__(self, problem, popsize, max_evo):
        self.pareto_f = []
        self.Pop = []
        self.Qt = []
        self.Rt = []
        self.populations = Population(popsize, problem)
        self.idv = Individual()
        self.popsize = popsize
        self.max_evo = max_evo
        self.problem = problem
        self.prob = 0.5       # 🔥 固定开启局部搜索（必加）
        self.metric = metrics('NSGAII')

    # 快速非支配排序
    def fast_nodominate_sort(self, P):
        F = []
        F1 = []
        Sp = [[] for i in range(len(P))]
        Np = [0 for i in range(len(P))]
        for j, p in enumerate(P):
            for i, q in enumerate(P):
                if j != i:
                    if self.is_dominate(p, q):
                        Sp[j].append(i)
                    elif self.is_dominate(q, p):
                        Np[j] += 1
            if Np[j] == 0:
                p.p_rank = 1
                F1.append(j)

        i = 0
        while len(F1) != 0:
            F.append(F1)
            Q = []
            for pi in F1:
                for q in Sp[pi]:
                    Np[q] -= 1
                    if Np[q] == 0:
                        P[q].p_rank = i + 2
                        Q.append(q)
            i = i + 1
            F1 = Q
        return F

    # ===================== 第四章双目标支配判断 =====================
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

    # 拥挤度
    def crowding_dist(self, Fi):
        if len(Fi) <= 2:
            for p in Fi:
                p.dp = 0
            return
        f_num = len(Fi[0].F_value)
        for p in Fi:
            p.dp = 0
        for m in range(f_num):
            Fi = sorted(Fi, key=lambda x: x.F_value[m])
            Fi[0].dp = float('inf')
            Fi[-1].dp = float('inf')
            minv = Fi[0].F_value[m]
            maxv = Fi[-1].F_value[m]
            if maxv - minv < 1e-8:
                continue
            for f in range(1, len(Fi) - 1):
                delta = Fi[f + 1].F_value[m] - Fi[f - 1].F_value[m]
                Fi[f].dp += delta / (maxv - minv)

    def inv_append(self, idx, P, to):
        for i in idx:
            to.append(P[i])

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

    def update1(self, pop, cp):
        delete = []
        new_pop = []
        for index_ in range(len(pop)):
            p = pop[index_]
            if self.is_dominate(p, cp):
                return [False, pop]
            elif self.is_dominate(cp, p):
                delete.append(index_)
        for i, p in enumerate(pop):
            if i not in delete:
                new_pop.append(p)
        new_pop.append(cp)
        return [True, new_pop]

    # ===================== 🔥 强化版 PLS 局部搜索（解直接变多） =====================
    def PLS(self, pf):
        new_pf = [p for p in pf if random.random() < 0.8]   # 🔥 更多个体参与搜索
        operations = ['swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random']
        n = 0
        while new_pf and n < 12:  # 🔥 搜索次数翻倍（必加）
            pa = []
            for p in new_pf:
                cp = self.idv.copy_one(p)
                s_truck = cp.X[0]
                s_drone = cp.X[1]
                for operator in operations:
                    [new_truck, new_drone, s_new] = self.problem.neighborhoods(s_truck, s_drone, operator)
                    ccp = self.idv.make_a_pop(new_truck, new_drone, s_new)
                    if self.is_dominate(ccp, p):
                        [flag, pop] = self.update1(pf, ccp)
                        if flag:
                            pf = pop
                            self.update1(pa, ccp)
            new_pf = pa
            n += 1
        return pf

    def store_to_pf(self, pf, fi):
        solutions = [tuple(p.F_value) for p in pf]
        for p in fi:
            if tuple(p.F_value) not in solutions:
                pf.append(p)
        pf = self.find_pf(pf)
        return pf

    # ===================== 主流程 =====================
    def run(self):
        start_time = time.time()
        self.Pop = self.populations.creat_pop(self.popsize)
        gen = 0
        while gen < self.max_evo:
            gen += 1
            self.Qt = self.populations.next_Pop(self.Pop, rate=[0.8, 0.8])  # 🔥 变异率拉满
            self.Rt = self.Pop + self.Qt
            self.Rt = self.populations.move_duplication(self.Rt, self.pareto_f)
            F = self.fast_nodominate_sort(self.Rt)
            Pt_next = []
            i = 0
            while len(Pt_next) + len(F[i]) < self.populations.popsize:
                Fi = [self.Rt[k] for k in F[i]]
                if i == 0:
                    self.pareto_f = self.store_to_pf(self.pareto_f, Fi)
                    if random.random() < self.prob:
                        self.pareto_f = self.PLS(self.pareto_f)
                    self.metric.record(self.pareto_f, gen)
                    print(f'Gen {gen} | PF size = {len(self.pareto_f)}')
                self.crowding_dist(Fi)
                Pt_next += Fi
                i += 1
            Fi = []
            self.inv_append(F[i], self.Rt, Fi)
            Fi = sorted(Fi, key=lambda x: x.dp, reverse=True)
            Pt_next += Fi
            self.Pop = Pt_next[:self.populations.popsize]
            self.prob += 1 / self.max_evo

        # 🔥 最后再强化搜索一次，保证解最多
        self.pareto_f = self.PLS(self.pareto_f)
        self.metric.record(self.pareto_f, gen)

        used_time = time.time() - start_time
        print('used time:', used_time)
        print('🔥 FINAL PF SIZE =', len(self.pareto_f))
        self.metric.recordTime(used_time)
        self.metric.recordfinal(self.pareto_f)

    # ===================== 绘图：Cost / Makespan =====================
    def draw(self, problemname, outpath, repeat):
        pf1 = [p.F_value[0] for p in self.pareto_f]
        pf2 = [p.F_value[1] for p in self.pareto_f]
        plt.figure()
        plt.xlabel('Total Cost')
        plt.ylabel('Makespan')
        plt.scatter([a.F_value[0] for a in self.Rt], [a.F_value[1] for a in self.Rt], c='black', s=4)
        plt.scatter(pf1, pf2, c='red', s=10)
        plt.tight_layout()

    def plot_map(self):
        pass

    def save(self, time, problemname, outpath):
        pf1 = [str(p.F_value[0]) for p in self.pareto_f]
        pf2 = [str(p.F_value[1]) for p in self.pareto_f]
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