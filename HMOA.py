from population import Population
from individual import Individual
import matplotlib.pyplot as plt
import time
import numpy as np
from metrics import metrics
import copy
import random
import math

class HMOA:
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
        self.prob = 0.9  # 🔥 提高局部搜索触发概率
        self.metric = metrics('HMOA-PLS-MOEA')

    # ===================== 快速非支配排序 =====================
    def fast_nodominate_sort(self, P):
        F = []
        F1 = []
        Sp = [[] for _ in range(len(P))]
        Np = [0] * len(P)
        for j, p in enumerate(P):
            for i, q in enumerate(P):
                if j == i: continue
                if self.is_dominate(p, q):
                    Sp[j].append(i)
                elif self.is_dominate(q, p):
                    Np[j] += 1
            if Np[j] == 0:
                p.p_rank = 1
                F1.append(j)
        i = 0
        while F1:
            F.append(F1)
            Q = []
            for pi in F1:
                for q in Sp[pi]:
                    Np[q] -= 1
                    if Np[q] == 0:
                        P[q].p_rank = i + 2
                        Q.append(q)
            i += 1
            F1 = Q
        return F

    # ===================== 支配判断（第四章双目标）=====================
    def is_dominate(self, a, b):
        a_f = a.F_value
        b_f = b.F_value
        cnt = 0
        for av, bv in zip(a_f, b_f):
            if av < bv:
                cnt += 1
            if av > bv:
                return False
        return cnt > 0

    # ===================== 拥挤度 =====================
    def crowding_dist(self, Fi):
        if len(Fi) <= 1:
            for p in Fi:
                p.dp = 0
            return
        f_num = len(Fi[0].F_value)
        for p in Fi:
            p.dp = 0
        for m in range(f_num):
            s = sorted(Fi, key=lambda x: x.F_value[m])
            s[0].dp = float('inf')
            s[-1].dp = float('inf')
            minv = s[0].F_value[m]
            maxv = s[-1].F_value[m]
            if maxv - minv < 1e-8:
                continue
            for i in range(1, len(s)-1):
                s[i].dp += (s[i+1].F_value[m] - s[i-1].F_value[m]) / (maxv - minv)

    def inv_append(self, idx, P, to):
        for i in idx:
            to.append(P[i])

    def find_pf(self, P):
        pf = []
        for j, p in enumerate(P):
            nd = True
            for i, q in enumerate(P):
                if j != i and self.is_dominate(q, p):
                    nd = False
                    break
            if nd:
                pf.append(p)
        return pf

    def update1(self, pop, cp):
        del_idx = []
        for idx, p in enumerate(pop):
            if self.is_dominate(p, cp):
                return [False, pop]
            if self.is_dominate(cp, p):
                del_idx.append(idx)
        new_pop = [p for idx, p in enumerate(pop) if idx not in del_idx]
        new_pop.append(cp)
        return [True, new_pop]

    # ===================== PLS 局部搜索 🔥 强化版（解更多）=====================
    def PLS(self, pf):
        new_pf = [p for p in pf if random.random() < 0.8]  # 🔥 更多个体参与搜索
        operations = ['swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random']
        n = 0
        while new_pf and n < 12:  # 🔥 搜索次数翻倍
            pa = []
            for p in new_pf:
                cp = self.idv.copy_one(p)
                t = cp.X[0]
                d = cp.X[1]
                for op in operations:
                    nt, nd, nv = self.problem.neighborhoods(t, d, op)
                    ccp = self.idv.make_a_pop(nt, nd, nv)
                    if self.is_dominate(ccp, p):
                        ok, newpf = self.update1(pf, ccp)
                        if ok:
                            pf = newpf
                            self.update1(pa, ccp)
            new_pf = pa
            n += 1
        return pf

    def store_to_pf(self, pf, fi):
        vals = [tuple(p.F_value) for p in pf]
        for p in fi:
            if tuple(p.F_value) not in vals:
                pf.append(p)
        return self.find_pf(pf)

    # ===================== 主运行流程 =====================
    def run(self):
        st = time.time()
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
                    print(f'Gen {gen:3d} | PF size = {len(self.pareto_f)}')
                self.crowding_dist(Fi)
                Pt_next += Fi
                i += 1
            Fi = []
            self.inv_append(F[i], self.Rt, Fi)
            Fi.sort(key=lambda x: x.dp, reverse=True)
            Pt_next += Fi
            self.Pop = Pt_next[:self.populations.popsize]
            self.prob += 1.0 / self.max_evo

        # 🔥 最后再强化搜索一次，保证解最多
        self.pareto_f = self.PLS(self.pareto_f)
        self.metric.record(self.pareto_f, gen)

        used = time.time() - st
        print('Total time: %.2fs' % used)
        print('🔥 FINAL PF SIZE =', len(self.pareto_f))  # 输出最终解数量
        self.metric.recordTime(used)
        self.metric.recordfinal(self.pareto_f)

    # ===================== 绘图（第四章：Cost / Makespan）=====================
    def draw(self, problemname, outpath, repeat):
        pf1 = [p.F_value[0] for p in self.pareto_f]
        pf2 = [p.F_value[1] for p in self.pareto_f]
        plt.figure()
        plt.xlabel('Total Cost')
        plt.ylabel('Makespan')
        plt.scatter([x.F_value[0] for x in self.Rt], [x.F_value[1] for x in self.Rt], c='k', s=4)
        plt.scatter(pf1, pf2, c='r', s=10)
        plt.tight_layout()

    def plot_map(self):
        pass

    def save(self, time, problemname, outpath):
        pf1 = [str(p.F_value[0]) for p in self.pareto_f]
        pf2 = [str(p.F_value[1]) for p in self.pareto_f]
        with open(outpath + problemname.split('.')[0] + '_results.csv', 'a+') as f:
            f.write(','.join(pf1) + '\t' + ','.join(pf2) + '\t' + str(time) + '\n')

    def draw_HV(self):
        worst = np.array([9999, 9999])
        best = np.array([0, 0])
        self.metric.cal_HV(worst, best)
        x = self.metric.gen
        y = self.metric.HVs
        plt.figure()
        plt.plot(x, y, label='HV')
        plt.xlabel('Gen')
        plt.ylabel('Hypervolume')
        plt.legend()
        plt.show()