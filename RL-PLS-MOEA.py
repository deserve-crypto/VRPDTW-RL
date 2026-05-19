from population import Population
from individual import Individual
import matplotlib.pyplot as plt
import time
import numpy as np
from metrics import metrics
import copy
import random

class RL_PLS_MOEA:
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
        self.prob = 0.7
        self.metric = metrics('RL-PLS-MOEA')

        # ======================
        # ✅ 强化学习 Q-table 用于选择邻域算子
        # ======================
        self.actions = [ 'swap', 't2d', 'd2t', 'relocation', '2opt', 'id_greedy', 'id_random']
        self.q_table = {}
        self.alpha = 0.3    # 学习率
        self.gamma = 0.9    # 折扣因子
        self.epsilon = 0.5  # 🔥 提高探索率 → 更多新解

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
            i += 1
            F1 = Q
        return F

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

    def crowding_dist(self, Fi):
        if len(Fi) <= 2:
            for p in Fi:
                p.dp = float('inf')
            return
        f_num = len(Fi[0].F_value)
        for p in Fi:
            p.dp = 0
        for m in range(f_num):
            Fi_sorted = sorted(Fi, key=lambda x: x.F_value[m])
            min_val = Fi_sorted[0].F_value[m]
            max_val = Fi_sorted[-1].F_value[m]
            Fi_sorted[0].dp = float('inf')
            Fi_sorted[-1].dp = float('inf')
            for f in range(1, len(Fi_sorted)-1):
                if max_val - min_val > 1e-9:
                    Fi_sorted[f].dp += (Fi_sorted[f+1].F_value[m] - Fi_sorted[f-1].F_value[m]) / (max_val - min_val)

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
        for idx, p in enumerate(pop):
            if self.is_dominate(p, cp):
                return [False, pop]
            if self.is_dominate(cp, p):
                delete.append(idx)
        for idx, p in enumerate(pop):
            if idx not in delete:
                new_pop.append(p)
        new_pop.append(cp)
        return [True, new_pop]

    # ======================
    # ✅ 强化学习选择邻域算子
    # ======================
    def rl_select_operator(self, state):
        if random.uniform(0,1) < self.epsilon:
            return random.choice(self.actions)
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        return self.actions[np.argmax(self.q_table[state])]

    def rl_update_q(self, state, action, reward, next_state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(len(self.actions))
        a_idx = self.actions.index(action)
        old = self.q_table[state][a_idx]
        target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state][a_idx] = (1 - self.alpha) * old + self.alpha * target

    # ======================
    # ✅ RL 驱动的 PLS 局部搜索
    # ======================
    def RL_PLS(self, pf):
        new_pf = [p for p in pf if random.random() < 0.7]  # 🔥 更多个体参与搜索
        max_iter = 10  # 🔥 局部搜索次数翻倍 → 更多新解
        for _ in range(max_iter):
            pa = []
            for p in new_pf:
                cp = self.idv.copy_one(p)
                s_truck = cp.X[0]
                s_drone = cp.X[1]

                # 强化学习选择算子
                state = tuple(p.F_value)
                op = self.rl_select_operator(state)

                new_t, new_d, s_new = self.problem.neighborhoods(s_truck, s_drone, op)
                ccp = self.idv.make_a_pop(new_t, new_d, s_new)

                # 奖励：如果支配则 +1
                reward = 1 if self.is_dominate(ccp, p) else -0.1
                next_state = tuple(ccp.F_value)
                self.rl_update_q(state, op, reward, next_state)

                if self.is_dominate(ccp, p):
                    flag, pop = self.update1(pf, ccp)
                    if flag:
                        pf = pop
                        self.update1(pa, ccp)
            new_pf = [x for x in pa if x not in new_pf]
        return pf

    def store_to_pf(self, pf, fi):
        sol_set = [tuple(p.F_value) for p in pf]
        for p in fi:
            if tuple(p.F_value) not in sol_set:
                pf.append(p)
        return self.find_pf(pf)

    def inv_append(self, idx, P, to):
        for i in idx:
            to.append(P[i])

    # ======================
    # 主流程
    # ======================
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
                    # ✅ 调用 RL-PLS
                    self.pareto_f = self.RL_PLS(self.pareto_f)
                    self.metric.record(self.pareto_f, gen)
                    print(f'{gen} th pareto len {len(self.pareto_f)}')
                self.crowding_dist(Fi)
                Pt_next += Fi
                i += 1

            # 🔥 保留更多精英，不让解丢失
            Fi_rest = sorted([self.Rt[k] for k in F[i]], key=lambda x: x.dp, reverse=True)
            Pt_next += Fi_rest[:self.populations.popsize - len(Pt_next)]
            self.Pop = Pt_next

        # 最后再强化搜索一次
        self.pareto_f = self.RL_PLS(self.pareto_f)
        self.metric.record(self.pareto_f, self.max_evo)
        print(f'Final pareto len: {len(self.pareto_f)}')