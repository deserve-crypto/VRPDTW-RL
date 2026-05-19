# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import random
import pandas as pd
import os
import importlib.util

from Myproblem import MyProblem
from MOEAD import MOEAD
from MOMAD import MOMAD
from HMOA import HMOA
from NSGAII import NSGAII
from tools import *

spec = importlib.util.spec_from_file_location("RL_PLS_MOEA", "./RL-PLS-MOEA.py")
RL_PLS_MOEA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RL_PLS_MOEA)

from pymoo.indicators.hv import HV

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'STHeiti', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def convert_to_two_lists(array):
    x, y = [], []
    for row in array:
        x.append(row[0])
        y.append(row[1])
    return x, y

def HV_Cal(pf, global_ref):
    pf = np.array(pf)
    if len(pf) == 0:
        return 0.0
    ind = HV(ref_point=global_ref)
    return ind(pf)

def is_weakdominates(a, b):
    return all(av <= bv for av, bv in zip(a, b)) and any(av < bv for av, bv in zip(a, b))

def C_metric(pf1, pf2):
    if len(pf2) == 0:
        return 0
    count = 0
    for s2 in pf2:
        if any(is_weakdominates(s1, s2) for s1 in pf1):
            count += 1
    return count / len(pf2)

def run_single_experiment(args):
    problem_name, algorithm_name, run_id, NIND, max_iter, file_path = args
    print(f"[第{run_id+1}次] 运行 {algorithm_name} 算例 {problem_name}")
    start_time = time.time()

    problem = MyProblem(problem_name, file_path)

    if algorithm_name == "NSGA-II":
        algo = NSGAII(problem, NIND, max_iter)
    elif algorithm_name == "MOEAD":
        algo = MOEAD(problem, NIND, max_iter)
    elif algorithm_name == "PLS-MOEA":
        algo = HMOA(problem, NIND, max_iter)
        algo.metric.algorithm = "PLS-MOEA"
    elif algorithm_name == "MOMAD":
        algo = MOMAD(problem, NIND, max_iter)
    elif algorithm_name == "RL-PLS-MOEA":
        algo = RL_PLS_MOEA.RL_PLS_MOEA(problem, NIND, max_iter)

    algo.run()

    if hasattr(algo, 'pareto_f'):
        pf = algo.pareto_f
    elif hasattr(algo, 'PE'):
        pf = algo.PE
    else:
        pf = []

    elapsed = time.time() - start_time
    pf_values = [ind.F_value for ind in pf] if len(pf) > 0 else []
    print(f"完成 {algorithm_name} | 解数量={len(pf_values)} | 耗时={elapsed:.1f}s")
    return {
        'problem': problem_name,
        'algorithm': algorithm_name,
        'run': run_id,
        'pf': pf_values,
        'time': elapsed
    }

def plot_three_figures(pf_dict, hv_records, problem_name):
    out_dir = "figures"
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, problem_name)

    colors = {
        "NSGA-II": "red",
        "MOEAD": "blue",
        "PLS-MOEA": "green",
        "MOMAD": "purple",
        "RL-PLS-MOEA": "orange"
    }

    plt.figure(figsize=(8, 5))
    for name, pf in pf_dict.items():
        x, y = convert_to_two_lists(pf)
        plt.scatter(x, y, label=name, s=22, color=colors[name], alpha=0.8)
    plt.xlabel('总成本')
    plt.ylabel('最大完工时间')
    plt.title(f'{problem_name} 帕累托前沿')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}_pareto.png", dpi=300)
    plt.show()
    plt.close()

    names, means, stds = [], [], []
    for k, v in hv_records.items():
        names.append(k)
        means.append(np.mean(v))
        stds.append(np.std(v))
    plt.figure(figsize=(8, 5))
    plt.bar(names, means, yerr=stds, capsize=5)
    plt.ylabel('HV指标')
    plt.title(f'{problem_name} HV对比')
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig(f"{prefix}_hv.png", dpi=300)
    plt.show()
    plt.close()

    names = list(pf_dict.keys())
    size = len(names)
    matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            if i != j:
                matrix[i][j] = C_metric(pf_dict[names[i]], pf_dict[names[j]])
    plt.figure(figsize=(7, 5))
    sns.heatmap(matrix, annot=True, xticklabels=names, yticklabels=names, cmap="Blues")
    plt.title(f'{problem_name} C-metric矩阵')
    plt.tight_layout()
    plt.savefig(f"{prefix}_cmetric.png", dpi=300)
    plt.show()
    plt.close()

    print(f"✅ 图片已保存到 figures 文件夹")

def generate_result_table(hv_results, time_results, problem_list, algorithms):
    print("\n" + "=" * 80)
    print("算法对比结果表")
    print("=" * 80)
    for p in problem_list:
        print(f"\n算例：{p}")
        for a in algorithms:
            hv = hv_results[p][a]
            t = time_results[p][a]
            print(f"{a:12s} | 均值HV:{np.mean(hv):.3f} | 平均时间:{np.mean(t):.1f}s")

if __name__ == "__main__":
    file_path = os.path.join(os.path.dirname(__file__), 'benchmark', '')
    problem_list = ['n20w80_003.json']
    algorithms = ['RL-PLS-MOEA', 'PLS-MOEA', 'MOEAD', 'MOMAD', 'NSGA-II']

    # 🔥 强化版参数，解直接变多
    NIND = 200
    max_iter = 200
    RUNS = 1

    tasks = []
    for problem_name in problem_list:
        for algorithm_name in algorithms:
            for run_id in range(RUNS):
                tasks.append((problem_name, algorithm_name, run_id, NIND, max_iter, file_path))

    print(f"总共任务数：{len(tasks)}")
    start_time_total = time.time()

    results = []
    for task in tasks:
        res = run_single_experiment(task)
        results.append(res)

    print(f"\n总运行时间：{(time.time() - start_time_total)/60:.1f} 分钟")

    all_solutions = []
    for r in results:
        all_solutions += r['pf']
    all_solutions = np.array(all_solutions)
    global_ref = np.max(all_solutions, axis=0) + 1
    print(f"\n🌍 全局参考点: {global_ref}")

    hv_results = {}
    time_results = {}
    pf_results = {}
    for p in problem_list:
        hv_results[p] = {a: [] for a in algorithms}
        time_results[p] = {a: [] for a in algorithms}
        pf_results[p] = {a: None for a in algorithms}

    for r in results:
        p = r['problem']
        a = r['algorithm']
        pf = r['pf']
        hv = HV_Cal(pf, global_ref)
        hv_results[p][a].append(hv)
        time_results[p][a].append(r['time'])
        pf_results[p][a] = r['pf']

    generate_result_table(hv_results, time_results, problem_list, algorithms)

    for p in problem_list:
        plot_three_figures(pf_results[p], hv_results[p], p.replace(".json", ""))

    print("\n🎉 全部运行完成！")