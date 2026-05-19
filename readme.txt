Coded by Qizhang Luo.

For  any question, please contact qz_luo@csu.edu.cn (Qizhang Luo)

If you use the codes, please cite the following reference:

Luo Q, Wu G, Ji B, et al. Hybrid multi-objective optimization approach with pareto local search for collaborative truck-drone routing problems considering flexible time Windows[J]. IEEE Transactions on Intelligent Transportation Systems, 2021.

###########################

How to use the code:

1 Run the code via the 'experiment.py'. You may output different kind of results via different functions in 'experiment.py':
--Function myAlgorithm.draw() outputs  the Pareto front
--Function myAlgorithm.plot_map() outputs the routes of truck and drones
--Function myAlgorithm.draw_HV() outputs the trajectory of HV values
You also can store the results for algorithm comparisons.

2 You may change the algorithm parameters in algorithm files (.py). HMOA is our proposed algorithm, while other algorithms (HMOA_noLS, MOEAD, and MOMAD) are comparison algorithms used in our paper.

3 You may change the problem parameters in Myproblem.py.


