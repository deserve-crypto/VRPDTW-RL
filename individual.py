import random
import copy

class Individual:

    def __init__(self):

        self.Np = 0 
        self.Sp = []
        self.p_rank = 0  # rank
        self.dp = 0  # crowding distance
        # solution
        self.X = []
        # function values
        self.F_value = []

        # SPEA2
        self.S = []                           
        self.D = []                        
        self.R = []                           
        self.F = 0                             
        self.KNN = 0                            

        # MOEAD
        self.index = 0

     
    def creat_one(self):
        one = Individual()
        return one

    def reset_one(self, one):
        one.Np = 0
        one.Sp = []
        one.p_rank = 0
        one.dp = 0
        one.F = 0
        return one

    def copy_one(self, parent):
        child = Individual()
        child.Np = 0
        child.Sp = []
        child.p_rank = 0
        child.dp = 0
        child.F = 0
        child.X = copy.deepcopy(parent.X)
        child.F_value = copy.deepcopy(parent.F_value)
        return child

    def make_a_pop(self, s_truck, s_drone, s):
        p = Individual()
        p.X = [s_truck, s_drone]
        p.F_value = s
        return p


