import numpy as np


class Graph:
    def __init__(self):
        edges = [(0,1),(1,2),(3,4),(4,5),(0,3),(0,6),(3,9),(6,9),(6,7),(7,8),(9,10),(10,11)]
        a = np.zeros((12,12),np.float32)
        for source,target in edges:
            a[target,source] = 1
        def normalize(x):
            return x / np.maximum(x.sum(1,keepdims=True),1)
        self.A = np.stack([np.eye(12,dtype=np.float32),normalize(a),normalize(a.T)])
