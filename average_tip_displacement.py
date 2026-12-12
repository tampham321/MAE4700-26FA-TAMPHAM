from pathlib import Path
from ast import literal_eval
import numpy as np

def average_tip_displacement(nodes,u):
    x,y = np.asarray(nodes,float).T
    end = np.flatnonzero(x==x.max())
    end = end[np.argsort(y[end])]
    v = np.asarray(u)[end,1]
    dy = np.diff(y[end])
    return dy @ ((v[:-1]+v[1:])/2)/dy.sum()

if __name__=='__main__':
    print(average_tip_displacement(*(literal_eval(Path(k+'.txt').read_text())
          for k in ('nodal_coordinates','nodal_displacements'))))
