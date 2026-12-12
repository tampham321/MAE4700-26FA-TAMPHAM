"""Small-strain isotropic elasticity, SI units, unit thickness."""
from ast import literal_eval
from pathlib import Path
from itertools import product
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

INPUTS = ('nodal_coordinates','connectivity_array','element_materials',
          'analysis_type','external_nodal_forces','surface_tractions','displacement_BCs')
OUTPUTS = ('nodal_displacements','reaction_forces','element_stresses')

def solve(nodes, cells, materials, analysis, forces, tractions, bc):
    x = np.asarray(nodes,float)
    c = np.asarray(cells,int)
    ne,n = c.shape
    E,v = np.asarray(materials,float).T
    analysis = [analysis[0].replace("_"," ")]
    if analysis[0] not in ('plane stress','plane strain'):
        raise ValueError(analysis)
    strain = analysis[0]=='plane strain'
    mu = E/(2*(1+v))
    lam = 2*mu*v/(1-2*v if strain else 1-v)
    D = np.zeros((ne,3,3))
    D[:,0,0] = D[:,1,1] = lam+2*mu
    D[:,0,1] = D[:,1,0] = lam
    D[:,2,2] = mu
    xy = x[c]
    def gradients(r,s):
        if n==3:
            d = np.array([[-1,1,0],[-1,0,1]])
        else:
            d = np.array([[s-1,1-s,1+s,-1-s],[r-1,-1-r,1+r,1-r]])/4
        J = d @ xy
        det = np.linalg.det(J)
        if np.any(det<=0):
            raise ValueError('Check CCW connectivity and element geometry')
        g = np.linalg.inv(J) @ d
        B = np.zeros((ne,3,2*n))
        B[:,0,::2] = B[:,2,1::2] = g[:,0]
        B[:,1,1::2] = B[:,2,::2] = g[:,1]
        return B,det

    if n==3:
        rule = [(1/3,1/3,0.5)]
    elif n==4:
        rule = [(r,s,1) for r,s in product(np.array([-1,1])/np.sqrt(3),repeat=2)]
    else:
        raise ValueError('Expected T3 or Q4')
    ke = np.zeros((ne,2*n,2*n))
    for r,s,w in rule:
        B,det = gradients(r,s)
        ke += (B.transpose(0,2,1) @ D @ B)*(w*det[:,None,None])
    dof = (2*c[:,:,None]+np.arange(2)).reshape(ne,-1)
    rows = np.broadcast_to(dof[:,:,None],ke.shape)
    F = np.array(forces,float,copy=True)
    for i,j,tx,ty in tractions:
        F[[i,j]] += np.linalg.norm(x[i]-x[j])*np.array([tx,ty])/2
    F = F.ravel()
    K = coo_matrix((ke.ravel(),(rows.ravel(),rows.transpose(0,2,1).ravel())),
                   shape=(F.size,F.size)).tocsr()
    u = np.array(bc,float,copy=True).ravel()
    free = np.isnan(u)
    u[free] = 0
    if free.any():
        u[free] = spsolve(K[free][:,free],(F-K@u)[free])
    R = K@u-F
    R[free] = 0
    B,_ = gradients(0,0)
    a,b,t = (D @ B @ u[dof][...,None])[:,:,0].T
    z = v*(a+b) if strain else 0
    vm = np.sqrt(((a-b)**2+(b-z)**2+(z-a)**2)/2+3*t*t)
    return u.reshape(-1,2),R.reshape(-1,2),np.column_stack((a,b,t,vm))

def read(name):
    return literal_eval(Path(name+'.txt').read_text())

if __name__=='__main__':
    if not Path('nodal_coordinates.txt').exists():
        import os
        os.chdir(Path(__file__).resolve().parent)
    for key,data in zip(OUTPUTS,solve(*map(read,INPUTS))):
        Path(key+'.txt').write_text(repr(data.tolist()))
