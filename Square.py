import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import sys

#Flow around a square

L_x = 2         #x length
L_y = 0.5         #y length
T = 10           #Total time
n_x = 150          #number of grid points
n_y = 150
n_t = 500000     #number of time steps
dx = L_x/n_x     
dy = L_y/n_y
dt = T/n_t
M = 0.5             #Mach number
Re = 400          #Reynolds number
N = 500           #number of frames
n_cg = 4         #plot coarse grain

n_b_f = round(n_y * 0.35)         #square position
n_t_f = round(n_y * 0.65)
n_l_f = round(n_x * 0.3)
n_r_f = round(n_x * 0.35)

if (dt/(M*dx))>=0.02:
    sys.exit("X parameters not stable")
if (dt/(M*dy))>=0.02:
    sys.exit("Y parameters not stable")

a_1 = dt/dx
a_2 = dt/dy
a_3 = dt/(dx * pow(M,2))
a_4 = dt/(dy * pow(M,2))
a_5 = 4 * dt/(3 * Re * pow(dx,2))
a_6 = dt/(Re * pow(dy,2))
a_7 = dt/(Re * pow(dx,2))
a_8 = 4 * dt/(3 * Re * pow(dy,2))
a_9 = dt/(12 * Re * dx * dy)
a_10 = 2 * (a_5 + a_6)
a_11 = 2 * (a_7 + a_8)
a_12 = pow(M,2)/(dx*Re)
a_13 = pow(M,2)/(dy*Re)

u = np.zeros(shape=(n_y,n_x))     #x velocity component
v = np.zeros(shape=(n_y,n_x))     #y velocity component
rho = np.ndarray(shape=(n_y,n_x))   #density
rho.fill(1)
p_x = np.zeros(shape=(n_y,n_x))
p_y = np.zeros(shape=(n_y,n_x))
pred_rho = np.ndarray(shape=(n_y,n_x))
pred_rho.fill(1) 
pred_p_x = np.zeros(shape=(n_y,n_x))
pred_p_y = np.zeros(shape=(n_y,n_x))
next_rho = np.ndarray(shape=(n_y,n_x)) 
next_rho.fill(1)

a = np.linspace(M, 0, n_l_f-2)
b = np.linspace(M, 0, round(n_y * 0.2))
p_x[round(n_y * 0.2):(n_y-round(n_y * 0.2)),0:n_l_f-2] = np.tile(a, (n_y-2*round(n_y * 0.2), 1))
p_x[0:round(n_y * 0.2),n_l_f-3:n_x] = np.tile(b[:,None], (1,  n_x-n_l_f+3))
c = np.maximum(np.tile(a, (round(n_y * 0.2), 1)),np.tile(b[:,None], (1, n_l_f-2)))
p_x[0:round(n_y * 0.2),0:n_l_f-2] = c
b = b[::-1]
c = np.maximum(np.tile(a, (round(n_y * 0.2), 1)),np.tile(b[:,None], (1, n_l_f-2)))
p_x[(n_y-round(n_y * 0.2)):n_y,n_l_f-3:n_x] = np.tile(b[:,None], (1, n_x-n_l_f+3))
p_x[(n_y-round(n_y * 0.2)):n_y,0:n_l_f-2] = c
u = p_x/rho
v = p_y/rho


def Partial_Pred(rho_0, p_x_0, p_y_0 ,x_in, x_fin, y_in, y_fin):
    rho_pred = rho_0[y_in:y_fin,x_in:x_fin] - a_1*(p_x_0[y_in:y_fin,x_in+1:x_fin+1]-p_x_0[y_in:y_fin,x_in:x_fin]) - a_2*(p_y_0[y_in+1:y_fin+1,x_in:x_fin]-p_y_0[y_in:y_fin,x_in:x_fin])
    p_x_pred = p_x_0[y_in:y_fin,x_in:x_fin] - a_3*(rho_0[y_in:y_fin,x_in+1:x_fin+1]-rho_0[y_in:y_fin,x_in:x_fin]) - a_1*(p_x_0[y_in:y_fin,x_in+1:x_fin+1]*u[y_in:y_fin,x_in+1:x_fin+1]-p_x_0[y_in:y_fin,x_in:x_fin]*u[y_in:y_fin,x_in:x_fin]) - a_2*(p_x_0[y_in+1:y_fin+1,x_in:x_fin]*v[y_in+1:y_fin+1,x_in:x_fin]-p_x_0[y_in:y_fin,x_in:x_fin]*v[y_in:y_fin,x_in:x_fin]) - a_10*u[y_in:y_fin,x_in:x_fin] + a_5*(u[y_in:y_fin,x_in+1:x_fin+1]+u[y_in:y_fin,x_in-1:x_fin-1]) + a_6*(u[y_in+1:y_fin+1,x_in:x_fin]+u[y_in-1:y_fin-1,x_in:x_fin]) + a_9*(v[y_in+1:y_fin+1,x_in+1:x_fin+1]+v[y_in-1:y_fin-1,x_in-1:x_fin-1]-v[y_in-1:y_fin-1,x_in+1:x_fin+1]-v[y_in+1:y_fin+1,x_in-1:x_fin-1])
    p_y_pred = p_y_0[y_in:y_fin,x_in:x_fin] - a_4*(rho_0[y_in+1:y_fin+1,x_in:x_fin]-rho_0[y_in:y_fin,x_in:x_fin]) - a_2*(p_y_0[y_in+1:y_fin+1,x_in:x_fin]*v[y_in+1:y_fin+1,x_in:x_fin]-p_y_0[y_in:y_fin,x_in:x_fin]*v[y_in:y_fin,x_in:x_fin]) - a_1*(p_y_0[y_in:y_fin,x_in+1:x_fin+1]*u[y_in:y_fin,x_in+1:x_fin+1]-p_y_0[y_in:y_fin,x_in:x_fin]*u[y_in:y_fin,x_in:x_fin]) - a_11*v[y_in:y_fin,x_in:x_fin] + a_7*(v[y_in:y_fin,x_in+1:x_fin+1]+v[y_in:y_fin,x_in-1:x_fin-1]) + a_8*(v[y_in+1:y_fin+1,x_in:x_fin]+v[y_in-1:y_fin-1,x_in:x_fin]) + a_9*(u[y_in+1:y_fin+1,x_in+1:x_fin+1]+u[y_in-1:y_fin-1,x_in-1:x_fin-1]-u[y_in-1:y_fin-1,x_in+1:x_fin+1]-u[y_in+1:y_fin+1,x_in-1:x_fin-1])
    return(rho_pred, p_x_pred, p_y_pred)

def Partial_Corr(rho_0, rho_0_pred, p_x_0, p_x_0_pred, p_y_0, p_y_0_pred ,x_in, x_fin, y_in, y_fin):
    rho_corr = 0.5*(rho_0[y_in:y_fin,x_in:x_fin]+rho_0_pred[y_in:y_fin,x_in:x_fin] - a_1*(p_x_0_pred[y_in:y_fin,x_in:x_fin]-p_x_0_pred[y_in:y_fin,x_in-1:x_fin-1]) - a_2*(p_y_0_pred[y_in:y_fin,x_in:x_fin]-p_y_0_pred[y_in-1:y_fin-1,x_in:x_fin]))
    p_x_corr = 0.5*(p_x_0[y_in:y_fin,x_in:x_fin]+p_x_0_pred[y_in:y_fin,x_in:x_fin] - a_3*(rho_0_pred[y_in:y_fin,x_in:x_fin]-rho_0_pred[y_in:y_fin,x_in-1:x_fin-1]) - a_1*(p_x_0_pred[y_in:y_fin,x_in:x_fin]*u[y_in:y_fin,x_in:x_fin]-p_x_0_pred[y_in:y_fin,x_in-1:x_fin-1]*u[y_in:y_fin,x_in-1:x_fin-1]) - a_2*(p_x_0_pred[y_in:y_fin,x_in:x_fin]*v[y_in:y_fin,x_in:x_fin]-p_x_0_pred[y_in-1:y_fin-1,x_in:x_fin]*v[y_in-1:y_fin-1,x_in:x_fin]) - a_10*u[y_in:y_fin,x_in:x_fin] + a_5*(u[y_in:y_fin,x_in+1:x_fin+1]+u[y_in:y_fin,x_in-1:x_fin-1]) + a_6*(u[y_in+1:y_fin+1,x_in:x_fin]+u[y_in-1:y_fin-1,x_in:x_fin]) + a_9*(v[y_in+1:y_fin+1,x_in+1:x_fin+1]+v[y_in-1:y_fin-1,x_in-1:x_fin-1]-v[y_in-1:y_fin-1,x_in+1:x_fin+1]-v[y_in+1:y_fin+1,x_in-1:x_fin-1]))
    p_y_corr = 0.5*(p_y_0[y_in:y_fin,x_in:x_fin]+p_y_0_pred[y_in:y_fin,x_in:x_fin] - a_4*(rho_0_pred[y_in:y_fin,x_in:x_fin]-rho_0_pred[y_in-1:y_fin-1,x_in:x_fin]) - a_2*(p_y_0_pred[y_in:y_fin,x_in:x_fin]*v[y_in:y_fin,x_in:x_fin]-p_y_0_pred[y_in-1:y_fin-1,x_in:x_fin]*v[y_in-1:y_fin-1,x_in:x_fin]) - a_1*(p_y_0_pred[y_in:y_fin,x_in:x_fin]*u[y_in:y_fin,x_in:x_fin]-p_y_0_pred[y_in:y_fin,x_in-1:x_fin-1]*u[y_in:y_fin,x_in-1:x_fin-1]) - a_11*v[y_in:y_fin,x_in:x_fin] + a_7*(v[y_in:y_fin,x_in+1:x_fin+1]+v[y_in:y_fin,x_in-1:x_fin-1]) + a_8*(v[y_in+1:y_fin+1,x_in:x_fin]+v[y_in-1:y_fin-1,x_in:x_fin]) + a_9*(u[y_in+1:y_fin+1,x_in+1:x_fin+1]+u[y_in-1:y_fin-1,x_in-1:x_fin-1]-u[y_in-1:y_fin-1,x_in+1:x_fin+1]-u[y_in+1:y_fin+1,x_in-1:x_fin-1]))
    return(rho_corr, p_x_corr, p_y_corr)


x = np.linspace(0,L_x,n_x)
y = np.linspace(0,L_y,n_y)
xv, yv = np.meshgrid(x, y)

plt.ion()

fig, ax = plt.subplots()
d = ax.pcolormesh(xv[::n_cg,::n_cg], yv[::n_cg,::n_cg], rho[::n_cg,::n_cg])
q = ax.quiver(xv[::n_cg,::n_cg], yv[::n_cg,::n_cg], u[::n_cg,::n_cg], v[::n_cg,::n_cg], color='white')
fig.colorbar(d, ax=ax)
square = patches.Rectangle((n_l_f*dx, n_b_f*dy), (n_r_f-n_l_f+1)*dx, (n_t_f-n_b_f+1)*dy, facecolor='grey')
ax.add_patch(square)

Time = 0

for n in range(0, n_t):
    
    
    #bulk predictor
    pred_rho[1:n_y-1,1:n_l_f-1], pred_p_x[1:n_y-1,1:n_l_f-1], pred_p_y[1:n_y-1,1:n_l_f-1] = Partial_Pred(rho, p_x, p_y, 1, n_l_f-1, 1, n_y-1)
    pred_rho[1:n_y-1,n_r_f+2:n_x-1], pred_p_x[1:n_y-1,n_r_f+2:n_x-1], pred_p_y[1:n_y-1,n_r_f+2:n_x-1] = Partial_Pred(rho, p_x, p_y, n_r_f+2, n_x-1, 1, n_y-1)
    pred_rho[1:n_b_f-1,n_l_f-1:n_r_f+2], pred_p_x[1:n_b_f-1,n_l_f-1:n_r_f+2], pred_p_y[1:n_b_f-1,n_l_f-1:n_r_f+2] = Partial_Pred(rho, p_x, p_y, n_l_f-1, n_r_f+2, 1, n_b_f-1)
    pred_rho[n_t_f+1:n_y-1,n_l_f-1:n_r_f+2], pred_p_x[n_t_f+1:n_y-1,n_l_f-1:n_r_f+2], pred_p_y[n_t_f+1:n_y-1,n_l_f-1:n_r_f+2] = Partial_Pred(rho, p_x, p_y, n_l_f-1, n_r_f+2, n_t_f+1, n_y-1)

        #boundary predictor
    #outer boundary
    pred_rho[n_y-1,1:n_x-1] = rho[n_y-1,1:n_x-1] - 0.5*M*a_1*(rho[n_y-1,2:n_x]-rho[n_y-1,0:n_x-2]) + 0.5*a_2*(-p_y[n_y-3,1:n_x-1]+4*p_y[n_y-2,1:n_x-1]-3*p_y[n_y-1,1:n_x-1])
    pred_rho[0,1:n_x-1] = rho[0,1:n_x-1] - 0.5*M*a_1*(rho[0,2:n_x]-rho[0,0:n_x-2]) - 0.5*a_2*(-p_y[2,1:n_x-1]+4*p_y[1,1:n_x-1]-3*p_y[0,1:n_x-1]) 
    pred_p_x[n_y-1,0:n_x] = rho[n_y-1,0:n_x] * M
    pred_p_x[0,0:n_x] = rho[0,0:n_x] * M
    pred_rho[1:n_y-1,n_x-1] = pred_rho[1:n_y-1,n_x-2] 
    pred_p_x[1:n_y-1,0] = rho[1:n_y-1,0] * M
    pred_p_x[1:n_y-1,n_x-1] = pred_p_x[1:n_y-1,n_x-2]
    pred_p_y[1:n_y-1,n_x-1] = pred_p_y[1:n_y-1,n_x-2]
    #square boundary
    pred_rho[n_b_f:n_t_f+1,n_l_f-1] = (4*rho[n_b_f:n_t_f+1,n_l_f-2]-rho[n_b_f:n_t_f+1,n_l_f-3])/3 + 8/9*a_12*(-5*u[n_b_f:n_t_f+1,n_l_f-2]+4*u[n_b_f:n_t_f+1,n_l_f-3]-u[n_b_f:n_t_f+1,n_l_f-4]) - a_13/18*(-(v[n_b_f+1:n_t_f+2,n_l_f-3]-v[n_b_f-1:n_t_f,n_l_f-3])+4*(v[n_b_f+1:n_t_f+2,n_l_f-2]-v[n_b_f-1:n_t_f,n_l_f-2]) - 3*(v[n_b_f+1:n_t_f+2,n_l_f-1]-v[n_b_f-1:n_t_f,n_l_f-1]))
    pred_rho[n_b_f:n_t_f+1,n_r_f+1] = (4*rho[n_b_f:n_t_f+1,n_r_f+2]-rho[n_b_f:n_t_f+1,n_r_f+3])/3 - 8/9*a_12*(-5*u[n_b_f:n_t_f+1,n_r_f+2]+4*u[n_b_f:n_t_f+1,n_r_f+3]-u[n_b_f:n_t_f+1,n_r_f+4]) - a_13/18*(-(v[n_b_f+1:n_t_f+2,n_r_f+3]-v[n_b_f-1:n_t_f,n_r_f+3])+4*(v[n_b_f+1:n_t_f+2,n_r_f+2]-v[n_b_f-1:n_t_f,n_r_f+2]) - 3*(v[n_b_f+1:n_t_f+2,n_r_f+1]-v[n_b_f-1:n_t_f,n_r_f+1]))
    pred_rho[n_t_f+1,n_l_f:n_r_f+1] = (4*rho[n_t_f+2,n_l_f:n_r_f+1]-rho[n_t_f+3,n_l_f:n_r_f+1])/3 - 8/9*a_13*(-5*v[n_t_f+2,n_l_f:n_r_f+1]+4*v[n_t_f+3,n_l_f:n_r_f+1]-v[n_t_f+4,n_l_f:n_r_f+1]) - a_12/18*(-(u[n_t_f+3,n_l_f+1:n_r_f+2]-u[n_t_f+3,n_l_f-1:n_r_f])+4*(u[n_t_f+2,n_l_f+1:n_r_f+2]-u[n_t_f+2,n_l_f-1:n_r_f]) - 3*(u[n_t_f+1,n_l_f+1:n_r_f+2]-u[n_t_f+1,n_l_f-1:n_r_f]))
    pred_rho[n_b_f-1,n_l_f:n_r_f+1] = (4*rho[n_b_f-2,n_l_f:n_r_f+1]-rho[n_b_f-3,n_l_f:n_r_f+1])/3 + 8/9*a_13*(-5*v[n_b_f-2,n_l_f:n_r_f+1]+4*v[n_b_f-3,n_l_f:n_r_f+1]-v[n_b_f-4,n_l_f:n_r_f+1]) - a_12/18*(-(u[n_b_f-3,n_l_f+1:n_r_f+2]-u[n_b_f-3,n_l_f-1:n_r_f])+4*(u[n_b_f-2,n_l_f+1:n_r_f+2]-u[n_b_f-2,n_l_f-1:n_r_f]) - 3*(u[n_b_f-1,n_l_f+1:n_r_f+2]-u[n_b_f-1,n_l_f-1:n_r_f]))
    pred_rho[n_b_f-1,n_l_f-1] = 0.5*(pred_rho[n_b_f-1,n_l_f]+pred_rho[n_b_f,n_l_f-1])
    pred_rho[n_t_f+1,n_l_f-1] = 0.5*(pred_rho[n_t_f+1,n_l_f]+pred_rho[n_t_f,n_l_f-1])
    pred_rho[n_t_f+1,n_r_f+1] = 0.5*(pred_rho[n_t_f+1,n_r_f]+pred_rho[n_t_f,n_r_f+1])
    pred_rho[n_b_f-1,n_r_f+1] = 0.5*(pred_rho[n_b_f-1,n_r_f]+pred_rho[n_b_f,n_r_f+1])


    u = pred_p_x/pred_rho
    v = pred_p_y/pred_rho


    #bulk corrector
    next_rho[1:n_y-1,1:n_l_f-1], p_x[1:n_y-1,1:n_l_f-1], p_y[1:n_y-1,1:n_l_f-1] = Partial_Corr(rho, pred_rho, p_x, pred_p_x, p_y, pred_p_y, 1, n_l_f-1, 1, n_y-1)
    next_rho[1:n_y-1,n_r_f+2:n_x-1], p_x[1:n_y-1,n_r_f+2:n_x-1], p_y[1:n_y-1,n_r_f+2:n_x-1] = Partial_Corr(rho, pred_rho, p_x, pred_p_x, p_y, pred_p_y, n_r_f+2, n_x-1, 1, n_y-1)
    next_rho[1:n_b_f-1,n_l_f-1:n_r_f+2], p_x[1:n_b_f-1,n_l_f-1:n_r_f+2], p_y[1:n_b_f-1,n_l_f-1:n_r_f+2] = Partial_Corr(rho, pred_rho, p_x, pred_p_x, p_y, pred_p_y, n_l_f-1, n_r_f+2, 1, n_b_f-1)
    next_rho[n_t_f+1:n_y-1,n_l_f-1:n_r_f+2], p_x[n_t_f+1:n_y-1,n_l_f-1:n_r_f+2], p_y[n_t_f+1:n_y-1,n_l_f-1:n_r_f+2] = Partial_Corr(rho, pred_rho, p_x, pred_p_x, p_y, pred_p_y, n_l_f-1, n_r_f+2, n_t_f+1, n_y-1)


        #boundary corrector
    #outer boundary
    next_rho[n_y-1,1:n_x-1] = 0.5*(rho[n_y-1,1:n_x-1]+pred_rho[n_y-1,1:n_x-1] - 0.5*M*a_1*(pred_rho[n_y-1,2:n_x]-pred_rho[n_y-1,0:n_x-2]) + 0.5*a_2*(-pred_p_y[n_y-3,1:n_x-1]+4*pred_p_y[n_y-2,1:n_x-1]-3*pred_p_y[n_y-1,1:n_x-1]))
    next_rho[0,1:n_x-1] = 0.5*(rho[0,1:n_x-1]+pred_rho[0,1:n_x-1] - 0.5*M*a_1*(pred_rho[0,2:n_x]-pred_rho[0,0:n_x-2]) - 0.5*a_2*(-pred_p_y[2,1:n_x-1]+4*pred_p_y[1,1:n_x-1]-3*pred_p_y[0,1:n_x-1]))
    p_x[n_y-1,0:n_x] = pred_rho[n_y-1,0:n_x] * M
    p_x[0,0:n_x] = pred_rho[0,0:n_x] * M
    next_rho[1:n_y-1,n_x-1] = next_rho[1:n_y-1,n_x-2]
    p_x[1:n_y-1,0] = pred_rho[1:n_y-1,0] * M
    p_x[1:n_y-1,n_x-1] = p_x[1:n_y-1,n_x-2]
    p_y[1:n_y-1,n_x-1] = p_y[1:n_y-1,n_x-2]
    #square boundary
    next_rho[n_b_f:n_t_f+1,n_l_f-1] = (4*pred_rho[n_b_f:n_t_f+1,n_l_f-2]-pred_rho[n_b_f:n_t_f+1,n_l_f-3])/3 + 8/9*a_12*(-5*u[n_b_f:n_t_f+1,n_l_f-2]+4*u[n_b_f:n_t_f+1,n_l_f-3]-u[n_b_f:n_t_f+1,n_l_f-4]) - a_13/18*(-(v[n_b_f+1:n_t_f+2,n_l_f-3]-v[n_b_f-1:n_t_f,n_l_f-3])+4*(v[n_b_f+1:n_t_f+2,n_l_f-2]-v[n_b_f-1:n_t_f,n_l_f-2]) - 3*(v[n_b_f+1:n_t_f+2,n_l_f-1]-v[n_b_f-1:n_t_f,n_l_f-1]))
    next_rho[n_b_f:n_t_f+1,n_r_f+1] = (4*pred_rho[n_b_f:n_t_f+1,n_r_f+2]-pred_rho[n_b_f:n_t_f+1,n_r_f+3])/3 - 8/9*a_12*(-5*u[n_b_f:n_t_f+1,n_r_f+2]+4*u[n_b_f:n_t_f+1,n_r_f+3]-u[n_b_f:n_t_f+1,n_r_f+4]) - a_13/18*(-(v[n_b_f+1:n_t_f+2,n_r_f+3]-v[n_b_f-1:n_t_f,n_r_f+3])+4*(v[n_b_f+1:n_t_f+2,n_r_f+2]-v[n_b_f-1:n_t_f,n_r_f+2]) - 3*(v[n_b_f+1:n_t_f+2,n_r_f+1]-v[n_b_f-1:n_t_f,n_r_f+1]))
    next_rho[n_t_f+1,n_l_f:n_r_f+1] = (4*pred_rho[n_t_f+2,n_l_f:n_r_f+1]-pred_rho[n_t_f+3,n_l_f:n_r_f+1])/3 - 8/9*a_13*(-5*v[n_t_f+2,n_l_f:n_r_f+1]+4*v[n_t_f+3,n_l_f:n_r_f+1]-v[n_t_f+4,n_l_f:n_r_f+1]) - a_12/18*(-(u[n_t_f+3,n_l_f+1:n_r_f+2]-u[n_t_f+3,n_l_f-1:n_r_f])+4*(u[n_t_f+2,n_l_f+1:n_r_f+2]-u[n_t_f+2,n_l_f-1:n_r_f]) - 3*(u[n_t_f+1,n_l_f+1:n_r_f+2]-u[n_t_f+1,n_l_f-1:n_r_f]))
    next_rho[n_b_f-1,n_l_f:n_r_f+1] = (4*pred_rho[n_b_f-2,n_l_f:n_r_f+1]-pred_rho[n_b_f-3,n_l_f:n_r_f+1])/3 + 8/9*a_13*(-5*v[n_b_f-2,n_l_f:n_r_f+1]+4*v[n_b_f-3,n_l_f:n_r_f+1]-v[n_b_f-4,n_l_f:n_r_f+1]) - a_12/18*(-(u[n_b_f-3,n_l_f+1:n_r_f+2]-u[n_b_f-3,n_l_f-1:n_r_f])+4*(u[n_b_f-2,n_l_f+1:n_r_f+2]-u[n_b_f-2,n_l_f-1:n_r_f]) - 3*(u[n_b_f-1,n_l_f+1:n_r_f+2]-u[n_b_f-1,n_l_f-1:n_r_f]))
    next_rho[n_b_f-1,n_l_f-1] = 0.5*(next_rho[n_b_f-1,n_l_f]+next_rho[n_b_f,n_l_f-1])
    next_rho[n_t_f+1,n_l_f-1] = 0.5*(next_rho[n_t_f+1,n_l_f]+next_rho[n_t_f,n_l_f-1])
    next_rho[n_t_f+1,n_r_f+1] = 0.5*(next_rho[n_t_f+1,n_r_f]+next_rho[n_t_f,n_r_f+1])
    next_rho[n_b_f-1,n_r_f+1] = 0.5*(next_rho[n_b_f-1,n_r_f]+next_rho[n_b_f,n_r_f+1])


    rho = next_rho
    u = p_x/rho
    v = p_y/rho

    if ((n+1)/n_t*N).is_integer():
        d.set_array(rho[::n_cg,::n_cg].ravel())
        d.set_clim(rho.min(), rho.max())
        q.set_UVC(u[::n_cg,::n_cg], v[::n_cg,::n_cg])
        Time = T*(n+1)/n_t
        ax.set_title(f"T = {Time}")
        fig.canvas.draw_idle()
        plt.pause(0.01)


   


plt.ioff()
plt.show()