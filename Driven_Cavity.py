import numpy as np
import matplotlib.pyplot as plt
import sys

#Box with a sliding top

L_x = 0.5         #x length
L_y = 0.5         #y length
T = 100           #Total time
n_x = 50          #number of grid points
n_y = 50
n_t = 1000000     #number of time steps
dx = L_x/n_x     
dy = L_y/n_y
dt = T/n_t
M = 1             #Mach number
Re = 100          #Reynolds number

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



for n in range(0, n_t):
    u = p_x/rho
    v = p_y/rho
    
    #bulk predictor
    pred_rho[1:n_y-1,1:n_x-1] = rho[1:n_y-1,1:n_x-1] - a_1*(p_x[1:n_y-1,2:n_x]-p_x[1:n_y-1,1:n_x-1]) - a_2*(p_y[2:n_y,1:n_x-1]-p_y[1:n_y-1,1:n_x-1])
    pred_p_x[1:n_y-1,1:n_x-1] = p_x[1:n_y-1,1:n_x-1] - a_3*(rho[1:n_y-1,2:n_x]-rho[1:n_y-1,1:n_x-1]) - a_1*(p_x[1:n_y-1,2:n_x]*u[1:n_y-1,2:n_x]-p_x[1:n_y-1,1:n_x-1]*u[1:n_y-1,1:n_x-1]) - a_2*(p_x[2:n_y,1:n_x-1]*v[2:n_y,1:n_x-1]-p_x[1:n_y-1,1:n_x-1]*v[1:n_y-1,1:n_x-1]) - a_10*u[1:n_y-1,1:n_x-1] + a_5*(u[1:n_y-1,2:n_x]+u[1:n_y-1,0:n_x-2]) + a_6*(u[2:n_y,1:n_x-1]+u[0:n_y-2,1:n_x-1]) + a_9*(v[2:n_y,2:n_x]+v[0:n_y-2,0:n_x-2]-v[0:n_y-2,2:n_x]-v[2:n_y,0:n_x-2])
    pred_p_y[1:n_y-1,1:n_x-1] = p_y[1:n_y-1,1:n_x-1] - a_4*(rho[2:n_y,1:n_x-1]-rho[1:n_y-1,1:n_x-1]) - a_2*(p_y[2:n_y,1:n_x-1]*v[2:n_y,1:n_x-1]-p_y[1:n_y-1,1:n_x-1]*v[1:n_y-1,1:n_x-1]) - a_1*(p_y[1:n_y-1,2:n_x]*u[1:n_y-1,2:n_x]-p_y[1:n_y-1,1:n_x-1]*u[1:n_y-1,1:n_x-1]) - a_11*v[1:n_y-1,1:n_x-1] + a_7*(v[1:n_y-1,2:n_x]+v[1:n_y-1,0:n_x-2]) + a_8*(v[2:n_y,1:n_x-1]+v[0:n_y-2,1:n_x-1]) + a_9*(u[2:n_y,2:n_x]+u[0:n_y-2,0:n_x-2]-u[0:n_y-2,2:n_x]-u[2:n_y,0:n_x-2])
    
    #boundary predictor
    pred_rho[0:n_y-1,0] = rho[0:n_y-1,0] - 0.5*a_1*(-p_x[0:n_y-1,2]+4*p_x[0:n_y-1,1]-3*p_x[0:n_y-1,0])
    pred_rho[0:n_y,n_x-1] = rho[0:n_y,n_x-1] + 0.5*a_1*(-p_x[0:n_y,n_x-3]+4*p_x[0:n_y,n_x-2]-3*p_x[0:n_y,n_x-1])
    pred_rho[0,1:n_x-1] = rho[0,1:n_x-1] - 0.5*a_2*(-p_y[2,1:n_x-1]+4*p_y[1,1:n_x-1]-3*p_y[0,1:n_x-1])
    pred_rho[n_y-1,1:n_x-1] = rho[n_y-1,1:n_x-1] - 0.5*M*a_1*(rho[n_y-1,2:n_x]-rho[n_y-1,0:n_x-2]) + 0.5*a_2*(-p_y[n_y-3,1:n_x-1]+4*p_y[n_y-2,1:n_x-1]-3*p_y[n_y-1,1:n_x-1])
    pred_p_x[n_y-1,0:n_x] = rho[n_y-1,0:n_x] * M

    u = pred_p_x/pred_rho
    v = pred_p_y/pred_rho

    #bulk corrector
    p_x[1:n_y-1,1:n_x-1] = 0.5*(p_x[1:n_y-1,1:n_x-1]+pred_p_x[1:n_y-1,1:n_x-1] - a_3*(pred_rho[1:n_y-1,1:n_x-1]-pred_rho[1:n_y-1,0:n_x-2]) - a_1*(pred_p_x[1:n_y-1,1:n_x-1]*u[1:n_y-1,1:n_x-1]-pred_p_x[1:n_y-1,0:n_x-2]*u[1:n_y-1,0:n_x-2]) - a_2*(pred_p_x[1:n_y-1,1:n_x-1]*v[1:n_y-1,1:n_x-1]-pred_p_x[0:n_y-2,1:n_x-1]*v[0:n_y-2,1:n_x-1]) - a_10*u[1:n_y-1,1:n_x-1] + a_5*(u[1:n_y-1,2:n_x]+u[1:n_y-1,0:n_x-2]) + a_6*(u[2:n_y,1:n_x-1]+u[0:n_y-2,1:n_x-1]) + a_9*(v[2:n_y,2:n_x]+v[0:n_y-2,0:n_x-2]-v[0:n_y-2,2:n_x]-v[2:n_y,0:n_x-2]))
    p_y[1:n_y-1,1:n_x-1] = 0.5*(p_y[1:n_y-1,1:n_x-1]+pred_p_y[1:n_y-1,1:n_x-1] - a_4*(pred_rho[1:n_y-1,1:n_x-1]-pred_rho[0:n_y-2,1:n_x-1]) - a_1*(pred_p_y[1:n_y-1,1:n_x-1]*u[1:n_y-1,1:n_x-1]-pred_p_y[1:n_y-1,0:n_x-2]*u[1:n_y-1,0:n_x-2]) - a_2*(pred_p_y[1:n_y-1,1:n_x-1]*v[1:n_y-1,1:n_x-1]-pred_p_y[0:n_y-2,1:n_x-1]*v[0:n_y-2,1:n_x-1]) - a_11*v[1:n_y-1,1:n_x-1] + a_7*(v[1:n_y-1,2:n_x]+v[1:n_y-1,0:n_x-2]) + a_8*(v[2:n_y,1:n_x-1]+v[0:n_y-2,1:n_x-1]) + a_9*(u[2:n_y,2:n_x]+u[0:n_y-2,0:n_x-2]-u[0:n_y-2,2:n_x]-u[2:n_y,0:n_x-2]))
    rho[1:n_y-1,1:n_x-1] = 0.5*(rho[1:n_y-1,1:n_x-1]+pred_rho[1:n_y-1,1:n_x-1] - a_1*(pred_p_x[1:n_y-1,1:n_x-1]-pred_p_x[1:n_y-1,0:n_x-2]) - a_2*(pred_p_y[1:n_y-1,1:n_x-1]-pred_p_y[0:n_y-2,1:n_x-1]))

    #boundary corrector
    rho[0:n_y-1,0] = 0.5*(rho[0:n_y-1,0]+pred_rho[0:n_y-1,0] - 0.5*a_1*(-pred_p_x[0:n_y-1,2]+4*pred_p_x[0:n_y-1,1]-3*pred_p_x[0:n_y-1,0]))
    rho[0:n_y,n_x-1] = 0.5*(rho[0:n_y,n_x-1]+pred_rho[0:n_y,n_x-1] + 0.5*a_1*(-pred_p_x[0:n_y,n_x-3]+4*pred_p_x[0:n_y,n_x-2]-3*pred_p_x[0:n_y,n_x-1]))
    rho[0,1:n_x-1] = 0.5*(rho[0,1:n_x-1]+pred_rho[0,1:n_x-1] - 0.5*a_2*(-pred_p_y[2,1:n_x-1]+4*pred_p_y[1,1:n_x-1]-3*pred_p_y[0,1:n_x-1]))
    rho[n_y-1,1:n_x-1] = 0.5*(rho[n_y-1,1:n_x-1]+pred_rho[n_y-1,1:n_x-1] - 0.5*M*a_1*(pred_rho[n_y-1,2:n_x]-pred_rho[n_y-1,0:n_x-2]) + 0.5*a_2*(-pred_p_y[n_y-3,1:n_x-1]+4*pred_p_y[n_y-2,1:n_x-1]-3*pred_p_y[n_y-1,1:n_x-1]))
    p_x[n_y-1,0:n_x] = pred_rho[n_y-1,0:n_x] * M

    if (n/n_t*100).is_integer():
        print(n/n_t*100, '%')

u = p_x/rho
v = p_y/rho



x = np.linspace(0,L_x,n_x)
y = np.linspace(0,L_y,n_y)
xv, yv = np.meshgrid(x, y)

fig, ax = plt.subplots()
q = ax.quiver(xv, yv, u, v)


plt.show()