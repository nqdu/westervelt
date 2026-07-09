import numpy as np 
import matplotlib.pyplot as plt 

xmin = -70.4; ymin = xmin
xmax = 70.4; ymax = xmax
zmin = -134.4
nx = 100; ny = 100

# interface top
x = np.linspace(xmin,xmax,nx)
y = np.linspace(ymin,ymax,ny)
z = np.ones((ny,nx)) * 6.4
f= open("./interface_top.dat","w")
for i in range(len(y)):
    for j in range(len(x)):
        f.write("%f %f %f\n"%(x[j],y[i],z[i,j]))
f.close()

# interface moho
z = -40.0 * np.ones((ny,nx))
f= open("./interface_moho.dat","w")
for i in range(len(y)):
    for j in range(len(x)):
        f.write("%f %f %f\n"%(x[j],y[i],z[i,j]))
f.close()

# # set velocity
# f = open("../tomo_files/tomo_1layer_bench.xyz","w")
# z = np.linspace(zmin,np.max(y),100)
# for i in range(100):
#     for j in range(100):
#         f.write("%f %f %f %f %f\n"%(x[i], z[j], 2.6, 5.8, 3.128)) # x,z,rho,vp vs
# f.close()

# z = np.linspace(zmin,np.max(y),100)
# nx = len(x); nz = len(z)
# vp = np.zeros((nz,nx))
# vs = np.zeros((nz,nx))
# rho = np.zeros((nz,nx))
# for i in range(nz):
#     for j in range(nx):
#         vs[i,j] = 3.0 + 0.5 * np.exp(-np.hypot(x[j],z[i]+64)**2 / 100)
#         vp[i,j] = vs[i,j] * 1.732
#         rho[i,j] = 2.0 + 0.5 * np.exp(-np.hypot(x[j],z[i]+64)**2 / 100) 

# plt.contourf(x,z,vp)
# plt.show()

# f = open("../tomo_files/tomo_1layer_topo.hetero.xyz","w")
# for i in range(nz):
#     for j in range(nx):
#         f.write(f"{x[j]} {z[i]} {rho[i,j]} {vp[i,j]} {vs[i,j]} \n") # x,z,rho,vp vs
# f.close()
