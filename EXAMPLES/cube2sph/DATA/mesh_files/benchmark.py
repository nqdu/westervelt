import numpy as np 
import matplotlib.pyplot as plt 

xmin = -200; ymin = xmin
xmax = 200; ymax = xmax
zmin = -400
nx = 2; ny = 2; nz = 2

# interface top
x = np.linspace(xmin,xmax,nx)
y = np.linspace(ymin,ymax,ny)
top_z = np.ones((ny,nx)) * 0.0
f= open("./interface_top.dat","w")
f.write("%f %f %f %f\n"%(xmin,xmax,ymin,ymax))
f.write("%d %d\n"%(nx,ny))
for i in range(len(y)):
    for j in range(len(x)):
        f.write("%f\n"%(top_z[i,j]))
f.close()

# ocean bottom
top_z = np.ones((ny,nx)) * -200
f= open("./interface_cmb.dat","w")
f.write("%f %f %f %f\n"%(xmin,xmax,ymin,ymax))
f.write("%d %d\n"%(nx,ny))
for i in range(len(y)):
    for j in range(len(x)):
        # top_z[i,j] = -50 + 10 * np.exp(-(x[j]**2 + y[i]**2) / 100)
        f.write("%f\n"%(top_z[i,j]))
f.close()


# set velocity
f = open("../tomo_files/tomo_1layer_bench.xyz","w")
z = np.linspace(zmin,0.0,nz)
zmax = z.max()
f.write("%f %f %f %f %f %f\n" %(xmin,xmax,ymin,ymax,zmin,zmax))
f.write("%d %d %d\n" %(nx,ny,nz))
# model type defile:  model_type has_viscoelastic
# 0: acoustic model:  x y z rho vp
# 1: iso model: x y z rho vp vs 
# 2 VTI aniso model: x y z rho vpv vph vsv vsh eta  
# 3 TTI aniso model: x y z rho vpv vph vsv vsh eta Gs Gc
# 4 full anisotropic model x y z rho c11-c66(21)
f.write("1 0 \n") # 
for iz in range(nz):
    for iy in range(ny):
        for ix in range(nx):
            f.write("%f %f %f %f %f %f\n" %(x[ix],y[iy],z[iz],5.7721,13.6601,7.2817))
f.close()


f = open("../tomo_files/tomo_1layer_outer_core.xyz","w")
z = np.linspace(zmin,0.0,nz)
zmax = z.max()
f.write("%f %f %f %f %f %f\n" %(xmin,xmax,ymin,ymax,zmin,zmax))
f.write("%d %d %d\n" %(nx,ny,nz))
# model type defile:  model_type has_viscoelastic
# 0: acoustic model:  x y z rho vp
# 1: iso model: x y z rho vp vs 
# 2 full anisotropic model x y z rho c11-c66(21)
f.write("0 0 \n") # 
for iz in range(nz):
    for iy in range(ny):
        for ix in range(nx):
            f.write("%f %f %f %f %f\n" %(x[ix],y[iy],z[iz],9.9145,8.0000))
f.close()
