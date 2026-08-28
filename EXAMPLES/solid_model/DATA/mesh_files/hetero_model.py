import os
import numpy as np 
import matplotlib.pyplot as plt 

xmin = -50; ymin = xmin
xmax = 50; ymax = xmax
zmin = -100
nx = 61; ny = 61; nz = 61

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



# set velocity
# this example reads its material inline from config.yaml, so
# ../tomo_files/ is not shipped; recreate it for the file below
os.makedirs("../tomo_files", exist_ok=True)

f = open("../tomo_files/tomo_1layer_hetero.xyz","w")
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
            d = -(x[ix]**2 + y[iy]**2 + (z[iz] + 50)**2) / 200
            d = np.exp(d)
            rho = 1.5 + 0.2 * d
            vp = 3.5 + 0.3 * d
            vs = 2.5 + 0.3 * d
            f.write("%f %f %f %f %f %f\n" %(x[ix],y[iy],z[iz],rho,vp,vs))
f.close()
