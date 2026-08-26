from wsem import fk
import numpy as np
import h5py 
import matplotlib.pyplot as plt

# load stations
stations = np.loadtxt("./DATA/receivers.in",skiprows=1,dtype=str)
nsta = stations.shape[0]
names = [f"{stations[i,0]}.{stations[i,1]}" for i in range(nsta)]
x,y,z = np.float64(stations[:,2]),np.float64(stations[:,3]),np.float64(stations[:,4])
norm = np.zeros((nsta,3))
norm[:,-1] = 1.

# load seismograms 
fio = h5py.File("OUTPUT_FILES/seismograms_el.h5","r")
ista = 1
data_ref = fio[names[ista] + ".BHZ.semd"][:,0]
nt = fio.attrs['header/npts'][0]
dt = fio.attrs['header/delta'][0]
print(nt,dt)
# exit(1)
fio.close()

# read model and param 
model, param = fk.read_fk_model("./DATA/FKMODEL")
rho,vp,vs,h,ztop,z_ref = model['rho'],model['vp'],model['vs'],model['h'],model['ztop'],model['z_ref']

# run fk
is_el = np.zeros(nsta,dtype=bool)
is_el[1] = True
print(is_el)
out = fk.fk(x,y,z,norm,rho,vp,vs,h,is_el,**param,
            z_ref=z_ref,nstep=nt,dt=dt)

displ = out['displ'][:]
print(out.keys())
print(displ.shape)

#data_org = np.loadtxt(f"OUTPUT_FILES/{stations[ista,1]}.{stations[ista,0]}.Z.fkd")

# plot
t = np.arange(nt)*dt
plt.figure(figsize=(8,4))
plt.plot(t,data_ref,label="wsem")
plt.plot(t,displ[:,ista,2],label="fk",ls='--')
diff = data_ref - displ[:,ista,2]
#lt.plot(t,diff*10,label="diffx10")
#plt.plot(t,data_org[:,1],label="fkd")
plt.legend()
plt.savefig("benchmark.png",dpi=300)