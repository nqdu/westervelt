import numpy as np 
import matplotlib.pyplot as plt 

data = np.fromfile("OUTPUT_FILES/TA.A43.BHZ.semd",dtype='f4')
nt = data.shape[0] // 2 
data = data.reshape((nt,2))

plt.plot(data[:,0],data[:,1])
plt.savefig("seismo.jpg")