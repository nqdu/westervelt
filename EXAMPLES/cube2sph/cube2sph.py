import numpy as np
import sys 
import yaml

def xyz2sph(x,y,z):
    r = np.sqrt(x**2 + y**2 + z**2)
    r1 = np.hypot(x,y)
    lon = np.rad2deg(np.arctan2(y,x))
    lat = np.rad2deg(np.arctan2(z,r1))

    return lon,lat,r

def cube2sph(xi,eta,gama,R):
    from numpy import tan,sqrt
    r = sqrt(1 + tan(xi/R)**2 +tan(eta/R)**2)
   
    z = (R + gama) / r
    x = -z * tan(eta / R)
    y = z * tan(xi / R)

    return x,y,z

def get_rotmatrix(theta,phi,G):
    from numpy import cos,sin,pi
    theta *= pi / 180.; phi *= pi / 180.; G *= pi / 180.
    A = np.zeros((3,3))

    #// compute matrix
    A[0,0] = -sin(G)*sin(phi) + cos(G)*cos(phi)*cos(theta)
    A[0,1] = -sin(G)*cos(phi)*cos(theta) - sin(phi)*cos(G)
    A[0,2] = sin(theta)*cos(phi)
    A[1,0] = sin(G)*cos(phi) + sin(phi)*cos(G)*cos(theta)
    A[1,1] = -sin(G)*sin(phi)*cos(theta) + cos(G)*cos(phi)
    A[1,2] = sin(phi)*sin(theta)
    A[2,0] = -sin(theta)*cos(G)
    A[2,1] = sin(G)*sin(theta)
    A[2,2] = cos(theta)

    return A


def gcdist(lon1, lat1, lon2, lat2,R):
    # input is radians
    
    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    # Radius of Earth in kilometers (mean radius)
    return c * R

def central_colat(cparam):
    """Geocentric colatitude (degrees) of the chunk centre: central_lat is
    geodetic, converted with cube2sph.surface_flattening exactly as xcube2sph
    does (lat2geocentric_colat in src/cube2sph/utils.cpp)."""
    f = float(cparam.get("surface_flattening", 1.0 / 298.257))
    lat = np.deg2rad(float(cparam["central_lat"]))
    return 90.0 - np.rad2deg(np.arctan((1.0 - f) ** 2 * np.tan(lat)))


def main():

    # read input parameters for cube2sph
    cparam = yaml.safe_load(open("DATA/config.yaml"))['cube2sph']
    colat = central_colat(cparam)
    az = float(cparam['central_lon'])
    R = float(cparam['radius'])
    rotagl = float(cparam['rot_angle'])

    # read mesh info
    mparam = yaml.safe_load(open("DATA/mesh.yaml"))['grid']['bounds']
    ximin = float(mparam['x_min'])
    ximax = float(mparam['x_max'])
    eta = 0.
    depmin = float(mparam['z_min'])
    depmax = 0
    print("ximin,ximax,eta,depmin,depmax,R = ",ximin,ximax,eta,depmin,depmax,R)

    nx = 256
    nz = 256
    xi = np.linspace(ximin,ximax,nx)
    eta = np.linspace(eta,eta,nx)
    gamma = np.linspace(depmin,depmax,nz)

    d = np.zeros((3,nx*nz))
    for i in range(nx):
        for j in range(nz):
            d[:,i*nz+j] = cube2sph(xi[i],eta[i],gamma[j],R)

    A = get_rotmatrix(colat,az,rotagl)
    d = A @ d

    # compute lon,lat
    lon,lat,r = xyz2sph(d[0,:],d[1,:],d[2,:])
    # d[0,:] = lon 
    # d[1,:] = lat

    # comptue great circle distance
    lon0,lat0,r0 = lon[0],lat[0],r[0]
    dists = gcdist(np.deg2rad(lon0),np.deg2rad(lat0),np.deg2rad(lon),np.deg2rad(lat),R)
    degs = np.rad2deg(dists/R)
    depth = R - r


    f = open("profile.txt","w")
    for i in range(nx):
        for j in range(nz):
            f.write("%f %f %f\n" %(d[0,j + i * nz],d[1,j + i * nz],d[2,j + i * nz]))
    f.close()

    f = open("profile1.txt","w")
    for i in range(nx):
        for j in range(nz):
            f.write("%f %f\n" %(depth[j + i * nz],degs[j + i * nz]))


if __name__ == "__main__": 
    main()