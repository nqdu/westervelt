import numpy as np
import subprocess
import h5py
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

def transform(xi, eta, gamma, R, colat, az, rotagl):
    """
    Transform cube coordinates to spherical coordinates and apply rotation.
    
    Parameters:
    xi : array-like
        The xi coordinates in the cube, 1d view 
    eta : array-like
        The eta coordinates in the cube, 1d view
    gamma : array-like
        The gamma coordinates in the cube, 1d view
    R : float
        The radius of the sphere
    colat : float
        Geocentric colatitude of the chunk centre, in degrees (see central_colat)
    az : float
        The central longitude for rotation
    rotagl : float
        The rotation angle for rotation 
    """

    n = len(xi)
    d = np.zeros((3,n))
    for i in range(n):
        d[:,i] = cube2sph(xi[i], eta[i], gamma[i], R)

    # Apply rotation
    A = get_rotmatrix(colat, az, rotagl)
    d_rotated = A @ d

    return d_rotated

    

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
    mesh_yaml = yaml.safe_load(open("DATA/mesh.yaml"))
    mparam = mesh_yaml['grid']['bounds']
    ximin = float(mparam['x_min'])
    ximax = float(mparam['x_max'])
    eta = 0.
    depmin = float(mparam['z_min'])
    depmax = 0
    print("ximin,ximax,eta,depmin,depmax,R = ",ximin,ximax,eta,depmin,depmax,R)

    # mesh discretization, used below to locate the PML box
    nx_elem = int(mesh_yaml['grid']['elements']['nx'])
    nz_elem = sum(int(layer['nz']) for layer in mesh_yaml['layers']['list'])
    abs_thickness = mesh_yaml['boundaries']['abs_thickness']

    # get 2d grid for xi and gamma
    nx = 256
    nz = 256
    xi = np.linspace(ximin,ximax,nx)
    gamma = np.linspace(depmin,depmax,nz)
    xi_2d, gamma_2d = np.meshgrid(xi, gamma)
    d = transform(xi_2d.flatten(), np.full(nx*nz, eta), gamma_2d.flatten(), R, colat, az, rotagl)

    # compute lon,lat
    lon,lat,r = xyz2sph(d[0,:],d[1,:],d[2,:])

    # comptue great circle distance
    lon0,lat0 = lon[0],lat[0]
    dists = gcdist(np.deg2rad(lon0),np.deg2rad(lat0),np.deg2rad(lon),np.deg2rad(lat),R)
    degs = np.rad2deg(dists/R)

    f = open("profile.txt","w")
    for i in range(nx):
        for j in range(nz):
            f.write("%f %f %f\n" %(d[0,j + i * nz],d[1,j + i * nz],d[2,j + i * nz]))
    f.close()

    f = open("profile1.txt","w")
    for i in range(nx):
        for j in range(nz):
            f.write("%f %f\n" %(degs[j + i * nz],r[j + i * nz]))
    f.close()

    # get nprocs
    meshfile = "OUTPUT_FILES/mesh.h5"
    fio = h5py.File(meshfile, "r")
    nprocs = fio.attrs['nprocs'][0]
    fio.close()

    # interpolate
    cmd = f"mpirun -np {nprocs} ./bin/xcreate_slice {meshfile} profile.txt"
    subprocess.run(cmd, shell=True)

    # get cmb location
    d_cmb = transform(xi,eta+xi*0,-200+xi*0, R, colat, az, rotagl)
    lon_cmb, lat_cmb, r_cmb = xyz2sph(d_cmb[0,:], d_cmb[1,:], d_cmb[2,:])
    dists_cmb = gcdist(np.deg2rad(lon0),np.deg2rad(lat0),np.deg2rad(lon_cmb),np.deg2rad(lat_cmb),R)

    # write cmb location to file
    f = open("cmb_location.txt","w")
    for i in range(nx):
        f.write("%f %f\n" %(np.rad2deg(dists_cmb[i]/R),r_cmb[i]))
    f.close()

    # get pml location box: inset from the mesh edges by the absorbing
    # layer thickness (abs_thickness is given in number of elements).
    # This gets plotted through a GMT polar (theta,r) projection, where a
    # constant-radius side (top/bottom) is a circular ARC in the rendered
    # x/y plot, not a straight line -- sample each side with many points
    # so the arcs render smoothly, and write each side as its own GMT
    # multi-segment so the four sides stay visually distinct.
    dx = (ximax - ximin) / nx_elem
    dz = (depmax - depmin) / nz_elem

    xi_pml_min = ximin + abs_thickness['x'][0] * dx
    xi_pml_max = ximax - abs_thickness['x'][1] * dx
    gamma_pml_bot = depmin + abs_thickness['z'][0] * dz
    gamma_pml_top = depmax - abs_thickness['z'][1] * dz
    print("PML box: xi_pml_min, xi_pml_max, gamma_pml_bot, gamma_pml_top = ", xi_pml_min, xi_pml_max, gamma_pml_bot, gamma_pml_top)

    npts = 100
    sides = {
        "left":   (np.full(npts, xi_pml_min), np.linspace(gamma_pml_top, gamma_pml_bot, npts)),
        "bottom": (np.linspace(xi_pml_min, xi_pml_max, npts), np.full(npts, gamma_pml_bot)),
        "right":  (np.full(npts, xi_pml_max), np.linspace(gamma_pml_bot, gamma_pml_top, npts)),
        "top":    (np.linspace(xi_pml_max, xi_pml_min, npts), np.full(npts, gamma_pml_top)),
    }

    # write pml box location to file
    f = open("pml_location.txt","w")
    for name, (xi_side, gamma_side) in sides.items():
        d_side = transform(xi_side, eta + xi_side * 0, gamma_side, R, colat, az, rotagl)
        lon_side, lat_side, r_side = xyz2sph(d_side[0,:], d_side[1,:], d_side[2,:])
        dists_side = gcdist(np.deg2rad(lon0),np.deg2rad(lat0),
                             np.deg2rad(lon_side),np.deg2rad(lat_side),R)
        degs_side = np.rad2deg(dists_side/R)
        f.write(f"> {name}\n")
        for k in range(npts):
            f.write("%f %f\n" %(degs_side[k], r_side[k]))
    f.close()

if __name__ == "__main__":
    main()