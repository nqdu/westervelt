#!/bin/bash
set -e 
#module load gmt-6.0.0

# Usage: bash step3_plot_movie.sh
# get input tags
# if [ $# -lt 1 ]; then
#   echo "Usage: bash step3_plot_movie.sh "
#   exit 1
# fi


# loop all input tags   
echo "Processing"

# interpolate
nprocs=`h5dump -a'nprocs' ./OUTPUT_FILES/mesh.h5| grep : |cut -d':' -f2`
counter=0
for f in OUTPUT_FILES/snap_it*;
do
    # idx
    idx=`echo $f |cut -d 't' -f2 |cut -d '.' -f1`
    # time ./bin/xinterp_slice $f profile1.txt.out.bin 

    #time ./bin/xinterp_slice $f profile1.txt.out.bin displ_x
    time ./bin/xinterp_slice $f profile.txt.out.bin displ_z
    time ./bin/xinterp_slice $f profile.txt.out.bin displ_y
    time ./bin/xinterp_slice $f profile.txt.out.bin displ_x

# compute displ_r
python << EOF
import numpy as np
data_x = np.loadtxt("displ_x.out")
data_y = np.loadtxt("displ_y.out")
data_z = np.loadtxt("displ_z.out")  

# compute r direction
r = np.sqrt(data_x[:,0]**2 + data_x[:,1]**2 + data_x[:,2]**2)
r_x = data_x[:,0] / r
r_y = data_x[:,1] / r
r_z = data_x[:,2] / r
displ_r = data_x[:,3] * r_x + data_y[:,3] * r_y + data_z[:,3] * r_z

# load distance and depth
depth,deg = np.loadtxt("profile1.txt", unpack=True)
data_x[:,0] = depth
data_x[:,1] = deg
data_x[:,2] = displ_r

# save to file
np.savetxt("displ.txt", data_x[:,:3], fmt="%g")
EOF

    file=displ.txt
    #rm out.txt 
    info=`gmt gmtinfo -C $file`
    echo $info
    xmin=`echo $info | awk '{print $1}'`
    xmax=`echo $info | awk '{print $2}'`
    zmin=`echo $info | awk '{print $3}'`
    zmax=`echo $info | awk '{print $4}'`
    bounds=-R$xmin/$xmax/$zmin/$zmax
    half_length=`echo "$xmin $xmax" | awk '{print ($2-$1)/2}'`
    proj=-JP12c+a+t$half_length+z3271

    echo "bounds = $bounds proj = $proj"


    Ix=`echo $xmin $xmax |awk '{print ($2-$1)/128.}'`
    Iy=`echo $zmin $zmax |awk '{print ($2-$1)/128.}'`
    gmt surface  $file -I$Ix/$Iy $bounds -Gout_pml.grd -Vq
    info=`gmt grdinfo -C out_pml.grd`
    vmin0=`echo $info |awk '{print $6}'`
    vmax0=`echo $info |awk '{print $7}'`
    if [[ `echo "$vmax0 + $vmin0 < 0" |bc` -eq 1 ]];then 
        vmax0=`echo "0 - $vmin0"|bc`
    else
        vmin0=-$vmax0
    fi
    if [ $counter -eq 0 ]; then
        vmin=$vmin0
        vmax=$vmax0
        let counter+=1
        vmin=-0.05
        vmax=0.05
    fi
    # vmin=-10
    # vmax=10
    #gmt grd2cpt out_pml.grd -Cvik -I -D -Z > out1.cpt  
    echo $vmin $vmax
    gmt makecpt -Cpolar -I  -T$vmin/$vmax/100+n -D -Z > out1.cpt 

    gmt begin snapshot_it$idx jpg

    gmt basemap $bounds  $proj -Bxaf -Byaf -BWSne+t"Time = $idx" -X13c 
    gmt grdimage out_pml.grd  $bounds $proj -Cout1.cpt -E200
    gmt plot -W1p,black -l"CMB" $bounds $proj  cmb_location.txt
    gmt plot -W1p,blue -l"PML boundary" $bounds $proj  pml_location.txt
    #gmt grdcontour out_veloc.grd  $bounds $proj -W0.5p,black -C0.05 -A0.05
#     gmt plot -W1p,blue -l"PML boundary"  << EOF
#     -52.5 -7.5
#     -52.5 -60
#     52.5 -60
#     52.5 -7.5
#     -52.5 -7.5
# EOF
#     gmt plot -W1p,black -l"Ocean Bottom" << EOF
#     -60 -16
#     60 -16
# EOF
    gmt colorbar -Cout1.cpt $bounds $proj -Bxaf

    #gmt plot OUTPUT_FILES/sources.dat -Sa0.5c -Gyellow
    #gmt plot OUTPUT_FILES/receivers.dat -St0.5c -Gred 
    gmt end
    #evince snapshot.pdf &

    #exit 1
done

\rm *.grd *.cpt 
\rm $file ${tag}*.out
convert -delay 40 -loop 0 snapshot_it*.jpg animation.gif
#\rm snapshot_it*.jpg