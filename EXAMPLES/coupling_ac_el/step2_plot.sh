#!/bin/bash
set -e 
#module load gmt-6.0.0

if [ $# -ne 1 ]; then
    echo "Usage: bash step2_plot.sh intp_file"
    exit 1
fi

# interpolate
snapname=$1
param=displ_z
nprocs=`h5dump -a'nprocs' ./OUTPUT_FILES/mesh.h5| grep : |cut -d':' -f2`
#time ./bin/xinterp_slice $snapname profile1.txt.out.bin displ_x
time ./bin/xinterp_slice $snapname profile1.txt.out.bin $param

file=displ.txt 
awk '{print $1,$3,$4}' ${param}.out > $file
#rm out.txt 
info=`gmt gmtinfo -C $file`
echo $info
xmin=`echo $info | awk '{print $1}'`
xmax=`echo $info | awk '{print $2}'`
zmin=`echo $info | awk '{print $3}'`
zmax=`echo $info | awk '{print $4}'`
bounds=-R$xmin/$xmax/$zmin/$zmax
size=`echo "$xmin $xmax $zmin $zmax" | awk '{print 12/($2-$1)*($4-$3)}'`
proj=-JX14c/${size}c

Ix=`echo $xmin $xmax |awk '{print ($2-$1)/128.}'`
Iy=`echo $zmin $zmax |awk '{print ($2-$1)/128.}'`
gmt surface  $file -I$Ix/$Iy $bounds -Gout_pml.grd -Vq
info=`gmt grdinfo -C out_pml.grd`
vmin=`echo $info |awk '{print $6}'`
vmax=`echo $info |awk '{print $7}'`
if [[ `echo "$vmax + $vmin < 0" |bc` -eq 1 ]];then 
  vmax=`echo "0 - $vmin"|bc`
else
  vmin=-$vmax
fi
vmin=-3
vmax=3
#gmt grd2cpt out_pml.grd -Cvik -I -D -Z > out1.cpt  
echo $vmin $vmax
gmt makecpt -Cvik -I  -T$vmin/$vmax/100+n -D -Z > out1.cpt 

# # create velocity file
# awk '{print $1,$3,$4}' out1.txt > $file
# gmt surface  $file -I128+n/128+n $bounds -Gout_veloc.grd -Vq
# info=`gmt grdinfo -C out_veloc.grd`
# vmin=`echo $info |awk '{print $6}'`
# vmax=`echo $info |awk '{print $7}'`
# if [[ `echo "$vmax + $vmin < 0" |bc` -eq 1 ]];then 
#   vmax=`echo "0 - $vmin"|bc`
# else
#   vmin=-$vmax
# fi
# gmt makecpt -Cseis  -T$vmin/$vmax/100+n -D -Z > out2.cpt 

gmt begin snapshot jpg

gmt basemap $bounds  $proj -Bxaf -Byaf -BWSne -X13c 
gmt grdimage out_pml.grd  $bounds $proj -Cout1.cpt -E200
cat DATA/source.in | grep 'xs' | awk '{print $1,$3}' | gmt plot -Sa0.5c -Gyellow
cat DATA/receivers.in | grep -v '#' | awk '{print $3,$5}' | gmt plot -St0.5c -Gred
#gmt grdcontour out_veloc.grd  $bounds $proj -W0.5p,black -C0.05 -A0.05
gmt colorbar -Cout1.cpt $bounds $proj -Bxaf
    gmt plot -W1p,blue -l"PML boundary"  << EOF
-52.5 -7.5
-52.5 -60
52.5 -60
52.5 -7.5
-52.5 -7.5
EOF
    gmt plot -W1p,black -l"Ocean Bottom" << EOF
-60 -16
60 -16
EOF
#gmt plot OUTPUT_FILES/sources.dat -Sa0.5c -Gyellow
#gmt plot OUTPUT_FILES/receivers.dat -St0.5c -Gred 
gmt end
\rm *.grd *.cpt 
#\rm profile*.txt*
\rm $file ${param}.out
#evince snapshot.pdf &
