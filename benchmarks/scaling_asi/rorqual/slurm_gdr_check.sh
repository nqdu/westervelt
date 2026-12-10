#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=00:20:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=rq-gdr-check
#SBATCH --output=logs/%x-%j.out
#
# Does inter-node CUDA-aware MPI use GPUDirect RDMA on Rorqual?
# 1. kernel modules and what UCX reports for the InfiniBand memory domain
#    (GPU memory registration needs nvidia_peermem);
# 2. OSU point-to-point latency and bandwidth between the two nodes, from host
#    buffers (H H, what the staged solver sends) and from GPU buffers (D D, what
#    the CUDA-aware solver sends). Same MPI/UCX stack as the scaling runs.
set -uo pipefail
exec 2>&1
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.2 osu-micro-benchmarks/7.2
export OMPI_MCA_pml=ucx
# InfiniBand only: with the Ethernet port in the mix UCX 1.14 aborted at wireup
# ("endpoint reconfiguration not supported yet", job 28956610, rg21801/rg21803).
export UCX_NET_DEVICES=mlx5_0:1
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,)
echo "job $SLURM_JOB_ID  nodes $nodes  $(date)"

echo "#### kernel modules"
srun -N2 -n2 bash -c 'echo "$(hostname): $(lsmod | awk "/nvidia_peermem|nv_peer_mem|gdrdrv/{printf \"%s \", \$1}")"'
echo "#### UCX"
ucx_info -v | head -3
echo "-- memory domains and the memory types they can register (cuda listed under mlx5 = GPUDirect RDMA)"
ucx_info -d | grep -E "Memory domain|memory types|Transport:" | head -60

MPI=(mpirun -np 2 --map-by ppr:1:node --bind-to core -x OMPI_MCA_pml -x UCX_NET_DEVICES)
run() { echo; echo "#### $*"; "${MPI[@]}" "$@"; }
M="-m 8:4194304 -i 2000 -x 200"

for b in "H H" "D D"; do
    run osu_latency $M -d cuda $b
    run osu_bw      $M -d cuda $b
done
# Which protocol UCX picks for a large GPU message (one line per selection)
echo; echo "#### protocol selection, D D, 1 MB"
UCX_PROTO_INFO=y "${MPI[@]}" -x UCX_PROTO_INFO osu_bw -m 1048576:1048576 -i 100 -x 10 -d cuda D D 2>&1 | grep -i -E "cuda|rndv|copy|zcopy" | sort -u | head -30
echo "== done $(date)"
