#!/bin/bash
# Sample script: build and run one CUDA ROMIO test (coll_test_multi_w_cu)
# against the modified ROMIO on leia. See README.cuda.md for details.
set -e

MPI_DIR=/scratch/yll6162/mpich/mpich-install       # MPICH 4.2.1 built --with-cuda
CUDA_DIR=/usr/local/cuda-11.8
ROMIO_DIR=/scratch/yll6162/romio/mpich/src/mpi/romio
RUN_DIR=/scratch/yll6162/romio/cu_test_run          # binary + output file (outside the repo)

mkdir -p $RUN_DIR

# Compile: link the modified libromio (build tree) before libmpi, plus CUDA libs
$MPI_DIR/bin/mpicc -O0 -g -I$CUDA_DIR/targets/x86_64-linux/include \
    $ROMIO_DIR/test/coll_test_multi_w_cu.c -o $RUN_DIR/coll_test_multi_w_cu \
    -L$ROMIO_DIR/.libs -lromio -Wl,-rpath,$ROMIO_DIR/.libs \
    -L$CUDA_DIR/lib64 -lcudart -lcufile -Wl,-rpath,$CUDA_DIR/lib64

# Confirm the modified libromio is the one linked
ldd $RUN_DIR/coll_test_multi_w_cu | grep romio

# Run on 4 ranks
$MPI_DIR/bin/mpiexec -np 4 $RUN_DIR/coll_test_multi_w_cu -f lustre:$RUN_DIR/coll_test_multi_w_cu_file
