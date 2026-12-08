# CUDA-aware ROMIO (MPICH) — running on leia

This branch modifies the ROMIO MPI-IO layer so that collective writes
(`MPI_File_write_all`) accept a **GPU device buffer** directly. The GPU logic
lives in the Lustre driver (`src/mpi/romio/adio/ad_lustre/ad_lustre_wrcoll.c`,
`ad_lustre_open.c`): it checks whether the user buffer is device memory
(`cudaPointerGetAttributes`) and, if so, copies it to the host (one-time or
pipelined `cudaMemcpy`) before the two-phase exchange and write.

Machine: `leia.ece.northwestern.edu` (2x Tesla V100, RHEL 8, gcc 8.5, CUDA 11.8).

## Layout

| Path | What it is |
|---|---|
| `/scratch/yll6162/mpich/mpich-install` | Stock **MPICH 4.2.1**, built with `--with-cuda=/usr/local/cuda-11.8` (provides `mpicc`, `mpiexec`, `libmpi.so`) |
| `src/mpi/romio/` | **Modified ROMIO**, configured standalone against the MPICH above. Build output: `src/mpi/romio/.libs/libromio.so` |
| `src/mpi/romio/test/*_cu*.c` | CUDA tests that write from device buffers (e.g. `coll_test_multi_w_cu.c`) |
| `/scratch/yll6162/romio/romio-install` | Old `make install` of ROMIO (Sep 2024), **out of date**, don't use |
| `example_run_cu_test.sh` | Sample script that compiles and runs one test (see below) |

`~/.bashrc` already puts the MPICH `bin` directory on the `PATH`; CUDA is
referenced by absolute path, so no other environment setup is needed.

## Build ROMIO

The tree is already configured, so after editing ROMIO source just run:

```bash
make -C /scratch/yll6162/romio/mpich/src/mpi/romio -j8
```

To reconfigure from scratch, this is the original command (from
`src/mpi/romio/config.log`; `src/mpi/romio/command.config` is an older copy
without the CUDA flags):

```bash
cd /scratch/yll6162/romio/mpich/src/mpi/romio
./configure --prefix=/scratch/yll6162/romio/romio-install --silent \
  --with-mpi=/scratch/yll6162/mpich/mpich-install --disable-f77 --disable-f90 \
  MIMIC_LUSTRE=yes --with-file-system=lustre+ufs \
  CPPFLAGS="-DWKL_HECK_LUSTRE -DROMIO_LUSTRE" \
  CFLAGS="-O0 -g -Wfatal-errors -I/usr/local/cuda-11.8/targets/x86_64-linux/include/" \
  LDFLAGS="-L/usr/local/cuda-11.8/lib64 -lcudart -lcufile"
```

## Compile a test

Link the modified `libromio` from the build tree (before `libmpi`, which
`mpicc` adds at the end), plus the CUDA runtime and cuFile:

```bash
ROMIO_DIR=/scratch/yll6162/romio/mpich/src/mpi/romio
CUDA_DIR=/usr/local/cuda-11.8

mpicc -O0 -g -I$CUDA_DIR/targets/x86_64-linux/include \
    $ROMIO_DIR/test/coll_test_multi_w_cu.c -o coll_test_multi_w_cu \
    -L$ROMIO_DIR/.libs -lromio -Wl,-rpath,$ROMIO_DIR/.libs \
    -L$CUDA_DIR/lib64 -lcudart -lcufile -Wl,-rpath,$CUDA_DIR/lib64
```

Check that the modified ROMIO is linked. The path should point to
`src/mpi/romio/.libs`:

```bash
ldd coll_test_multi_w_cu | grep romio
```

## Run a test

```bash
mpiexec -np 4 ./coll_test_multi_w_cu -f lustre:./coll_test_multi_w_cu_file
```

Expected output: `ROMIO: ADIOI_LUSTRE_WriteStridedColl ... offload_time ...`
timing lines, then `No Errors`, with exit code 0.

## Example run

`example_run_cu_test.sh` does the compile, `ldd` check and run above for
`coll_test_multi_w_cu` on 4 ranks, putting the binary and output file in
`/scratch/yll6162/romio/cu_test_run` (outside the repo). Copy and edit it to run
other tests.

```bash
/scratch/yll6162/romio/mpich/example_run_cu_test.sh
```

## Gotchas

- **Link against `libromio`, not just `mpicc`.** A test compiled with plain
  `mpicc foo.c` uses MPICH's built-in, unmodified ROMIO, so the GPU code is
  never exercised. The old prebuilt `src/mpi/romio/test/coll_test_multi_w_cu`
  binary has this problem.
- **`/scratch` is XFS, not Lustre.** The build uses `MIMIC_LUSTRE` /
  `-DWKL_HECK_LUSTRE` so the Lustre driver (where the GPU code is) runs on a
  normal file system. In testing it was selected with or without the
  `lustre:` filename prefix; the commands above pass it to be explicit. The
  `ROMIO: ADIOI_LUSTRE_WriteStridedColl ...` lines confirm the right path.
- **`romio-install/` is out of date.** The latest code is only in
  `src/mpi/romio/.libs/`, which the commands above link via rpath.
- **Disk space:** `/scratch` is ~96% full.
