# speedup.py - Speed-up and efficiency of a parallel computation (Chapters 15 and 16)
#     S(p) = T(1) / T(p)        E(p) = S(p) / p
# Task: for 2 million points, find the nearest of 32 centroids (the slow step of K-Means).
# Run:  mpirun -np 1 python ch16-mpi/speedup.py   then with -np 2 and -np 4
import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"        # one core per process, for a fair comparison
from mpi4py import MPI  # noqa: E402
import numpy as np  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
rng = np.random.default_rng(0)
X, C = rng.random((2_000_000, 8)), rng.random((32, 8))   # every process builds the same data


def nearest_centroid(points):
    d = (points ** 2).sum(axis=1)[:, None] - 2 * points @ C.T + (C ** 2).sum(axis=1)
    return d.argmin(axis=1)


# T(1): the root alone does all the work
if rank == 0:
    start = MPI.Wtime()
    nearest_centroid(X)
    t1 = MPI.Wtime() - start

# meanwhile the others wait, sleeping (a plain Barrier would busy-wait and steal CPU time)
request = comm.Ibarrier()
while not request.Test():
    time.sleep(0.01)

# T(p): every process does its share, then the root gathers the results
comm.Barrier()
start = MPI.Wtime()
my_part = np.array_split(X, size)[rank]
labels = comm.gather(nearest_centroid(my_part), root=0)
tp = MPI.Wtime() - start

if rank == 0:
    print(f"p = {size}: T(1) = {t1:.2f} s, T(p) = {tp:.2f} s")
    print(f"speed-up S = {t1 / tp:.2f}, efficiency E = {t1 / tp / size:.2f}")
