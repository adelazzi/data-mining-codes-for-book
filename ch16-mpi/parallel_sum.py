# parallel_sum.py
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

N = 1_000_000                              # assume N is divisible by size
data = np.arange(N, dtype="d") if rank == 0 else None

chunk = np.empty(N // size, dtype="d")
comm.Scatter(data, chunk, root=0)          # each process receives N/size values

local_sum = chunk.sum()                    # local computation
total = comm.reduce(local_sum, op=MPI.SUM, root=0)

if rank == 0:
    print("Parallel sum:", total, "| check:", data.sum())
