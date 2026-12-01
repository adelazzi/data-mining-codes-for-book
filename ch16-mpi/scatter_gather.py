# scatter_gather.py - Lab 16.2: share an array with Scatter, collect the results with Gather
# Run:  mpirun -np 4 python ch16-mpi/scatter_gather.py
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if rank == 0:
    data = np.arange(1, 1_000_001)                 # the numbers 1 .. 1,000,000
    chunks = np.array_split(data, size)            # one piece per process
else:
    chunks = None

chunk = comm.scatter(chunks, root=0)               # each process receives its piece
local_sum = chunk.sum()
print(f"process {rank}: {len(chunk)} numbers, partial sum {local_sum}")

partial_sums = comm.gather(local_sum, root=0)      # the root receives all the partial sums
if rank == 0:
    print("parallel total:  ", sum(partial_sums))
    print("sequential total:", data.sum())
