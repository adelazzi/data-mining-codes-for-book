# parallel_reduction.py - Lab 16.3: global sum and maximum with Reduce, timed with MPI.Wtime()
# Run:  mpirun -np 4 python ch16-mpi/parallel_reduction.py
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
N = 20_000_000

local = np.random.default_rng(rank).random(N // size)   # each process makes its own share

comm.Barrier()                                            # start the clock together
start = MPI.Wtime()
total = comm.reduce(local.sum(), op=MPI.SUM, root=0)
biggest = comm.reduce(local.max(), op=MPI.MAX, root=0)
parallel_time = MPI.Wtime() - start

everything = comm.gather(local, root=0)                   # only to check the result
if rank == 0:
    everything = np.concatenate(everything)
    start = MPI.Wtime()
    seq_total, seq_max = everything.sum(), everything.max()
    sequential_time = MPI.Wtime() - start
    print(f"sum: parallel {total:.4f}  sequential {seq_total:.4f}")
    print(f"max: parallel {biggest:.6f}  sequential {seq_max:.6f}")
    print(f"time: parallel {parallel_time * 1000:.1f} ms, sequential {sequential_time * 1000:.1f} ms")
