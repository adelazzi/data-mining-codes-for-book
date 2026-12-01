# hello_mpi.py
from mpi4py import MPI

comm = MPI.COMM_WORLD          # all the processes of this run
rank = comm.Get_rank()         # my number: 0, 1, ..., size-1
size = comm.Get_size()         # total number of processes

print(f"Hello from process {rank} of {size}")
