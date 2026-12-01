# matvec.py - Lab 16.4: matrix-vector product y = A x with MPI
# Run:  mpirun -np 4 python ch16-mpi/matvec.py
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

if rank == 0:
    rng = np.random.default_rng(0)
    A, x = rng.random((1000, 500)), rng.random(500)
    rows = np.array_split(A, comm.Get_size())      # 1. split the rows of A
else:
    rows, x = None, None

my_rows = comm.scatter(rows, root=0)               # each process gets some rows of A
x = comm.bcast(x, root=0)                          # 2. everybody needs the whole vector x
my_y = my_rows @ x                                 # 3. local products
pieces = comm.gather(my_y, root=0)                 # 4. collect the pieces of y

print(f"process {rank} computed {len(my_y)} values of y")
if rank == 0:
    y = np.concatenate(pieces)
    print("same result as A @ x:", np.allclose(y, A @ x))
