# word_count.py - Counting words in parallel ("map-reduce" with MPI)
# Run:  mpirun -np 4 python ch16-mpi/word_count.py
from collections import Counter

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if rank == 0:
    text = ["data mining finds patterns in large data",
            "clustering groups similar data",
            "mpi processes exchange messages"] * 1000
    parts = [text[i::size] for i in range(size)]       # share the lines between processes
else:
    parts = None

my_lines = comm.scatter(parts, root=0)
my_counts = Counter(word for line in my_lines for word in line.split())   # map: count my words

all_counts = comm.gather(my_counts, root=0)            # reduce: add the counters together
if rank == 0:
    total = sum(all_counts, Counter())
    print("most common words:", total.most_common(5))
