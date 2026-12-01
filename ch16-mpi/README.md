# Chapter 16 — MPI (and speed-up from Chapter 15)

| File | What it does | Book labs |
|---|---|---|
| `hello_mpi.py` | Book listing | 16.1 |
| `parallel_sum.py` | Book listing: Scatter + Reduce | 16.2, 16.3 |
| `scatter_gather.py` | Share an array with scatter, collect partial sums with gather | 16.2 |
| `parallel_reduction.py` | Global sum and max with reduce, timed with `MPI.Wtime()` | 16.3 |
| `matvec.py` | y = A x: scatter rows, broadcast x, gather y | 16.4 |
| `word_count.py` | Parallel word count (map-reduce) | extra |
| `speedup.py` | Measures T(1), T(p), speed-up and efficiency | Chapter 15 |

## Run

```bash
mpirun -np 4 python ch16-mpi/hello_mpi.py
```

`speedup.py`: run it with `-np 1`, `-np 2` and `-np 4` and compare. On a laptop with 2
physical cores, expect a speed-up of about 1.2–1.5, not 4: the cores share the memory
bandwidth, and sending data between processes takes time.
