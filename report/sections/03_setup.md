## 3. Experimental setup (A)

- Machine (CPU, RAM, OS), Python and library versions: from `bench/results/*.meta.json`.
  All final results come from this one machine.
- Harness: median of 3 runs (1 run from n = 500k on); garbage collector off during
  timing and why; peak memory via tracemalloc in a separate run, and retained memory
  (structure size) as its own measurement; seed 42 for samples, 43 for query workloads;
  nested samples of n = 10k … all rows (1k–20k for segment intersection).
- Query workloads: batches of 200 queries, boxes centred on random trips and sized to a
  target selectivity (0.01 %, 0.1 %, 1 %); time per query and mean output size k.
- Reproduction: `python bench/run_all.py`.
