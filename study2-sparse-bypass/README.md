# Study 2: When does selective bypass help sparse neural networks?

By Anes Khacha, University of Calgary, 2026.

**Paper:** [../papers/sparse-cache-bypass.pdf](../papers/sparse-cache-bypass.pdf)

## What's in this folder

```
code/        the pipeline, cache simulator and trace engine, the dense model script, and the dataset
notebooks/   the step-by-step notebooks: train, prune, then trace through the cache
results/     logs, JSON results and figures
models/      model weights saved by the notebook workflow
```

### code/

- `pipeline.py`: runs the whole experiment for one model size, unattended. It sweeps the learning rate, trains the dense model, sweeps a decayed learning rate, prunes gradually with fine-tuning (plus a dense control model), then records every memory access of the forward pass and runs it through the cache simulator with the baseline cache, the detector and the oracle.
- `trace_engine.py`: the cache simulator, the access-pattern detector, the bypass cache and the address-extraction engine that turns a forward pass into a memory trace.
- `research_mlp_dense.py`: the dense character-level MLP from `notebooks/Research_MLP.ipynb`, converted to a script. It saves `dense_model.pt`, which the notebooks load.
- `names.txt`: the dataset, 32,032 names, one per line. It is the `names.txt` dataset from Andrej Karpathy's [makemore](https://github.com/karpathy/makemore).

### notebooks/

Run in this order. Each one reads the files the one before it saves.

1. `Research_MLP.ipynb`: builds and trains the dense character-level MLP (same model as `research_mlp_dense.py`).
2. `prune.ipynb`: prunes the dense model and saves `dense_ft.pt` and `pruned_50.pt`, `pruned_70.pt`, `pruned_90.pt`, `pruned_95.pt`. Also draws `fig_prune_cost.png`.
3. `trace_bypass.ipynb`: feeds the real memory traces of the dense and pruned models through the cache, detector and oracle. Saves `results.json` and figures A to C.

### results/

- `runs/small/` and `runs/large/`: the output of `pipeline.py` for the two model sizes, used for the numbers in the paper. Each holds the log, the learning-rate and decay sweeps, the pruning record, `traces.json` with the cache results, and the model checkpoints (`dense.pt`, `dense_ft.pt`, `pruned_*.pt`, `ckpt_main.pt`).
- `pipeline_results/small/` and `pipeline_results/large/`: logs and JSON from another full run of `pipeline.py` (no checkpoints). Its numbers differ slightly from `runs/`. TODO(Anes): say what this run is for.
- `results.json`, `figA_act_vs_batch.png`, `figB_assumptions.png`, `figC_cycles.png`: from `trace_bypass.ipynb`.
- `fig_prune_cost.png`: from `prune.ipynb`.

### models/

`dense_model.pt` (from `research_mlp_dense.py`), and `dense_ft.pt` and `pruned_50.pt` to `pruned_95.pt` (from `prune.ipynb`). These are the weights the notebooks use. The pipeline's own checkpoints are in `results/runs/`.

## How to run pipeline.py

You need Python 3 and PyTorch (`pip install torch`). Run it from `code/`, where `names.txt` and `trace_engine.py` are:

```bash
cd study2-sparse-bypass/code

# smaller model (23,697 parameters)
python3 pipeline.py --hidden 300  --tag small --sparsities 0.5 0.7 0.9 0.95 --batches 1 2 4 8 16

# larger model (120,105 parameters)
python3 pipeline.py --hidden 1536 --tag large --sparsities 0.9 0.95 0.98 --batches 1 2 4
```

- Add `--smoke` to run a tiny version first (a couple of minutes) and check everything works. Its output goes to `runs/<tag>_smoke/`.
- `--threads N` sets the number of CPU threads PyTorch uses.
- Everything is written to `code/runs/<tag>/`. If the run stops, run the same command again: each stage whose output already exists is skipped, so it picks up where it left off.
- The end of `log.txt` has a summary table of activation hit rates (baseline, detector, oracle), weight hit rate, weight share of accesses and how many accesses the detector bypassed.

The notebooks also use matplotlib, and `trace_bypass.ipynb` uses NumPy.

## Summary

See the [main README](../README.md#study-2-when-does-selective-bypass-help-sparse-neural-networks) for the question, method and key results.
