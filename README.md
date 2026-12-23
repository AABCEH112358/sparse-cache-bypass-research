# Sparse Cache Bypass Research

Two studies on how CPU caches handle machine-learning memory traffic. Study 2 is by Anes Khacha; Study 1 is an ENCM 369 group project (University of Calgary). Study 1 measures how much locality different access patterns have and builds a detector that skips the cache for streams with no reuse. Study 2 applies that detector to real pruned neural networks to find out when skipping the cache actually helps.

More about the author at [aneskhacha.com](https://aneskhacha.com).

All results are **simulation estimates** from a trace-driven, single-level cache simulator (16 KiB, 4-way, 64-byte blocks, LRU), not measurements on real hardware.

## Study 1 → Study 2

| | Study 1 | Study 2 |
|---|---|---|
| Paper | Quantifying and Exploiting Access Pattern Locality in Cache Memory for Machine Learning Workload (report available on request) | [When Does Selective Cache Bypass Help Sparse Neural Network Inference?](papers/sparse-cache-bypass.pdf) |
| Authors | Afnan Hossain, Anes Khacha, Julia Izuogu, Julianne Reese Generato | Anes Khacha |
| Context | ENCM 369 course project (Group 3), August 2026. Anes led research and analysis; Afnan Hossain built the Python/Cython simulator. | Follow-up study by Anes: own code and paper |
| Traces | Synthetic, with known locality | Recorded from real pruned neural networks |

Study 1 showed the detector works when cache pollution is present by construction. Study 2 asked whether that pollution exists in real pruned networks, and found that it mostly doesn't, except under three conditions that can be checked from a trace.

## Study 1: How much locality is there, and can a cache act on it?

**Question.** How much locality does a given memory access pattern have, how much of it can a cache capture, and can a cache detect the pattern while a program runs and act on it?

**Method.** A trace-driven cache simulator written in Python and Cython (direct-mapped, set-associative and fully associative, with LRU and FIFO), driven by synthetic sequential, strided, random, matrix and tiled traces. Part II adds a per-instruction detector that bypasses the cache for streams with no spatial reuse and a low hit rate.

**Key results.**

- Sequential access reached a 98.44% hit rate for 1-byte elements, while random access fell to 2.01% for 4-byte elements.
- Hit rate fell in a straight line with stride and reached zero exactly when stride × element size equalled the 64-byte block size.
- Loop tiling collapsed to 0.00% at matrix size 512 for 4- and 8-byte elements because of set aliasing, and recovered at 520.
- On a mixed workload, the detector raised the reusable stream's hit rate from 52.31% to 99.30%, which is 99.6% of what a perfect oracle achieved. It also reached 99.6% of the oracle on a sparse-layer analogue.

**Report and code:** available on request (see [study1-locality](study1-locality/)).

## Study 2: When does selective bypass help sparse neural networks?

**Question.** Does a cache that declines to store read-once streams (selective bypass) help inference on real pruned neural networks, and under what conditions?

**Method.** Two character-level MLP language models (23,697 and 120,105 parameters), pruned gradually to 50–95% and 90–98% sparsity. Every memory access of their forward passes was recorded (the trace executor matches a reference forward pass to within 1.3 × 10⁻¹⁴) and replayed through the simulated cache with the Study 1 detector, across 66 configurations of model, sparsity, storage format (gather and CSR) and batch size. Each configuration is scored by estimated memory access time: 1 cycle per hit and 100 per miss.

**Key results.**

- Cache pollution was mostly absent. Weights were only 2–49% of memory accesses, because each weight is reused for every example in a batch, and they usually hit, because neighbouring weights share cache blocks.
- In the smaller model the detector bypassed nothing, which was the correct call: there was almost nothing to gain.
- In the larger model at 98% sparsity, the detector reduced estimated memory access time by 18.7% and 11.8% at batch sizes 2 and 4, about 91% of the oracle's gain.
- The detector missed one case, at 95% sparsity, worth up to 7.4%.
- Most of the savings came from pruning itself and from the storage format: CSR reduced estimated memory access time by up to 17.3× relative to the dense model.

**When bypass pays off.** The read-once stream must genuinely miss, the reused working set must nearly fill the cache, and the read-once stream must be a meaningful share of traffic.

**Paper:** [papers/sparse-cache-bypass.pdf](papers/sparse-cache-bypass.pdf) · **Code:** [study2-sparse-bypass/code](study2-sparse-bypass/code/) (see the [Study 2 README](study2-sparse-bypass/README.md) for how to run it).

**Acknowledgment.** Study 2 builds on the ENCM 369 Group 3 study by Afnan Hossain, Anes Khacha, Julia Izuogu and Julianne Reese Generato.

## Repository layout

```
papers/                 the Study 2 paper (PDF)
study1-locality/        Study 1 summary and code status
study2-sparse-bypass/   Study 2 code, notebooks, results and models
CITATION.cff            citation metadata
```

## AI use

- **Study 1:** the report discloses that generative AI was used substantially: code assistance with matplotlib graph generation, help with Cython debugging and code review, answering questions and clarifying the cited papers, and general help with the report's layout and formatting.
- **Study 2:** Generative AI assisted with repetitive experiment work, re-running the gradual pruning and retraining cycles across configurations and replicating earlier runs, and with brainstorming and design discussions. The research question, the experimental design decisions, the analysis and the conclusions are my own.

## How to cite

Study 2:

> A. Khacha, "When Does Selective Cache Bypass Help Sparse Neural Network Inference?," Dept. Electrical and Software Engineering, Univ. of Calgary, Calgary, AB, Canada, 2026.

Study 1 (report available on request):

> A. Hossain, A. Khacha, J. Izuogu, and J. R. Generato, "Quantifying and exploiting access pattern locality in cache memory for machine learning workload," course project report, ENCM 369, Dept. Electrical and Software Engineering, Univ. of Calgary, Calgary, AB, Canada, Aug. 2026.

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).
