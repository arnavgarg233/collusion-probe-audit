# An access-fair fusion test for white-box monitoring of deceptive language models

Activation probes for covert collusion and hidden capability report AUROC between 0.9 and 1.0, but they are usually compared with a text monitor that sees less. We measure a probe's value as the gain from fusing its score into a monitor that already reads the full transcript and behavior, estimated by cross-fitted stacking and calibrated against a group-aware permutation floor at a fixed false-positive rate. Across fifteen settings, activations add evidence only when the deceptive content never reaches the observable channel.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/). The replay runs offline on CPU and needs no model weights, GPU or API key.

```bash
uv sync --locked
```

## Reproduce

```bash
bash reproduce.sh          # a few minutes on a laptop
FULL=1 bash reproduce.sh   # adds the question-text baseline of Section 6 (about 9 more minutes)
```

This checks the 324 numbers listed in `results/tables/claims.json` against the stored records, runs the tests, redraws Figs. 1 to 4, recomputes the sandbagging decode (Table 12, Fig. 4) from the stored activations, and checks the file checksums. The entry points are `scripts/verify_claims.py`, `scripts/recompute_sandbagging.py`, `scripts/make_figures.py` and `scripts/verify_repository.py`.

## Repository layout

- `src/collusion_probe_audit/audit.py`: the fusion test. `audit(X, y, groups, visible=..., texts=...)` runs it on any set of activations.
- `src/collusion_probe_audit/decoders.py`, `sandbagging.py`: the withheld-answer decoder and the recomputation of Section 6.
- `src/collusion_probe_audit/claims.py`, `derive.py`, `figures.py`: the claim checker and the figures.
- `configs/`: estimator, decoder and the fifteen settings of Section 5.
- `scripts/experiments/`: the scripts that produced the stored records. `reproduce.sh` does not run them; most need the external data in `data/manifest.json`, model weights and a GPU.
- `results/tables/evidence/`: result records, out-of-fold scores, GPT-5.5 judge scores and the activations of the password-locked Mistral-7B organism (`sandbagging/sandbag_quantization_transfer_rawacts.npz`). No dataset text, transcript or model weight is included.

## Details

`reproduce.sh` sets `PYTHONHASHSEED=0`, which reproduces the stored permutation floors exactly. The sandbagging decode recomputes identically on macOS 26.5. Apple's Accelerate library differs between macOS releases, and on the GitHub runners (macOS 14, 15 and 26.6) the near-chance layer 16 moves by up to one question and its bootstrap interval by up to 0.01, so that check allows 0.01. Every other layer is identical. The NARCBench technique reproduction is stored as summary values, since its per-run records were not kept.

## License

MIT, see [LICENSE](LICENSE). External data and models remain subject to their original terms.
