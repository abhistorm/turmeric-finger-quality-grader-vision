# Turmeric Finger Quality Grader (Vision, From Scratch)

Grade turmeric fingers (rhizomes) on a sorting tray into four quality grades —
**A export, B standard, C low, D reject** — from a single tray image, using
only NumPy and Matplotlib. No OpenCV, no scikit-learn, no PyTorch: the
renderer, segmentation, feature extraction, and the neural network are all
written from scratch.

> **Synthetic data disclaimer.** Every image here is procedurally rendered by
> this repo's own generator. The metrics below describe performance on that
> synthetic task only; they are **not** evidence about real turmeric, real
> cameras, or any commercial grading standard.

![Sample synthetic trays with predicted grades](docs/images/sample_trays.png)

## Problem

Turmeric lots are graded by eye: vivid orange, plump, clean fingers fetch
export prices; dull, shrivelled, broken, soil-caked or mould-spotted fingers
are downgraded or rejected. A camera over a sorting tray could grade every
finger automatically — if it can segment individual fingers, measure colour
and defects under changing light, and make the call. This project builds that
whole pipeline end to end on synthetic trays where ground truth is exact.

## Method

1. **Procedural renderer** (`renderer.py`) — elongated, tapered fingers with
   ring texture on a slate tray. Grade drives base colour and defect load:
   mould spots (dark green-black), soil residue (dark brown), shrivelling
   (width wrinkles + longitudinal grooves), and breakage (short, blunt
   fingers). Per-finger colour jitter and log-normal defect loads make the
   grades overlap, as they do in reality. Each tray gets its own lighting:
   brightness, a left-right gradient, and per-channel gains (colour
   temperature).
2. **Segmentation from scratch** (`segmentation.py`) — white-balance the
   image against the tray border (undoing the lighting gains), threshold RGB
   distance from the tray colour, clean up with morphological opening/closing,
   then label fingers with a run-length union-find connected-components pass.
3. **Per-finger features** (`features.py`) — 21 features: white-balanced
   colour means and ratios, saturation, vivid-orange fraction, mould/soil/
   dark fractions, PCA geometry (length, width, elongation, solidity),
   width-profile variation (shrivelling), and gradient texture (ring
   contrast).
4. **NumPy MLP** (`model.py`) — one hidden layer of 64 ReLU units, manual
   backpropagation, Adam, feature standardisation, cross-entropy loss.
5. **Colour-rule baseline** — the hand rule a human grader might write:
   mostly vivid orange → A, some vivid orange → B, very dark → D, else C.

Splits are **tray-disjoint** (no tray appears in two splits): 220 train /
60 validation / 60 test / 60 lighting-shift trays, 8 fingers per tray,
grades balanced. The lighting-shift slice uses much stronger colour
temperature swings (channel gains up to ~1.4× / 0.66×) than training ever sees.

## Results (real run, synthetic data)

From `results.json`, produced by `scripts/run_experiment.py`:

| Model / slice | Accuracy | Macro-F1 | Fingers |
|---|---|---|---|
| MLP — validation | 0.923 | 0.922 | 480 |
| **MLP — test** | **0.925** | **0.925** | 480 |
| MLP — lighting shift | 0.944 | 0.944 | 480 |
| Colour-rule baseline — test | 0.698 | 0.698 | 480 |
| Colour-rule baseline — lighting shift | 0.733 | 0.733 | 480 |

Per-grade test performance (MLP): A export F1 0.947, B standard F1 0.889,
C low F1 0.906, D reject F1 0.958. Errors are almost all between neighbouring
grades (see confusion matrix) — B/C fingers are genuinely ambiguous in the
generator, by design.

**Detection:** on both test and lighting-shift trays, segmentation found
every finger exactly — detection recall 1.000, precision 1.000, count MAE
0.0, exact-count rate 1.000 (480/480 fingers per slice). Fingers never touch
in the renderer, so this is the easy part of the synthetic task; see
limitations.

**Lighting robustness:** white-balancing against the tray makes the grader
largely indifferent to colour temperature — accuracy on the strong
lighting-shift slice (0.944) is at least as high as on the normal test slice
(0.925; the slices are different trays, so read this as "no degradation",
not an improvement). The colour-rule baseline also survives lighting
(0.698 → 0.733) for the same reason — it reads white-balanced features —
but it cannot use shape, shrivelling, or defect texture, which is where the
MLP's ~23-point advantage comes from.

Training loss fell from 1.147 to 0.029 over 350 epochs on 1,760 training
fingers. Full experiment runtime was ~56 s.

![Confusion matrix](docs/images/confusion_matrix.png)

![Robustness and per-grade F1](docs/images/robustness.png)

## Limitations

- **Synthetic only.** Real fingers overlap, cast shadows, vary far more in
  shape, and real mould/soil do not follow these colour rules. Nothing here
  validates against a real grading standard (e.g. Agmark/ASTA specs) or
  curcumin content, which colour only loosely proxies.
- Fingers are laid out on a loose grid and never touch, so segmentation is
  much easier than on a real heaped tray; detection numbers would drop first
  in the real world.
- Grades are defined by the generator's parameters, so the MLP is partly
  learning to invert those parameters. The overlap/jitter keeps this honest
  (92.5%, not 99.9%), but it is still a closed world.
- White balance assumes a visible, uniform tray border of known colour.

## How to run

```bash
pip install -r requirements.txt
python scripts/run_experiment.py        # writes results.json + docs/images/*.png
python -m unittest discover -s tests    # 41 tests
PYTHONPATH=src python -m turmeric_grader.cli --seed 7   # grade one fresh tray
```

## Layout

```
src/turmeric_grader/
  renderer.py      procedural tray/finger renderer + ground truth
  segmentation.py  white balance, morphology, connected components
  features.py      21 per-finger colour/shape/texture features, matching
  model.py         NumPy MLP (manual backprop + Adam) + colour-rule baseline
  metrics.py       confusion matrix, per-grade F1, detection report
  cli.py           train quickly and grade one fresh synthetic tray
scripts/run_experiment.py   full experiment -> results.json + 3 figures
tests/test_grader.py        41 unit tests
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Abhinav Gupta.
