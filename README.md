# Neural Canvas

Draw a digit and watch a small neural network read it. Every number it computes is on screen. You can walk through an answer one layer at a time, make the network learn from scratch, or tell it when it is wrong and watch its weights change.

One self-contained page, no server, no network requests. Open `index.html`.

## What is in the page

| | |
|---|---|
| **The visible network** | 196 inputs (your drawing as 14×14 squares), 24 hidden tanh neurons, 10 softmax outputs. 4,978 learned values. It gives the default answer, so what you watch is what answers. |
| **High-accuracy CNN** | Three 4-layer convolutional networks (83,322 values each) that vote, with shifted copies. A second opinion, or the answer if you choose it. Its layers are in *Under the hood*. |
| **Walk me through it** | Four steps with the real numbers: pixels, hidden neurons, outputs, softmax. |
| **Watch it learn** | Real backpropagation in the browser, from random weights, on 4,000 embedded MNIST digits, tested on 1,000 others. |
| **Teach it** | Tell it what you drew. Five small SGD steps on that drawing, visibly changing the weight tiles. Undo and reset included. |
| **Why this answer** | Which pixels pushed the answer up or down, for the answer and a runner-up (first-order attribution, exact for this network). |
| **Tested** | Stress tests, a failure gallery and a list of what has not been measured. |

## Measured results

All on MNIST test digits, after the same crop, resize and centering the page applies.

| | Clean | Much thicker strokes | Speckle noise |
|---|---|---|---|
| Visible network (as shipped) | 95.8% (10,000 digits) | 84.1% | 59.4% |
| CNN ensemble + shifted copies | 99.6% (10,000 digits) | 83.9% | 87.3% |
| CNN ensemble + stroke thinning | 99.6% | 91.3% | 87.4% |

The full stress table (9 conditions, 2,000 digits each) is in `docs/stress_results.json` and in the page.

**Not measured:** accuracy on drawings by real people with a mouse, finger or stylus. The page has a *Copy my labelled drawings* button so you can collect them and measure it. See `docs/TESTING.md`.

## Build

```
python3 src/build.py          # writes index.html from src/ and out/ (set NC_ROOT=. from the repo root)
```

`build.py` embeds the three Latin variable-font subsets in `fonts/` (from the Fontsource packages) as base64, so the page loads nothing from the web.

## Retrain

Needs `data/mnist.pkl.gz` (the classic 50k/10k/10k pickle), Python with numpy and scipy, and JAX plus Optax for the CNN.

```
cd training
python3 train.py 1 20 ../out            # CNN, seeds 1-3 (about an hour each on CPU)
python3 export.py                       # CNN payload, float16 weights, metrics
python3 train_mlp.py 24 14 2 0.6 ../out/visible_net.npz   # visible network, with augmentation
python3 stress.py                       # stress test -> stress_raw.json
python3 export_mlp.py                   # visible network + embedded data + gallery -> out/net.json
```

`NC_ROOT` points at the repo root. Training scripts are from the build session and were run with a fixed set of seeds noted in the files.

## Honest limits

- Tested in Chromium only. Firefox, Safari and real touch devices were not available to test. Features used are all widely supported (canvas, ResizeObserver, IntersectionObserver, `color-mix`, `aspect-ratio`).
- The dots moving along links are an animation of real values. Their order is true, their speed and timing are for display.
- The Python stress test resizes with bilinear interpolation, the page uses exact area averaging, so small differences are expected.
- MNIST digits are scanned paper handwriting. Screen drawings differ.

## Credits and licence

Code: MIT, see `LICENSE`. Data: MNIST by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. Fonts: Geist and Geist Mono (Vercel) and Bricolage Grotesque (Mathieu Triay), SIL Open Font License 1.1. See `CREDITS.md`.
