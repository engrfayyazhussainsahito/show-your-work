<div align="center">

# 🧠 Neural Canvas

**Draw a digit. Watch it *think*, then teach it.**

A handwritten-digit recognizer that runs entirely in your browser and shows every number it computes.

[**▶ Try the live demo**](https://engrfayyazhussainsahito.github.io/show-your-work/#lab) · [How it works](#how-it-works) · [Measured results](#measured-results) · [Build](#build-from-source)

![License: MIT](https://img.shields.io/badge/license-MIT-orange)
![No dependencies](https://img.shields.io/badge/runtime_dependencies-0-blue)
![Works offline](https://img.shields.io/badge/works-offline-success)
![MNIST 99.6%](https://img.shields.io/badge/MNIST_CNN-99.6%25-informational)

<a href="https://engrfayyazhussainsahito.github.io/show-your-work/#lab">
  <img src="docs/screenshot.jpg" alt="Neural Canvas: a hand-drawn 3 flowing through a 196-24-10 network, which answers 3 with 98% confidence" width="900">
</a>

</div>

---

## Why this exists

Most digit-recognition demos show a box, a guess and a percentage. Neural Canvas shows the **whole network**: your drawing cut into 14×14 squares, 24 hidden neurons drawn as their own weight images, and 10 outputs. The network you watch is the network that answers.

You can step through an answer one layer at a time, train the network from random weights in the browser, or tell it when it's wrong and watch its weights change.

**One HTML file. No server, no account, no network requests.** Your drawing never leaves the tab.

## Features

| | |
|---|---|
| ✏️ **Read my handwriting** | Draw with mouse, finger or stylus. Live recognition updates every layer as you draw. |
| 🔍 **Walk me through it** | Four steps with the real numbers: pixels → hidden neurons → outputs → softmax. |
| 📈 **Watch it learn** | Real backpropagation in the browser, starting from random weights, on 4,000 embedded MNIST digits and tested on 1,000 others. Live loss and accuracy charts. |
| 🎓 **Teach it** | Tell it what you drew. It runs five small SGD steps on that drawing and you see the weight tiles change. Undo and reset included. |
| 💡 **Why this answer** | Pixel attribution showing what pushed the answer up (orange) or down (blue), for the answer and a runner-up. |
| 🔬 **Under the hood** | Live feature maps from a high-accuracy CNN (an ensemble of 3 × 83,322 parameters) used as a second opinion, plus an occlusion "evidence" map. |
| 🔢 **Several digits** | Splits the canvas on gaps and reads each digit left to right, with detection boxes. |
| 🧪 **Tested, honestly** | Stress tests, a gallery of failures, a confusion matrix, confidence calibration and a list of what hasn't been measured. |

Also included: 20 real MNIST test digits to load, a minimum-confidence threshold (so it can answer "?"), shifted-copy voting, light and dark mode, keyboard shortcuts (`P` `E` `[` `]` `Ctrl+Z` `Enter`), and reduced-motion support.

## How it works

```
 your strokes ──► crop & center ──► 28×28 ──► 14×14 (196 inputs) ──► 24 tanh ──► 10 softmax ──► answer
                  (MNIST format)        │                                                          ▲
                                        └──► 3 × CNN ensemble (+ shifted copies) ──► second opinion ┘
```

1. **Capture**: strokes are drawn to a hidden ink layer. Colors and the page theme don't affect it.
2. **Normalize like MNIST**: crop to the ink, scale the longer side to 20 px, center the center of mass in a 28 × 28 field.
3. **Downsample**: average each 2 × 2 block into 196 inputs.
4. **Hidden layer**: 24 neurons, each with a weighted sum plus bias, passed through tanh.
5. **Output**: 10 scores, turned into probabilities by softmax.
6. **Learn**: backpropagate the error and nudge every weight. Done live in *Watch it learn* and *Teach it*.

| Network | Shape | Parameters | Role |
|---|---|---|---|
| **Visible network** | 196 → 24 → 10 (MLP) | 4,978 | The default answer. Small enough to draw completely. |
| **High-accuracy CNN** | 4 conv layers, ensemble of 3 | 83,322 each | Second opinion, or the answer if you select it |

All inference and training run in plain JavaScript. The weights are embedded in the page.

## Measured results

Tested on MNIST test digits after the same crop, resize and centering the page uses.

| | Clean | Much thicker strokes | Speckle noise |
|---|---|---|---|
| Visible network | **95.8%** | 84.1% | 59.4% |
| CNN ensemble + shifted copies | **99.6%** | 83.9% | 87.3% |
| CNN ensemble + stroke thinning | **99.6%** | **91.3%** | 87.4% |

The full stress table (9 conditions × 2,000 digits: shifts, thickness, rotation, slant, noise and more) is in [`docs/stress_results.json`](docs/stress_results.json) and on the page.

> **Not yet measured:** accuracy on real people drawing with a mouse, finger or stylus. Every figure above comes from scanned paper digits. You can help: see [Contributing](#contributing).

## Quick start

```bash
git clone https://github.com/engrfayyazhussainsahito/show-your-work.git
cd show-your-work
open index.html        # or just double-click it; no server needed
```

## Build from source

`index.html` is generated from `src/` and the trained weights in `out/`:

```bash
NC_ROOT=. python3 src/build.py
```

The build embeds the Latin subsets of the fonts as base64, so the page loads nothing from the web.

### Retrain the models

Requires `data/mnist.pkl.gz` (the classic 50k/10k/10k pickle), Python with NumPy and SciPy, and JAX + Optax for the CNN.

```bash
cd training
python3 train.py 1 20 ../out                                # CNN, run for seeds 1–3 (~1 h each on CPU)
python3 export.py                                           # CNN payload: float16 weights + metrics
python3 train_mlp.py 24 14 2 0.6 ../out/visible_net.npz     # visible network, with augmentation
python3 stress.py                                           # stress test
python3 export_mlp.py                                       # visible net + embedded data + gallery → out/net.json
```

## Project structure

```
├── index.html          # the built, self-contained app (open this)
├── src/
│   ├── template.html   # page markup and styles
│   ├── app.js          # UI, drawing, visualizations
│   ├── net.js          # MLP + CNN inference and training
│   ├── core.js         # preprocessing and shared math
│   └── build.py        # bundles everything into index.html
├── training/           # JAX/NumPy training, export and stress-test scripts
├── out/                # trained weights, logs, exported payloads
├── docs/               # stress results, testing notes, write-up
└── fonts/              # Geist, Geist Mono, Bricolage Grotesque (OFL)
```

## Privacy

- The drawing, the model and every computation stay in your browser tab.
- No network requests, no analytics, no account. It works offline.
- Feedback (Yes/No) is kept in memory for the current session only.

## Known limits

- Recognizes **0–9 only**. Letters still get a digit unless you set a minimum confidence.
- Touching or overlapping digits can't be split by the gap method.
- Handles about ±15° of tilt, but not rotated digits.
- Tested in **Chromium only**. Firefox, Safari and real touch devices are untested ([`docs/TESTING.md`](docs/TESTING.md)).
- The moving dots animate real values in the true order. Their speed and timing are only for display.

⚠️ This is a teaching demo. Don't use its results for decisions that matter.

## Contributing

The most useful contribution is **real handwriting data**:

1. Draw digits on the [live page](https://engrfayyazhussainsahito.github.io/show-your-work/#lab).
2. Press **Yes**, or choose the correct digit when it's wrong.
3. Press **Copy my labelled drawings** and paste the JSON into an issue.

Each drawing is exported as 28 × 28 pixel values with its true label and both networks' answers. Bug reports from Firefox, Safari or mobile are also very welcome.

## Credits

- **MNIST** dataset: Yann LeCun, Corinna Cortes, Christopher J.C. Burges
- **Fonts**: Geist & Geist Mono (Vercel), Bricolage Grotesque (Mathieu Triay), SIL OFL 1.1
- **Training**: JAX, Optax, NumPy, SciPy
- Inspired by Adam Harley's MNIST visualization, TensorFlow Playground and ConvNetJS

See [`CREDITS.md`](CREDITS.md).

## License

[MIT](LICENSE). Built by [Fayyaz Hussain Sahito](https://github.com/engrfayyazhussainsahito).

<div align="center">

**If it taught you something, consider giving it a ⭐**

</div>
