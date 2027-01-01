# Kuramoto Neural ODE: drawing images with coupled oscillators

[Unconventional AI](https://unconv.ai)'s [Un-0](https://github.com/unconv-ai/Un-0) generates
images with coupled oscillators, then uses a conventional neural network, the decoder, to turn
their final phases into pixels. My background is in physics, so the oscillators drew me in,
and they raised a question: **if the first step is already a differential equation, can the
second be one too?** This project replaces the decoder with a Neural ODE and measures what that
costs.

Both decoders are built from convolutions. What differs is how they use them:

- The **conventional decoder** (Un-0's) passes the phases once through a stack of different layers.
- The **Neural ODE decoder** (this project's) uses convolutions as the coupling in a differential
  equation, and integrates it in time with the same weights throughout.

For a gentler introduction with more of the reasoning, see the
[blog post](https://dustindnguyen.github.io/kuramoto-neural-ode/).

![Phases on a circle gather on two sides, line up as a grid, and drive a Neural ODE that draws an image](results/figures/hero.gif)

*Each dot is an oscillator, placed and colored by its phase. The final phases are laid out as a
grid, by the part of the image they feed, and drive the Neural ODE. These samples are hand-picked; typical ones are
[below](#how-it-works). [Sharper video](results/figures/hero.mp4).*

## Results

**It works, but at a clear cost in quality.** With the same training and about the same number of
parameters, the Neural ODE decoder draws the requested class almost as often as the conventional
one. Its FID is twice as high, and it needs over six times more arithmetic.

<!-- results:start -->
| Decoder | FID ↓ | Distance to real photos ↓ | Right class ↑ | Decoder params | Decoder multiply-adds |
| --- | --- | --- | --- | --- | --- |
| **Neural ODE decoder** (multiscale field) | 35.67 | 0.0193 | 92.4% | 160K | 222M |
| Conventional decoder, same training | 17.69 | 0.0150 | 93.5% | 158K | 34M |
| Un-0 as released (trained far longer) | 11.04 | 0.0087 | 97.4% | 158K | 34M |
<!-- results:end -->

*CIFAR-10, 50,000 generated images. "Distance" is the energy distance to unseen photos in DINOv2
feature space. "Right class" is how often a classifier fitted to real photos recognizes the class
that was asked for.*

On a regular computer, the conventional decoder is the better choice. There are two reasons to
explore continuous-time models anyway:

- **Analog hardware** can follow a differential equation without computing each step. If the decoder
  is one too, then in principle the whole generator could run there. That is not tested here.
- **Looped transformers**, which reuse one block to gain depth without adding parameters, are
  [increasingly successful](https://arxiv.org/abs/2502.05171). A residual loop has the form of an
  Euler step, so more loops are analogous to a longer integration. They share a risk too: running
  past the trained depth [can hurt](https://arxiv.org/abs/2610.14456), as it does
  [here](#training).

## How it works

**1. Oscillators (from Un-0).** 1,024 Kuramoto oscillators start at random phases and pull on each
other through learned couplings, while a class-dependent drive tells them what to draw:

```math
\frac{d\theta_i}{dt} = \omega_i + \sum_j K_{ij} \sin(\theta_j - \theta_i) + \mathrm{class\ drive}
```

**2. Neural ODE decoder (this project).** The final phases become a constant input $I$ to a field of
pixels $u$ that starts out blank. Each pixel decays toward rest and is coupled to its neighbors by
a learned convolution $W$:

```math
\tau \frac{du}{dt} = -u + W * \tanh(u) + b + I
```

There is no output network: the image is $\tanh(u)$ of three channels per pixel. The best version
couples four grids, from 4×4 to 32×32, that all evolve at once, with each driving the next finer
one. Both systems are integrated with explicit Euler.

![The Neural ODE integrating from a blank image to a car, a horse and a ship](results/figures/settling.png)

*The Neural ODE's integration, with time rescaled to 0–1. Not picked by eye: the classes were
chosen in advance, and these are the first test sample of each.*

## Training

Both decoders start from Un-0's trained oscillators and train for 4,000 steps with Un-0's loss,
which attracts generated images to real photos and repels them from each other. Gradients come from
standard backpropagation through every Euler step of both systems.

![Training curves of the Neural ODE decoder and the conventional decoder](results/figures/final_curves.png)

*Left: distance to real photos, for training and validation. Right: the loss, which rescales
itself at every step and so is a poor guide to quality.*

We chose the design by first training four Neural ODE decoders and the conventional one at two
learning rates, for 300 steps each:

![Parallel coordinates of the pilot runs](results/figures/parallel_coordinates.png)

*Each line is one run, from its settings on the left to its distance from real photos on the right,
where lower is better. Multiscale was the best Neural ODE, and every decoder did better at the
higher learning rate.*

<details>
<summary><b>How the model was chosen</b>: 10 pilot runs, a semifinal and a final</summary>

Each stage picks by validation distance only.

1. **Pilot:** four Neural ODE decoders and the conventional one, at two learning rates, 300 steps each.
2. **Semifinal:** the best three Neural ODE decoders and the conventional one, 1,000 steps each.
3. **Final:** the best Neural ODE decoder and the conventional one, 4,000 steps each.

![Pilot loss curves](results/figures/pilot_curves.png)

<!-- semifinal:start -->
| Decoder, after 1,000 steps | Distance to real photos ↓ | Right class ↑ |
| --- | --- | --- |
| Conventional decoder | 0.0245 | 93.2% |
| Multiscale field | 0.0376 | 87.8% |
| Wide field (32 units) | 0.0596 | 83.0% |
| Deep field (2-layer f) | 0.0723 | 70.9% |
<!-- semifinal:end -->

*Flat*, *deep* and *wide* work at full resolution only. Multiscale was ahead of them in every
stage, which suggests that building the image from coarse to fine matters.

</details>

<details>
<summary><b>Is it really an ODE?</b> Yes, but tuned to the solver it was trained with</summary>

![Error against number of steps for three methods, and quality against integration time](results/figures/integration.png)

The trained model, integrated in other ways without retraining. Euler, Heun and RK4 all converge
to the same solution, and Euler's error halves whenever the steps double, as theory predicts.
Quality does not follow: the exact solution scores about 16% worse than the 20 Euler steps used in
training. We backpropagate through the solver (no adjoint method), so the weights probably
adapted to its error. The image is also a snapshot rather than a steady state, and integrating for longer
degrades it.

Quality with Euler, over the same total time:

<!-- step-size:start -->
| Euler steps | 20 | 40 | 80 | 160 |
| --- | --- | --- | --- | --- |
| Distance to real photos | 0.0193 | 0.0205 | 0.0214 | 0.0219 |
<!-- step-size:end -->

</details>

<details>
<summary><b>Side by side with Un-0</b>: its decoder makes the image in one pass, ours integrates</summary>

![Un-0 and this project generating the same three classes](results/figures/pipeline.gif)

What each model would draw if its oscillators stopped early:

![Decoding every oscillator state](results/figures/formation.png)

</details>

<details>
<summary><b>A PyTorch bug found along the way</b>: silently wrong gradients on Apple GPUs</summary>

An early round produced photo-like textures that ignored the requested class. The cause was in
PyTorch on Apple GPUs: for `channels_last` inputs, `avg_pool2d` and `adaptive_avg_pool2d` return
correct values but wrong gradients. The loss matched the CPU to six digits while the gradients
were 30–110% off. [`pool_patches`](src/kuramoto_neural_ode/dino.py) avoids it, and
[a test](tests/test_dino.py) compares the gradients with the CPU. All results here are from after
the fix. In a separate check, PyTorch 2.11.0 and 2.12.1 were affected and 2.16.0 was not.

</details>

## Limitations

The main one is compute: everything was trained on a personal M2 Pro MacBook Pro with 16 GB of
memory, in about 22 hours.

| | Un-0 | Here |
| --- | --- | --- |
| Images generated per step | 2,048, all 10 classes | 256, from 4 random classes |
| Images generated over training | about 59 million | about 1 million |
| Training of the oscillators | from scratch | from Un-0's weights, at 0.1× the learning rate |

- **Short training, one seed per run.** Both decoders were still improving during the last 1,000
  steps, and small differences may not be meaningful.
- **The oscillators were pretrained with a conventional decoder**, which may favor that design.
- **Validation and test share photos**, with different starting phases. FID uses the training
  photos.

Compute does not explain the gap between the two decoders, which had the same budget. The next
step would be to train the oscillators and the Neural ODE together from scratch, and then to let
both evolve at the same time.

## Reproduce it

Needs Python 3.11 to 3.13, about 5 GB of disk space and, in practice, a GPU. Only tested on Apple
GPUs so far. Training resumes if interrupted.

```bash
make setup      # virtual environment with pinned dependencies
make test       # unit tests
make smoke      # the whole pipeline in miniature
make reproduce  # train, evaluate, and rebuild every figure and table here (about 22 hours)
```

Seeds, starting phases, data order and downloads are fixed, so runs on the same machine should
match closely. Settings are in [`configs/experiment.yaml`](configs/experiment.yaml) and raw curves
in [`results/runs`](results/runs). As a check, this code scores FID 11.04 for Un-0's released
model; its authors report 11.16.

```text
src/kuramoto_neural_ode/
  generator.py   Un-0's oscillators and conventional decoder
  readout.py     the Neural ODE decoders
  losses.py      the drifting loss, and the distance we plot
  dino.py        DINOv2 features and their gradients
  train.py       the three training stages
  evaluate.py    FID, step-size check, recordings for the animations
  integration.py other step sizes, solvers and durations for the trained model
  report.py      figures and the tables in this README
  hero.py        the animation at the top
```

## Credits and license

The idea of generating images with oscillators, the oscillator model and its weights, the original
decoder and the training recipe are all Unconventional AI's. This project adds the Neural ODE
decoder and the comparison. The loss is from
[Generative Modeling via Drifting](https://arxiv.org/abs/2602.04770), Neural ODEs are from
[Chen et al.](https://arxiv.org/abs/1806.07366), and features come from
[DINOv2](https://github.com/facebookresearch/dinov2). The code and figures were built
together with Claude Opus 5.6.

Code is [MIT](LICENSE), with parts adapted from [Un-0](https://github.com/unconv-ai/Un-0) (MIT).
Un-0's weights are CC-BY-NC-4.0, so neither they nor the models trained from them are included.

This is an independent, personal project. It is not affiliated with Unconventional AI, or with my
current employment at Palantir Technologies.
