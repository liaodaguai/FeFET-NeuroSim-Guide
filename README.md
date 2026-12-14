# FeFET-NeuroSim-Guide

> Exploring ferroelectric device research through AI-assisted learning and scientific computing with Codex.

**AI Assistant:** OpenAI Codex · **Simulator:** MLP NeuroSim V3.0 · **Dataset:** MNIST · **Status:** Ongoing Research & Learning

This project documents my exploration of ferroelectric devices, neuromorphic computing, and hardware-aware neural network simulation through AI-assisted learning with OpenAI Codex.

The goal is to explore how AI coding assistants can support scientific research, from understanding device physics and analyzing experimental data to interpreting open-source code, extracting device parameters, and performing neural network simulations.

Rather than developing a new simulator, this repository serves as an open research and learning record, sharing practical methodologies, technical insights, and lessons learned along the way.

I hope this project provides a useful reference for researchers and students interested in ferroelectric devices, emerging memory technologies, neuromorphic computing, and AI-assisted scientific research.

## Contents

- [Workflow overview](#1-overview)
- [FeFET synaptic characterization](#2-fefet-synaptic-characterization)
- [Device parameter extraction](#3-extract-device-parameters)
- [NeuroSim configuration](#4-configure-neurosim)
- [Running and validating a simulation](#5-run-and-validate)
- [Interpreting the results](#6-interpret-results-responsibly)
- [NeuroSim simulation results](#7-neurosim-simulation-results)
- [References](#8-further-reading)

## 1. Overview

```mermaid
flowchart TD
    A[FeFET measurements or published device data] --> B[Extract LTP and LTD conductance curves]
    B --> C[Extract conductance range, update nonlinearity and variation]
    C --> D[Map parameters to NeuroSim device model]
    D --> E[Validate modeled conductance curves]
    E --> F[Hardware-aware MNIST training]
    F --> G[Analyze accuracy and limitations]
```

Two possible starting points are supported by this workflow:

- **Measurement-based:** characterize a FeFET and extract parameters from its measured conductance trajectories.
- **Literature-based:** use published device data to learn the simulation workflow before collecting your own measurements. Clearly identify reported quantities, extracted parameters and assumptions.

## 2. FeFET synaptic characterization

The channel conductance of a FeFET can represent an analog synaptic weight. Long-term potentiation (LTP) increases conductance, while long-term depression (LTD) decreases it. The required gate-pulse polarity depends on the device and must be established experimentally.

### 2.1 Pulse schemes

| Scheme | Pulse amplitude | Pulse width |
| --- | --- | --- |
| Identical pulses | Fixed | Fixed |
| Amplitude modulation | Varies | Fixed |
| Width modulation | Fixed | Varies |

```text
Identical:     ┌─┐   ┌─┐   ┌─┐
           ────┘ └───┘ └───┘ └────
Width:         ┌┐    ┌──┐   ┌────┐
           ────┘└────┘  └───┘    └─
Amplitude:                    ┌─┐
                       ┌─┐    │ │
                ┌─┐    │ │    │ │
           ─────┘ └────┘ └────┘ └─
```

Schematic write pulses only; read operations are omitted. Amplitudes, widths and polarities must be chosen for the device under test.

A typical measurement sequence is:

```text
Initialize -> Read G(0)
  -> [LTP pulse -> Read] x N_LTP
  -> [LTD pulse -> Read] x N_LTD
  -> Repeat if cycling statistics are required
```

Do not reset the device between individual update pulses: the accumulation of conductance changes is the quantity of interest. Use a consistent initial state for independently compared pulse conditions.

### 2.2 Extract conductance

After each write pulse, read the device at a fixed gate bias and a fixed, small drain bias. Alternatively, acquire a validated, non-disturbing transfer curve and interpolate the current at the selected gate read voltage.

$$G_n = \frac{I_{D,n}(V_{G,read}, V_{DS,read})}{V_{DS,read}}$$

Keep the read bias, write-to-read delay and measurement conditions consistent within an LTP/LTD cycle. Validate that repeated reads do not appreciably change the stored state. The quantities `Gmax` and `Gmin` refer to the conductance range of the update trajectory at a common read point, not the extrema of an individual transfer curve.

For a literature-based study, start from a published LTP/LTD curve or explicitly reported conductance values instead of generating fictitious experimental measurements.

## 3. Extract device parameters

| Quantity | Meaning | Example field in MLP NeuroSim V3.0 |
| --- | --- | --- |
| Gmax | Maximum conductance (S) | `maxConductance` |
| Gmin | Minimum conductance (S) | `minConductance` |
| LTP update resolution | Model-defined update levels | `maxNumLevelLTP` |
| LTD update resolution | Model-defined update levels | `maxNumLevelLTD` |
| LTP nonlinearity | Model-specific input | `NL_LTP` |
| LTD nonlinearity | Model-specific input | `NL_LTD` |
| Device-to-device variation | Variation in the nonlinearity model | `sigmaDtoD` |
| Cycle-to-cycle variation | Update noise in conductance units | `sigmaCtoC` |

The conductance ratio is `Gmax / Gmin`, provided `Gmin` is positive and reliably measurable. The number of applied pulses is not necessarily the number of distinguishable conductance levels.

### 3.1 Nonlinearity: fit the curve, not just the reported number

One possible normalized fitting function is

$$h(x;k)=\frac{1-e^{-kx}}{1-e^{-k}},\qquad G(x)=G_{min}+(G_{max}-G_{min})h(x;k).$$

For LTP, the normalized coordinate can increase from 0 to 1; for LTD, it can decrease from 1 to 0. The linear limit is $h(x;0)=x$.

**Important:** the fitted parameter in this expression is not automatically the `NL_LTP` or `NL_LTD` expected by NeuroSim. The MLP implementation maps its NL input to a curve parameter using `getParamA()` and the configured update levels. Compare definitions, signs, units and endpoint conventions against the exact source revision you use. Generate the simulator's predicted LTP/LTD curves and compare them with the input data before training.

### 3.2 Variation and noise

- Device-to-device (D2D): fit multiple nominally identical devices and evaluate their parameter distribution.
- Cycle-to-cycle (C2C): quantify random update increments at comparable conductance states across repeated cycles, separating drift and read noise when possible.
- If a paper does not report variation, label the chosen simulation values as assumptions. Zero variation is an idealization, not evidence that the physical device has no variation.

Check the source code for the model's normalization of C2C and D2D. In the configuration discussed here, a normalized C2C factor is multiplied by the conductance span to obtain the absolute conductance-noise parameter.

## 4. Configure NeuroSim

Use the original project: [MLP NeuroSim V3.0](https://github.com/neurosim/MLP_NeuroSim_V3.0).

Follow the upstream instructions to obtain the source and dataset and build the executable. Record the source revision and any local modifications. This guide intentionally does not prescribe a particular Windows shell, server, CPU count, job scheduler or local directory structure.

| Source file | Purpose |
| --- | --- |
| `Cell.cpp` / `Cell.h` | Device conductance, nonlinearity, variation and read/write models |
| `Param.cpp` / `Param.h` | Network and training parameters, hardware simulation settings |
| `formula.cpp` / `formula.h` | Nonlinear update formulas and parameter mapping |
| `main.cpp` | Device initialization and training/testing control |
| `Train.cpp` / `Test.cpp` | Training and evaluation |

Verify these locations in the source revision being used. Select the intended device class (e.g., `RealDevice` in both layers for the parameterized analog-device workflow), and confirm the active FeFET and hardware training settings. Do not confuse a simulator's circuit read voltage with the gate voltage used to extract measured device conductance.

### 4.1 Illustrative literature-based parameter set

The following example uses the FST device parameters recorded from Park et al., *Nano Convergence* (2026), Fig. 9(c), in the author's working notes. Check the original publication and the model conventions before using these numbers in a quantitative reproduction.

| Parameter | Example input |
| --- | ---: |
| Maximum conductance | 35 µS (`35e-6` S) |
| Minimum conductance | 0.38 µS (`0.38e-6` S) |
| LTP NL | 0.36 |
| LTD NL | -0.42 |
| LTP / LTD update levels | 50 / 50 |
| D2D factor | 0.12 |
| Normalized C2C factor | 0.01 |

This is an illustrative subset of device inputs, not a complete configuration file. Check the remaining read/write and hardware parameters as well as the mapping of variation terms. These values are not measurements of the author's own FeFETs.

The two quantities in microSiemens must be converted to Siemens in C++. For the normalized C2C factor above, the corresponding absolute noise scale is `0.01 * (35e-6 - 0.38e-6) = 3.462e-7 S`, subject to the implementation's noise convention.

The following is an illustrative mapping of the eight fields, not a standalone program. Locate the active assignments in the `RealDevice` constructor, preserve their required order and check for later overrides:

```cpp
maxConductance = 35e-6;
minConductance = 0.38e-6;
maxNumLevelLTP = 50;
maxNumLevelLTD = 50;
NL_LTP = 0.36;
NL_LTD = -0.42;
sigmaDtoD = 0.12;
sigmaCtoC = 0.01 * (maxConductance - minConductance);
```

### 4.2 An example training configuration

| Setting | Example |
| --- | --- |
| Dataset | MNIST |
| Network | 400–100–10 MLP |
| Training samples per epoch | 8,000 |
| Batch size | 1 |
| Optimizer | SGD |
| Epochs | 30 |
| Evaluation interval | 1 epoch |

Keep the network, optimization, hardware simulation settings and noise assumptions consistent when comparing device parameter sets. This example is not the same network or dataset used in the cited FST paper (VGG-8/CIFAR-10), so it is a separate benchmark rather than an exact reproduction.

## 5. Run and validate

1. Build the upstream simulator and establish a working baseline.
2. Save the baseline configuration and use a separate configuration or source copy for each device.
3. Set the device parameters and verify that the modeled LTP/LTD curves match the intended conductance range and update behavior.
4. Check the active hardware training and testing settings, then run a short test before a longer training job.
5. Save the configuration, software revision, compiler information, random seed policy, thread count and training log.
6. Extract evaluation accuracy for each epoch and plot it without inventing a missing epoch-zero value.
7. For a quantitative comparison, repeat with independent random seeds and report uncertainty. Verify that parallel execution and random-number handling do not introduce unintended differences.

Local execution and HPC batch submission are alternative ways of running the same workflow. Resource requests and commands depend on the available system. More threads do not necessarily mean faster or more reproducible training.

### 5.1 Plot accuracy from a training log

For portability, save the evaluated epoch and accuracy (in percent) to a CSV file named `accuracy.csv`, using the columns `epoch,accuracy_percent`. The extraction method depends on the simulator revision and its log format. Then use this optional Python example (requires pandas and matplotlib):

```python
import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv("accuracy.csv").sort_values("epoch")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(results["epoch"], results["accuracy_percent"], marker="o", ms=3)
ax.set(xlabel="Epoch", ylabel="Test accuracy (%)", ylim=(0, 100))
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig("accuracy.png", dpi=200)
plt.show()
```

Use only actual logged observations. This snippet is a generic post-processing example, not a supplied training result or a verified parser for all NeuroSim versions.

## 6. Interpret results responsibly

A larger memory window or a higher conductance ratio does not by itself guarantee higher recognition accuracy. Nonlinear and asymmetric updates, finite update resolution, device variation and write noise can all affect learning. When multiple parameters change simultaneously, accuracy alone cannot identify a causal device mechanism.

Report whether accuracy is from hardware-aware training, inference with fixed weights, or an ideal software baseline. Keep these scenarios separate. Distinguish a single-run accuracy curve from statistics across independent runs. Energy, latency and area estimates require additional physical-model calibration and are outside the scope of this introductory guide.

## 7. NeuroSim Simulation Results

### 7.1 Comparison of Five FeFET Device Configurations

![Five FeFET device configurations](assets/FeFET_five_device_accuracy.png)

[CSV data](assets/FeFET_five_device_accuracy.csv) | [SVG figure](assets/FeFET_five_device_accuracy.svg)

### 7.2 Park et al. (2025)

![Park 2025 simulation results](assets/Park2025_16CPU_accuracy.png)

[CSV data](assets/Park2025_16CPU_accuracy.csv) | [SVG figure](assets/Park2025_16CPU_accuracy.svg)

### 7.3 Park et al. (2026)

![Park 2026 simulation results](assets/Park2026_REF_FST_accuracy.png)

[CSV data](assets/Park2026_REF_FST_accuracy.csv) | [SVG figure](assets/Park2026_REF_FST_accuracy.svg)

> These preliminary simulation results were obtained using published FeFET device parameters and MLP NeuroSim V3.0 with the assistance of OpenAI Codex. These are single-run simulations, not measurements of my own fabricated FeFETs or strict reproductions of the original publications. Some device-model inputs and noise settings are assumptions; the nonlinearity mapping for the 2025 parameter sets has not been fully validated.

## 8. Further reading

- Q. Zheng et al., "Synaptic Weight Cell Enabled by Ferroelectric FETs With Gate Side Charge Injection," *IEEE Electron Device Letters* (2025). [DOI](https://doi.org/10.1109/LED.2025.3566673)
- J. Park et al., "Grain size engineering via a Hf0.5Zr0.5O2 seed layer for FeFET memory and synaptic devices," *Nanoscale* (2025). [DOI](https://doi.org/10.1039/D4NR05381H)
- K. Park et al., "Fluorine surface engineering for Vt control and memory window boost in HZO FeFET toward high-performance, energy-efficient in-memory computing," *Nano Convergence* (2026). [DOI](https://doi.org/10.1186/s40580-026-00573-x)
- J. Park et al., "Quantized Analog Inference Hardware Enabled by MoS₂–Hf₁₋ₓZrₓO₂ FeFET Synapses," *Advanced Science* (2026). [DOI](https://doi.org/10.1002/advs.78366)
- [MLP NeuroSim V3.0](https://github.com/neurosim/MLP_NeuroSim_V3.0) — upstream simulator and documentation.

## Acknowledgments and attribution

NeuroSim is developed and maintained by its original contributors. This independent guide is intended to help researchers understand the device-to-network workflow. Please cite the original simulator and the device papers when using their methods or parameters. Refer to the upstream project for its source-code terms.

## Project status

Initial educational guide. It does not redistribute NeuroSim source code, datasets, published figures or unpublished device measurements. The workflow is informed by preliminary literature-parameter simulations; a fully portable, independently verified reproduction package is not yet provided.
