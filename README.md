# MRC IEEE Package

**Multi-Objective Resilient and Covert Communication Optimization in Cognitive Radio Networks**

This repository contains the complete source code and documentation for the study of the resilience-covertness trade-off in cognitive radio networks (CRNs) using multi-objective optimization and deep reinforcement learning.

## Repository Structure

```
mrc_ieee_package/
├── mrc_simulator.py       # Python simulator (NumPy-only DQN + NSGA-II)
├── mrc_kernel.c           # C reference kernel implementation
├── paper/
│   ├── en/                # IEEE-formatted paper (English)
│   │   └── main.tex
│   └── zh/                # IEEE-formatted paper (Chinese)
│       └── main.tex
├── pres/
│   ├── en/                # Beamer presentation (English)
│   │   └── slides.tex
│   └── zh/                # Beamer presentation (Chinese)
│       └── slides.tex
├── figures/               # Generated figures
├── README.md
└── .gitignore
```

## Requirements

- Python 3.8+ with numpy, matplotlib, scipy, scikit-learn
- C compiler (GCC) for kernel
- XeLaTeX + ctex + IEEEtran for paper compilation

## Usage

### Simulator

```bash
python mrc_simulator.py
```

Generates figures in `figures/` and prints method comparison results.

### C Kernel

```bash
gcc -O2 -lm -o mrc_kernel mrc_kernel.c
./mrc_kernel
```

### Compile Papers

```bash
# English
cd paper/en && xelatex main.tex && xelatex main.tex

# Chinese
cd paper/zh && xelatex main.tex && xelatex main.tex
```

### Compile Presentations

```bash
# English
cd pres/en && xelatex slides.tex

# Chinese
cd pres/zh && xelatex slides.tex
```

## System Model

- N_SU=8 secondary users, N_PU=3 primary users, N_CH=16 channels
- Path loss exponent $\alpha=3.5$, Rayleigh fading, 20 MHz BW
- Adversary: sweep jamming, reactive jamming, passive detection
- Resilience: normalized Shannon throughput under interference
- Covertness: $1 - P_d$ (detection probability by energy detector)

## Optimization Methods

| Method | Resilience | Covertness |
|--------|-----------|------------|
| Max Resilience | 1.000 | 0.057 |
| Max Covertness | 0.997 | 0.108 |
| Weighted Sum | 1.000 | 0.065 |
| Epsilon-Constraint | 0.994 | 0.128 |
| **NSGA-II Pareto** | **0.690** | **0.437** |

## DQN Agent

- 3-layer MLP (128, 64 neurons, ReLU), NumPy-only
- State: SINR per channel + active PUs + jamming + past metrics
- Reward: weighted combination of resilience and covertness
- Final performance: $\mathcal{R}=0.531$, $\mathcal{C}=0.363$

## License

MIT
