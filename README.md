# Quantum Interference Transformer (QIT)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21831269.svg)](https://doi.org/10.5281/zenodo.21831269)

A fully quantum sequence architecture where attention emerges from amplitude interference and entanglement rather than classical dot-product similarity.

> **Central claim:** sequence intelligence can emerge from interference dynamics instead of classical attention matrices.

**Status:** QIT-0 published; **QIT-1 preliminary** shipped in code **v0.2.0** / paper **v0.3** — default `6×3=18` qubits (5/5 seeds).  
**Paper:** [doi.org/10.5281/zenodo.21831269](https://doi.org/10.5281/zenodo.21831269)

---

## Documentation

| Document | Description |
|----------|-------------|
| [Working paper (Zenodo)](https://doi.org/10.5281/zenodo.21831269) | Architecture, experiments, ablations, and limitations |
| [Blueprint](QIT_Research_Blueprint.md) | Original research concept and roadmap |

---

## Results at a Glance

Benchmark: 4-bit parity memorisation (all 16 inputs), Adam lr=0.05, **5 random seeds**. Full details in the [working paper](https://doi.org/10.5281/zenodo.21831269).

| Model | Params | Conv. epochs (mean±std) | Seeds converging |
|-------|--------|-------------------------|------------------|
| **QIT-0** | **78** | **6.2±1.7** | **5/5** |
| MLP | 94 | 31.7±4.1 | 3/5 |
| GRU | 110 | 34.5±5.5 | 2/5 |
| Transformer | 206 | DNF (200 ep.) | 0/5 |

QIT-0 is the only model that converges reliably on this protocol. Per-epoch wall-clock is higher under classical simulation of the quantum circuit; see the paper for timing and caveats.

---

## Quick Start

### macOS / Linux

#### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### 2. Clone and set up the environment

```bash
git clone https://github.com/MihailStancescu/qit.git
cd qit
uv sync          # creates .venv and installs all dependencies
```

#### 3. Train QIT-0 or QIT-1 on the parity task

```bash
uv run python experiments/train_qit0.py                          # QIT-0 (8q)
uv run python experiments/train_qit1.py --profile smoke          # QIT-1 fast (12q)
uv run python experiments/train_qit1.py --profile qit1           # QIT-1 default (18q)
uv run python experiments/train_qit1.py --print-resource-estimate
```

#### 4. Run the full benchmark

```bash
uv run python benchmarks/compare.py
```

#### 5. Launch the Train UI

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

---

### Windows

#### 1. Install uv

Open **PowerShell** and run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then restart PowerShell so `uv` is on your PATH.

#### 2. Clone and set up the environment

```powershell
git clone https://github.com/MihailStancescu/qit.git
cd qit
uv sync
```

#### 3. Train QIT-0 or QIT-1 on the parity task

```powershell
uv run python experiments/train_qit0.py
uv run python experiments/train_qit1.py --profile smoke
uv run python experiments/train_qit1.py --profile qit1
uv run python experiments/train_qit1.py --profile stress   # 24q — needs ~48 GB RAM
uv run python experiments/train_qit1.py --print-resource-estimate
```

#### 4. Run the full benchmark

```powershell
uv run python benchmarks/compare.py
```

#### 5. Launch the Train UI

```powershell
uv run uvicorn app.main:app --reload --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

> **Note:** Prefer `pennylane-lightning` (`lightning.qubit` + adjoint) when installed; otherwise falls back to `default.qubit`. GPU Lightning needs CUDA compute ≥ 7.0.

---

### Expected output (parity task)

```
QIT-0  |  Parity Task
  qubits : 4 tokens × 2 qubits = 8 total
  layers : 2
  ...
Epoch  Train Loss  Train Acc  Test Loss  Test Acc    LR   Time
    1      0.68       0.50       0.95      0.50    0.05   0.2s
   ...
   17      0.23       1.00       0.57      1.00    0.025  0.1s

Target accuracy 95% reached — stopping at epoch 17.
```

Results (loss/accuracy curves + epoch timing) are saved to `results/qit0_parity.png`.

Dependencies installed: `pennylane`, `torch`, `numpy`, `matplotlib`, `scikit-learn`, `fastapi`, `uvicorn`.

---

## Train App (Web UI)

The train app is a FastAPI web server with a browser UI for uploading a text corpus, launching training jobs, watching live progress, and generating text from the trained model.

### Start the server

**macOS / Linux:**
```bash
uv run uvicorn app.main:app --reload --port 8000
```

**Windows (PowerShell):**
```powershell
uv run uvicorn app.main:app --reload --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

### Workflow

1. **Upload a corpus** — paste text directly or upload a `.txt` file (streaming upload, no size limit).
2. **Optionally upload a validation file** — a separate `.valid.txt`; if omitted, 10% of the corpus is held out automatically.
3. **Configure training** — set context length, qubits per token, layers, epochs, learning rate, and batch size.
4. **Start training** — progress streams live to the browser (loss, perplexity, bits-per-character, and generated text samples).
5. **Generate text** — once training completes, send a prompt to the `/api/generate` endpoint directly from the UI.

### Train from the command line instead

```bash
# Built-in demo corpus (short fairy-tale text)
uv run python experiments/train_charlm.py

# Your own corpus
uv run python experiments/train_charlm.py --corpus path/to/corpus.txt

# With a separate validation file and custom settings
uv run python experiments/train_charlm.py \
  --corpus path/to/train.txt \
  --valid  path/to/valid.txt \
  --ctx_len 8 --epochs 80 --lr 0.03
```

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--corpus` | built-in demo | Path to training `.txt` file |
| `--valid` | — | Path to validation `.txt` (overrides 90/10 split) |
| `--ctx_len` | 6 | Context window = number of input tokens |
| `--n_qubits_per_token` | 2 | Qubits per character |
| `--n_layers` | 2 | Quantum attention depth |
| `--epochs` | 60 | Training epochs |
| `--lr` | 0.05 | Adam learning rate |
| `--batch_size` | 8 | Batch size |
| `--temperature` | 0.8 | Sampling temperature for text generation |

Outputs are written to `results/`: checkpoint (`qitlm_checkpoint.pt`), JSON metrics (`qitlm_charlm.json`), and a loss/perplexity plot (`qitlm_charlm.png`).

---

## Project Structure

```
qit/
│
├── qit/                        Core package
│   ├── model.py                QIT — full pipeline (Embedding → QIA → Decoder)
│   ├── measurement.py          ClassicalDecoder — quantum→classical boundary
│   ├── attention/
│   │   └── interference.py     QuantumInterferenceAttention (nn.Module)
│   ├── encoding/               Token → qubit state
│   │   ├── angle.py            RY(x) per qubit          ← default
│   │   ├── phase.py            H + RZ(x) per qubit
│   │   ├── amplitude.py        AmplitudeEmbedding
│   │   └── basis.py            BasisEmbedding (integers)
│   └── layers/                 Quantum circuit subroutines
│       ├── entangle.py         u_entangle — ring CNOT across token registers
│       ├── mix.py              u_mix — BasicEntanglerLayers
│       └── memory.py           u_memory — per-qubit Rot (residual, future use)
│
├── tasks/
│   └── parity.py               ParityDataset + loader factories
│
├── baselines/                  Classical comparison models
│   ├── mlp.py                  MLP (94 params)
│   ├── rnn.py                  GRU (110 params)
│   └── transformer.py          Transformer (206 params)
│
├── experiments/
│   ├── train_qit0.py           QIT-0 training script (8q)
│   ├── train_qit1.py           QIT-1 profiles: smoke / qit1 / stress
│   └── grad_variance_qit1.py   Gradient-variance probe at QIT-1 scale
│
├── benchmarks/
│   └── compare.py              QIT-0 vs all baselines
│
├── scripts/
│   └── plot_qit1_figures.py    Regenerate QIT-1 summary figures from results/
│
├── results/                    Experiment outputs (tracked when cited)
│   ├── qit0_parity.png
│   ├── qit1_<profile>_parity*.json/png
│   ├── qit1_18q_*.png          QIT-1 paper summary figures
│   ├── qit1_stress_wallclock_probe.json
│   └── benchmark.png
│
├── paper/
│   ├── QIT_paper_draft.md      Research paper draft
│   └── QIT_engineer_guide.md   SE-perspective learning guide
│
├── diagrams/                   Architecture diagrams (planned)
├── notebooks/                  Analysis notebooks (planned)
└── pyproject.toml
```

---

## Architecture

```
Classical Tokens
      ↓
nn.Embedding  →  tanh(·) × π  →  angle features
      ↓
QuantumInterferenceAttention
  ├── Angle Encoding      RY(xᵢ) per qubit
  ├── U_entangle          ring CNOT across token registers
  ├── U_attention         StronglyEntanglingLayers (learned interference)
  └── U_mix               BasicEntanglerLayers
      ↓  ⟨Zᵢ⟩ × 8 qubits
ClassicalDecoder  →  logits
```

**U_QIT(θ) = U_mix · U_attention · U_entangle**

Parameter budget for default QIT-0 (4 tokens × 2 qubits, 2 layers):

| Component | Parameters |
|-----------|-----------|
| Embedding | 4 |
| U_attention (weights_attention) | 48 |
| U_mix (weights_mix) | 8 |
| ClassicalDecoder | 18 |
| **Total** | **78** |

---

## Using the Model Directly

```python
from qit import QIT
import torch

model = QIT(
    vocab_size=2,
    n_classes=2,
    n_tokens=4,
    n_qubits_per_token=2,
    n_layers=2,
)

# token_ids: (batch, n_tokens) — integer indices
token_ids = torch.randint(0, 2, (8, 4))
logits = model(token_ids)   # (8, 2)
```

Inspect the circuit:

```python
print(model.attention.draw())
```

```
0: ──RY(·)─╭●──────╭X─╭StronglyEntanglingLayers─╭BasicEntanglerLayers─┤ ⟨Z⟩
1: ──RY(·)─│───────│──├StronglyEntanglingLayers─├BasicEntanglerLayers─┤ ⟨Z⟩
2: ──RY(·)─╰X─╭●───│──├StronglyEntanglingLayers─├BasicEntanglerLayers─┤ ⟨Z⟩
...
```

---

## Configuring a Training Run

Edit the `Config` dataclass at the top of `experiments/train_qit0.py`:

```python
@dataclass
class Config:
    n_tokens: int = 4          # sequence length
    n_qubits_per_token: int = 2
    n_layers: int = 2          # attention depth
    epochs: int = 40
    lr: float = 0.05
    target_acc: float = 0.95   # early-stop threshold
    full_dataset: bool = True  # use all 16 parity inputs
```

---

## Tech Stack

| Tool | Version | Role |
|------|---------|------|
| [PennyLane](https://pennylane.ai) | 0.45 | Quantum circuit definition, autodiff |
| [PyTorch](https://pytorch.org) | 2.12 | Classical layers, optimiser |
| [uv](https://docs.astral.sh/uv/) | 0.11 | Package management |
| Python | 3.11 | Runtime |

Quantum backend: auto-selects `lightning.qubit` + adjoint when available, else `default.qubit`. Real devices via `qiskit.ibm` / `quantinuum.qpu` remain future work.

---

## QIT-1 dual-machine profiles

| Profile | tokens × qubits/token | Layers | Role |
|---------|----------------------|--------|------|
| `smoke` | 6×2 = 12 | 2 | CI / fast iteration (Mac OK) |
| `qit1` (default) | 6×3 = 18 | 3 | Ship target |
| `stress` | 8×3 = 24 | 3 | Higher-RAM Windows (~48 GB) |

```bash
uv run python experiments/train_qit1.py --profile qit1 --seeds 5
uv run python experiments/grad_variance_qit1.py --profile qit1
uv run python experiments/train_qit1.py --print-resource-estimate
```

**Guidance:** Mac (~24 GB) → `smoke` / `qit1`. **`stress` (24q)** fits in ~48–51 GB RAM but is wall-clock gated (~1.3 h/batch under serial Lightning; see `results/qit1_stress_wallclock_probe.json`) — not a practical multi-epoch overnight run. **`8×4=32` is gated** — statevector alone is ~69 GB. Scripts warn / refuse when total qubits ≥ 28 or the statevector exceeds available RAM.

---

## Roadmap

- [x] QIT-0: encoding, interference attention, parity benchmark
- [x] QIT-1 preliminary (code **v0.2.0** / paper **v0.3**): 6×3=18q multi-seed train, gradient-variance, 24q wall-clock probe, summary figures
- [ ] QIT-1 complete: multi-seed classical baselines (MLP / GRU / Transformer) at `n_tokens=6`
- [ ] Ablation: remove u_entangle; compare CNOT topologies (ring vs star vs linear)
- [ ] Tasks beyond parity: XOR patterns, sequence reversal, modular arithmetic
- [ ] Interference visualisation: amplitude distributions before/after attention
- [ ] Real hardware: IBM Q / Quantinuum via cloud API
- [ ] Scaling laws: parameter efficiency vs sequence length

### Differentiation track (during / after QIT-1)

Hardens the claim *holistic VQC interference ≠ pairwise / quantum-inspired scoring*
against Q-Interference, Quixer, SASQuaTCh, holographic/PRISM, entanglement-entropy attention, QSANN:

- [ ] Related-work contrast in the paper (name the cousins; one-line: they keep/quantise scores, QIT abandons the matrix); watch naming collision with classical “Q-Interference”
- [ ] Classical interference baseline (phase-aware / complex mixer) on the same tasks + param budgets
- [ ] Non-phase-aligned tasks + one pre-registered no-advantage control (parity stays the demo, not the only headline)
- [ ] Falsify “holistic”: pairwise classical matched-params curve and/or kill-entanglement ablations
- [ ] Primary metric = sample efficiency; optional classical complex-amp sim of the exact QIT circuit
- [ ] Short theory note: when the QIT feature map should / should not help (kernel / effective dimension)

---

## Versions

| Component | Version | Notes |
|-----------|---------|--------|
| **Code** (`pyproject.toml`) | **0.2.0** | QIT-1 train/grad-var scripts, profiles, cited `results/` |
| **Working paper** (Zenodo) | **0.3** | Preliminary QIT-1 §7.1 addendum; concept DOI [10.5281/zenodo.21831269](https://doi.org/10.5281/zenodo.21831269) |
| QIT-0 paper baseline | 0.2 | Prior Zenodo release (4-bit parity multi-seed tables) |

---

*Author: Mihail Stancescu — QIT-0 / QIT-1, 2026*
