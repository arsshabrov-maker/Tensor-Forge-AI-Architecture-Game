# ⚡ Tensor Forge: Visual AI Architecture Sandbox & PyTorch Game

**Author:** Arsenii Shabrov  
**Tech Stack:** Python, PyTorch, HTML5 Canvas, Scikit-Learn  

**Tensor Forge** is an open-source interactive engineering sandbox game where players **invent, wire, and benchmark novel neural network architectures** from scratch—and battle parameter-matched classical baselines (**Standard MLP**, **1D-CNN**, **ResNet**, and the final **Mixture-of-Experts (MoE) Boss**) in real time.

![Tensor Forge Gameplay](<img width="1420" height="764" alt="image" src="https://github.com/user-attachments/assets/2edbd4be-0339-4ba1-a72e-e01f71a2131f" />
)

---

## 🎮 Core Gameplay & Features

* **Heterogeneous Node Basis Constructor:** Mix and match standard `GELU` units with experimental physics- and geometry-inspired units on the same canvas—including **Activation-Free (`LINEAR`)**, **Conditional Gates (`<, >`)**, **Closed Triangle Contours**, **Superfluid He-4 Filters**, or **your own custom PyTorch formula (`torch.sin(z) + 0.5 * z`)**.
* **Directed & Undirected Edge Topologies:** Draw custom skip-connections across layers or switch to **Undirected Edges (Bidirectional Resonance)** where signals echo back and forth between nodes.
* **Custom Initialization & Signal Readout Rules:** Experiment with `Xavier`, `Kaiming`, `Orthogonal`, and `Zero-Residual` initialization, plus sparse signal readout rules (`Above Layer Mean`, `Top-50% Energy`, and `Energy Conservation α + (1 - α) = 1`).
* **Fair Parameter-Matched Arena (12 Levels + Custom `.CSV`):** Before every battle, the engine compiles your visual graph into a real **PyTorch `nn.Module`** and automatically constructs an opponent boss with the **exact same number of trainable parameters** across 12 challenges—from `XOR` and `Double Spiral` to `Titanic`, `Breast Cancer`, `WILDS OOD + 25% Outliers`, and `Catastrophic Forgetting (Split-Digits)`.
* **Novelty Evaluator, Achievements & One-Click PyTorch Export:** Earn scientific achievements for non-standard topologies (such as winning without any activation functions) and export your discovered architecture for research or open-source sharing.

---

## 🚀 Quick Start

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com
   cd Tensor-Forge-AI-Architecture-Game
   pip install -r requirements.txt
   ```

2. **Launch the game in your browser:**
   ```bash
   python tensor_forge_game.py
   ```
   The local PyTorch simulation server will start and automatically open `http://127.0.0.1:8080`.

---

## 💡 Community Ideas & Contributions

Have an idea for a new neuron basis, local learning rule (without backpropagation), or scientific benchmark dataset?
* Open a **GitHub Issue** or **Discussion** in this repository!
* Or use the built-in **Feedback / Idea** button inside the game to save new mechanics proposals.
