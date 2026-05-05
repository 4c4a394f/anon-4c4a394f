# Joint Flow Matching

A Python library for Flow Matching and Joint Flow Matching generative models.

---

## Installation

### 1. Install PyTorch (required, user-specific)

Install PyTorch separately depending on your system.

PyTorch: PyTorch

Example (CPU version):

```bash
pip install torch torchvision
```

For CUDA or Apple Silicon builds, follow the official PyTorch installation instructions.

### 2. Install this package

Clone the repository and install in editable mode:

```bash
git clone <repo-url>
cd <repo_folder>
pip install -e .
```


## Running Examples

All example scripts are located in the examples/ directory.

Run an example:

```bash
python examples/spiral_example.py
```

Example scripts demonstrate how to:
* Construct velocity models (e.g., MLP or U-Net)
* Use Joint Flow Matching (JFM)
* Visualise training / sampling dynamics

## Project Structure

```bash
src/jfm/
    core implementation of Joint Flow Matching

examples/
    runnable demo scripts and experiments
```

