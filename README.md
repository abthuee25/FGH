# FGH: Fusion Graph Neural Network with Hyperbolic Geometry

FGH (Fusion Graph with Hyperbolic geometry) is a graph neural network model based on hyperbolic geometry for graph classification tasks. The model combines hyperbolic geometric embeddings with graph neural networks to better capture hierarchical relationships in graph structures.

## Project Structure

```text
FGH/
├── fgh_model.py              # Main FGH model file
├── hg_layer.py               # Hyperbolic graph convolution layer implementation
├── fusion_graph_generation.py # Fusion graph generation tool (AST/CFG/DDG)
├── train.py                  # Model training script
├── stats_analysis.py         # Statistical significance analysis tool
└── README.md                 # Project documentation
```

## Requirements

- Python >= 3.7
- PyTorch >= 1.8.0
- CUDA (optional, for GPU acceleration)

## Installation

### 1. Install PyTorch

Install the appropriate version from the [PyTorch website](https://pytorch.org/) according to your system configuration:

```bash
# CPU version
pip install torch torchvision torchaudio

# GPU version (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Install Other Dependencies

```bash
pip install torch-geometric
pip install geoopt
pip install networkx
pip install numpy
pip install scipy
pip install scikit-learn
pip install matplotlib
```

### 3. One-Command Installation (Recommended)

Install using the requirements file:

```bash
pip install -r requirements.txt
```

## Usage

### Model Training

#### Basic Training

Train the model with default parameters:

```bash
python train.py
```

#### Custom Parameter Training

```bash
python train.py \
    --epochs 100 \
    --batch_size 32 \
    --lr 0.001 \
    --hidden_dim 256 \
    --layers 3 \
    --input_dim 768 \
    --output_dir results \
    --runs 5 \
    --seed_base 2024
```

#### Hyperparameter Scanning

Scan different curvature parameter `c` values:

```bash
python train.py \
    --scan_c "1.0,2.0,3.0,3.5,4.0,5.0" \
    --epochs 100 \
    --runs 5 \
    --output_dir results
```

#### Training Parameter Description

- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--hidden_dim`: Hidden layer dimension (default: 256)
- `--layers`: Number of graph convolution layers (default: 3)
- `--input_dim`: Input feature dimension (default: 768)
- `--scan_c`: Comma-separated list of curvature parameter c values (default: 3.5)
- `--output_dir`: Output directory for results (default: results)
- `--runs`: Number of repeated runs (default: 5)
- `--seed_base`: Base value for random seed (default: 2024)
- `--method_name`: Method name (default: FGH)

### Statistical Significance Analysis

Use `stats_analysis.py` to perform statistical significance analysis on experimental results:

```bash
python stats_analysis.py \
    --group_a results/group_a_results.csv \
    --group_b results/group_b_results.csv \
    --metric best_val_acc \
    --method_a FGH \
    --method_b Baseline \
    --c_a 3.5 \
    --c_b 1.0
```

#### Statistical Analysis Parameter Description

- `--group_a`: CSV file path for group A results (required)
- `--group_b`: CSV file path for group B results (required)
- `--metric`: Metric column name to compare (default: best_val_acc)
- `--method_a`: Optional filter: method name for group A
- `--method_b`: Optional filter: method name for group B
- `--c_a`: Optional filter: curvature parameter c value for group A
- `--c_b`: Optional filter: curvature parameter c value for group B

### Fusion Graph Generation

Use `fusion_graph_generation.py` to generate fusion graphs from source code (requires Joern tool):

```python
from fusion_graph_generation import FusionGraphGenerator

# Initialize generator (requires Joern path)
generator = FusionGraphGenerator(joern_path="/path/to/joern")

# Analyze code and generate fusion graphs
graphs = generator.analyze_code("path/to/source_code")

# Build fusion graph
fusion_graph = generator.build_fusion_graph(
    graphs["AST"],
    graphs["CFG"],
    graphs["DDG"]
)
```


## Citation

If you use this project, please cite the relevant paper.

