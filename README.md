# QCNN code

Code for the paper "When can additive and pairwise models replace quantum convolutional neural networks? The role of the input range" by Parinya Sanguansat and Supatta Viriyavisuthisakul, submitted to Neurocomputing.

## Install

Python 3.12. In this folder:

```bash
pip install -r requirements.txt
```

## Run

Everything, on the CPU:

```bash
python run_all.py
```

The script downloads the UCR data to `data/`, trains the networks, repeats the analysis, and writes the numbers, tables, and result figures of the paper to `paper/`. Training runs that are stored in `results/` are not repeated. Delete `results/` to train again. The control with synthetic labels is included as results only, in `control/`.

Only the numbers, tables, and figures, from the stored results (this also downloads the data):

```bash
python run_all.py train paper
```
