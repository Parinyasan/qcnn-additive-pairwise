# QCNN code

Code for the paper "When can additive and pairwise models replace quantum convolutional neural networks? The role of the input range" by Parinya Sanguansat and Supatta Viriyavisuthisakul, submitted to Neurocomputing.

## Install

Python 3.12. In this folder:

```bash
pip install -r requirements.txt
```

## Data

The data are public and are not part of this folder. We use 23 two-class data sets of the UCR Time Series Classification Archive (https://www.cs.ucr.edu/~eamonn/time_series_data_2018/):

Computers, DistalPhalanxOutlineCorrect, Earthquakes, ECG200, FordA, FordB, FreezerRegularTrain, GunPoint, GunPointAgeSpan, GunPointMaleVersusFemale, Ham, HandOutlines, Herring, ItalyPowerDemand, Lightning2, MiddlePhalanxOutlineCorrect, PhalangesOutlinesCorrect, ProximalPhalanxOutlineCorrect, SemgHandGenderCh2, Strawberry, Wafer, Wine, Yoga

`run_all.py` downloads them on the first run from https://timeseriesclassification.com and stores them in `data/` (about 400 MB). To load them by hand, download `https://timeseriesclassification.com/aeon-toolkit/<Name>.zip` for each name and put `<Name>_TRAIN.ts` and `<Name>_TEST.ts` in `data/<Name>/`.

## Run

Everything, on the CPU:

```bash
python run_all.py
```

The script downloads the data, trains the networks, repeats the analysis, and writes the numbers, tables, and result figures of the paper to `paper/`. Training runs that are stored in `results/` are not repeated. Delete `results/` to train again. The control with synthetic labels is included as results only, in `control/`.

Only the numbers, tables, and figures, from the stored results (this also downloads the data):

```bash
python run_all.py train paper
```
