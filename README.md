# TinyML Explorations

ECG beat classification and embedded inference using Python and C.

The ECG experiment compares three tree-based classifiers on the MIT-BIH Arrhythmia Database. Each model uses 24 features extracted from heartbeat waveforms and beat intervals. The two smaller classifiers are exported to C for use on microcontrollers.

## Results

| Model | Accuracy | Macro-F1 | Cortex-M4 .text |
|---|---:|---:|---:|
| Reference | 92.01% | 0.4146 | - |
| Edge | 82.95% | 0.4091 | 4,004 B |
| Tiny | 70.82% | 0.3242 | 300 B |

![Accuracy and macro-F1 against model node count](experiments/ecg-anomaly-detection/results/accuracy_vs_size.png)

The Edge random forest uses 3,296 nodes, compared with 283,328 in the reference model. Both are evaluated on the same held-out set of ECG recordings. Macro-F1 averages performance across beat classes; the code sizes above refer to the compiled classifier's `.text` section.

## Quick start

Python 3.11:

```bash
git clone https://github.com/bl4zeh3x/tinyml-explorations.git
cd tinyml-explorations/experiments/ecg-anomaly-detection
python -m pip install -r requirements.txt
python main.py
```

The first run downloads the MIT-BIH dataset. Metrics, figures and C classifiers are saved in `results/`.

## Embedded inference

The exported classifiers use a single C function:

```c
void score(double *input, double *output);
```

Pass 24 extracted features as input and an array of five doubles for the class scores. See the [C inference example](experiments/ecg-anomaly-detection/README.md#c-inference) for feature order, class mapping and compilation.

## Documentation

- [ECG experiment](experiments/ecg-anomaly-detection/README.md) - dataset, features, models, results and tests
- [Results](experiments/ecg-anomaly-detection/results/) - classification reports, plots and generated C
- [Deployment files](deployments/ecg-anomaly-detection/) - standalone C classifiers
- [Research paper](paper/paper.pdf) - methodology and analysis

Python · NumPy · SciPy · scikit-learn · WFDB · m2cgen · C99
