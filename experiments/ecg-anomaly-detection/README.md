# ECG Beat Classification

Classifies individual heartbeats from the MIT-BIH Arrhythmia Database using waveform and RR-interval features. Three tree-based models are trained on the same data split to compare classification performance against model size.

The Edge and Tiny models are available as standalone C functions with no Python or ML runtime dependency.

## Quick start

From the repository root, using Python 3.11:

```bash
cd experiments/ecg-anomaly-detection
python -m pip install -r requirements.txt
python main.py
```

The dataset is downloaded on the first run. The pipeline saves model metrics, classification reports, plots and C exports in `results/`.

## Results

Held-out DS2 test set:

| Model | Accuracy | Macro-F1 | Macro-F1 (classes with ≥30 training beats) | Nodes | Cortex-M4 .text |
|---|---:|---:|---:|---:|---:|
| Reference | 92.01% | 0.4146 | 0.5183 | 283,328 | - |
| Edge | 82.95% | 0.4091 | 0.5113 | 3,296 | 4,004 B |
| Tiny | 70.82% | 0.3242 | 0.4053 | 121 | 300 B |

![Accuracy and macro-F1 vs model size](results/accuracy_vs_size.png)

### Per-class F1

| Beat class | Reference | Edge | Tiny |
|---|---:|---:|---:|
| Normal (N) | 0.9575 | 0.9022 | 0.8180 |
| Supraventricular (S) | 0.1375 | 0.2283 | 0.2213 |
| Ventricular (V) | 0.9006 | 0.7499 | 0.4495 |
| Fusion (F) | 0.0775 | 0.1649 | 0.1325 |
| Unclassifiable (Q) | 0.0000 | 0.0000 | 0.0000 |

![Confusion matrices for all three classifiers](results/confusion_matrices.png)

Normal beats dominate the dataset. Macro-F1 assigns equal weight to each class, making it useful alongside accuracy. The second macro-F1 column excludes Q, which has only eight training examples.

The Edge model trades 9.06 percentage points of accuracy for a much smaller tree ensemble. Its strict macro-F1 is within 0.0055 of the Reference model.

[Full metrics (JSON)](results/summary.json) · [Reference report](results/classification_report_reference.txt) · [Edge report](results/classification_report_edge.txt) · [Tiny report](results/classification_report_tiny.txt)

## Dataset

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) (360 Hz), using the five AAMI beat classes and the DS1/DS2 split from de Chazal et al. (2004).

- DS1: 22 training records.
- DS2: 22 held-out test records.
- Excluded: records 102, 104, 107 and 217.

The record lists and label mappings are defined in [data_loader.py](data_loader.py). Hyperparameters are fixed before evaluation on DS2.

## Feature extraction

Each beat is segmented around its R-peak into a one-second window. The pipeline extracts 20 waveform and frequency features and four timing features.

| Group | Count | Features |
|---|---:|---|
| Amplitude | 8 | R, Q and S amplitudes; extrema; peak-to-peak range; R−Q and R−S differences |
| Statistical | 6 | Mean, standard deviation, energy, skewness, kurtosis, zero-crossing rate |
| Frequency | 6 | Four FFT band powers, dominant frequency, spectral centroid |
| Timing | 4 | Previous RR interval, following RR interval, RR ratio, local RR mean |

An RR interval is the time between consecutive R-peaks. Timing helps distinguish beats that look similar but occur early relative to the surrounding rhythm. Computing the following RR interval requires the next R-peak; interval calculations reset at record boundaries.

![Feature importance from the reference forest](results/feature_importance.png)

See [features.py](features.py) for the extraction implementation and exact feature order.

## Models

| Model | Architecture | Target |
|---|---|---|
| Reference | Random forest, 200 trees | Desktop |
| Edge | Random forest, 10 trees, max depth 8 | STM32L4 / nRF52840 |
| Tiny | Decision tree, max depth 6 | ATmega328P |

All three classifiers use balanced class weights. The Edge and Tiny models are exported with `m2cgen`.

## C inference

Use either [ecg_edge.c](results/ecg_edge.c) or [ecg_tiny.c](results/ecg_tiny.c). Both export the same `score()` symbol; link one model at a time.

The following example reads 24 whitespace-separated feature values from standard input and prints the predicted AAMI class. Save it as `infer.c` in the experiment directory.

```c
#include <stdio.h>

void score(double *input, double *output);

int main(void) {
    const char classes[] = {'N', 'S', 'V', 'F', 'Q'};
    double input[24], output[5];

    for (int i = 0; i < 24; ++i) {
        if (scanf("%lf", &input[i]) != 1)
            return 1;
    }

    score(input, output);

    int best = 0;
    for (int i = 1; i < 5; ++i) {
        if (output[i] > output[best])
            best = i;
    }

    printf("%c\n", classes[best]);
    return 0;
}
```

Compile and run with a text file containing the features of one ECG beat:

```bash
gcc -std=c99 -O2 infer.c results/ecg_tiny.c -o infer
./infer < features.txt
```

The input is the extracted feature vector, not raw ECG samples. Use the preprocessing and feature order from [features.py](features.py) and [data_loader.py](data_loader.py):

```text
r_amplitude, global_max, global_min, peak_to_peak,
q_amplitude, s_amplitude, r_minus_q, r_minus_s,
mean, std, energy, skewness, kurtosis, zero_crossing_rate,
band_power_0_5hz, band_power_5_15hz, band_power_15_40hz,
band_power_40_100hz, dominant_frequency, spectral_centroid,
pre_rr_interval, post_rr_interval, rr_ratio, local_rr_mean
```

Output order: N, S, V, F, Q.

### Cortex-M4 compilation

```bash
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -std=c99 -O2 -c results/ecg_tiny.c
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -std=c99 -O2 -c results/ecg_edge.c
arm-none-eabi-size ecg_tiny.o ecg_edge.o
```

The recorded code sizes in the results table measure the classifier object files, excluding ECG acquisition and feature extraction.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

The tests use synthetic beats and check dataset separation, RR calculations, feature extraction, model metrics, plotting and C/sklearn prediction parity. GCC is required for the C parity tests.

## Files

```
main.py          Training and evaluation entry point
data_loader.py   MIT-BIH loading, segmentation and RR intervals
features.py      Feature extraction
model.py         Classifiers, evaluation and C export
visualizer.py    Result plots
tests/           Automated tests
results/         Metrics, plots and C classifiers
```

## References

- [MIT-BIH Arrhythmia Database, PhysioNet](https://physionet.org/content/mitdb/)
- de Chazal, P., O'Dwyer, M., and Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering, 51(7), 1196-1206.
- [m2cgen](https://github.com/BayesWitnesses/m2cgen)
- [Project paper](../../paper/paper.pdf)
