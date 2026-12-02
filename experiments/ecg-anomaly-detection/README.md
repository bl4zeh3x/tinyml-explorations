# ECG Beat Classification

This experiment classifies individual annotated heartbeats from the MIT-BIH Arrhythmia Database. It compares three tree-based models using waveform and RR-interval features under a patient-disjoint train/test split.

The Edge and Tiny models are exported as standalone C functions. Their input is a precomputed 24-value feature vector.

## Quick start

From the repository root, using Python 3.11:

```bash
cd experiments/ecg-anomaly-detection
python -m pip install -r requirements.txt
python main.py
```

The first run downloads the required records from PhysioNet. The pipeline writes metrics, classification reports, plots and generated C files to `results/`.

## Results

Held-out DS2 test set:

| Model | Accuracy | Strict macro-F1 | Macro-F1 (classes with at least 30 training beats) | Nodes | Cortex-M4 `.text` | C export |
|---|---:|---:|---:|---:|---:|---|
| Reference | 92.01% | 0.4146 | 0.5183 | 283,328 | - | No |
| Edge | 82.95% | 0.4091 | 0.5113 | 3,296 | 65,732 B | Yes |
| Tiny | 70.82% | 0.3242 | 0.4053 | 121 | 2,248 B | Yes |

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

Normal beats account for 89.89% of DS1 and 89.03% of DS2. The accuracy figures should be considered alongside macro-F1 and the per-class results. The Q class has eight training examples and seven test examples. The second macro-F1 figure excludes classes with fewer than 30 training examples; the strict score includes all five classes.

The Edge model trades 9.06 percentage points of accuracy for a smaller tree ensemble. Its strict macro-F1 is 0.0055 below the Reference model. The per-class results show that this trade-off also changes the error profile, particularly for Fusion beats.

[Full metrics (JSON)](results/summary.json) · [Reference report](results/classification_report_reference.txt) · [Edge report](results/classification_report_edge.txt) · [Tiny report](results/classification_report_tiny.txt)

## Dataset

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) sampled at 360 Hz, using the five AAMI beat classes and the DS1/DS2 split described by de Chazal et al. (2004).

- DS1: 22 training records.
- DS2: 22 held-out test records.
- Excluded records: 102, 104, 107 and 217.

The record lists and label mappings are defined in [data_loader.py](data_loader.py). The models are fitted on DS1 and evaluated on DS2.

## Feature extraction

Each annotated beat is segmented into a one-second window containing 360 samples. The pipeline extracts 20 waveform and frequency features and four RR-interval features.

| Group | Count | Features |
|---|---:|---|
| Amplitude | 8 | R, Q and S amplitudes; extrema; peak-to-peak range; R-Q and R-S differences |
| Statistical | 6 | Mean, standard deviation, energy, skewness, kurtosis and zero-crossing rate |
| Frequency | 6 | Four FFT band powers, dominant frequency and spectral centroid |
| Timing | 4 | Previous RR interval, following RR interval, RR ratio and local RR mean |

The Python waveform segments and feature matrix use float32 values. The generated C interface accepts 24 double-precision inputs. RR features are computed from consecutive annotated R-peaks and reset at record boundaries. The following RR interval requires the next annotated beat.

![Feature importance from the reference forest](results/feature_importance.png)

See [features.py](features.py) for the extraction implementation and exact feature order.

## Models

| Model | Architecture | Role |
|---|---|---|
| Reference | Random forest, 200 trees | Accuracy reference |
| Edge | Random forest, 10 trees, maximum depth 8 | Smaller ensemble |
| Tiny | Decision tree, maximum depth 6 | Compact classifier |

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

    printf("%c\\n", classes[best]);
    return 0;
}
```

Compile and run with a text file containing the feature vector for one beat:

```bash
gcc -std=c99 -O2 infer.c results/ecg_tiny.c -o infer
./infer < features.txt
```

The input is the extracted feature vector, not raw ECG samples. Use the preprocessing and feature order from [features.py](features.py) and [data_loader.py](data_loader.py).

### Cortex-M4 object-size measurement

The Edge and Tiny `.text` sections measure 65,732 bytes and 2,248 bytes respectively. The build used arm-none-eabi-gcc 14.2.1 with `-mcpu=cortex-m4 -mthumb -std=c99 -O2 -c`. These are unlinked object-file section sizes, not complete firmware sizes. See [arm_text_sizes.txt](results/arm_text_sizes.txt) for the recorded compiler output. Run the measurement script from this directory after installing `arm-none-eabi-gcc` and `arm-none-eabi-size`:

```bash
bash measure_arm_text.sh
```

The script prints the compiler version, build flags and `.text` byte count for each tracked C classifier. This is an object-file section measurement, not a linked firmware image size.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

The tests use synthetic beats. They check the patient-disjoint record lists, annotation mapping, RR calculations, feature extraction, model reporting, plotting and the C export path. The C parity tests compile generated C with host GCC and compare predicted class labels for ten synthetic test rows per model. They do not validate the tracked DS2-trained C files or a target-device runtime.

## Files

```
main.py          Training and evaluation entry point
data_loader.py   MIT-BIH loading, segmentation and RR intervals
features.py      Feature extraction
model.py         Classifiers, evaluation and C export
visualizer.py    Result plots
measure_arm_text.sh
                 Cortex-M4 object section measurement
tests/           Automated tests
results/         Metrics, plots and generated C
```

## References

- [MIT-BIH Arrhythmia Database, PhysioNet](https://physionet.org/content/mitdb/)
- de Chazal, P., O'Dwyer, M., and Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering, 51(7), 1196-1206.
- [m2cgen](https://github.com/BayesWitnesses/m2cgen)
- [Project paper](../../paper/paper.pdf)
