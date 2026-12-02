# TinyML Explorations

ECG beat classification using Python and C.

The ECG experiment compares three tree-based classifiers on the MIT-BIH Arrhythmia Database. Each model uses 24 features derived from annotated heartbeat waveforms and RR intervals. The Edge and Tiny classifiers are exported as standalone C functions.

## Results

| Model | Accuracy | Strict macro-F1 | Macro-F1 (classes with at least 30 training beats) | Nodes | Cortex-M4 `.text` | C export |
|---|---:|---:|---:|---:|---:|---|
| Reference | 92.01% | 0.4146 | 0.5183 | 283,328 | - | No |
| Edge | 82.95% | 0.4091 | 0.5113 | 3,296 | 65,732 B | Yes |
| Tiny | 70.82% | 0.3242 | 0.4053 | 121 | 2,248 B | Yes |

![Accuracy and macro-F1 against model node count](experiments/ecg-anomaly-detection/results/accuracy_vs_size.png)

The Normal class accounts for 89.89% of DS1 and 89.03% of DS2. Accuracy should therefore be read alongside macro-F1 and the per-class results. The models perform substantially better on Normal and Ventricular beats than on Supraventricular and Fusion beats.

The repository includes C exports for the Edge and Tiny models. The automated C parity tests exercise the export path with synthetic fixtures; they do not compare the tracked C files against the original DS2-trained Python models.

## Quick start

Python 3.11:

```bash
git clone https://github.com/bl4zeh3x/tinyml-explorations.git
cd tinyml-explorations/experiments/ecg-anomaly-detection
python -m pip install -r requirements.txt
python main.py
```

The first run downloads the MIT-BIH records from PhysioNet. Metrics, classification reports, plots and C exports are written to `results/`.

## C inference

The exported classifiers expose:

```c
void score(double *input, double *output);
```

Pass 24 extracted feature values and provide space for five class scores. The function expects precomputed features, not raw ECG samples. See the [C inference example](experiments/ecg-anomaly-detection/README.md#c-inference) for the feature order and class mapping.

## Compiled object size

The Edge and Tiny `.text` sections measure 65,732 bytes and 2,248 bytes respectively. They were compiled with arm-none-eabi-gcc 14.2.1 using `-mcpu=cortex-m4 -mthumb -std=c99 -O2 -c`. These are unlinked object-file section sizes, not complete firmware sizes. The recorded compiler output is in [arm_text_sizes.txt](experiments/ecg-anomaly-detection/results/arm_text_sizes.txt). Run `bash experiments/ecg-anomaly-detection/measure_arm_text.sh` to reproduce the measurements.

## Documentation

- [ECG beat classification experiment](experiments/ecg-anomaly-detection/README.md)
- [Results and generated C files](experiments/ecg-anomaly-detection/results/)
- [Standalone C classifiers](deployments/ecg-anomaly-detection/)
- [Research paper](paper/paper.pdf)

Python, NumPy, SciPy, scikit-learn, WFDB, m2cgen and C99.
