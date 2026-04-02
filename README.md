# The Data Quality-Quantity Nexus

**How does data quality interact with data quantity to determine model performance?**

This project empirically investigates the trade-off between data quality and data quantity in deep learning. By training 70+ ResNet-18 models on systematically degraded versions of CIFAR-10, we map how dataset size (10%–100%) and label noise (0%–50%) jointly affect generalization — and derive an empirical scaling law relating the two.

> **Key finding:** A small, clean dataset consistently outperforms a large, noisy one. 30% of the data at 0% noise (76.7% accuracy) beats 100% of the data at 20% noise (71.7%).

This was a course project for **MAT1510: Deep Learning: Theory & Data Science** at the **University of Toronto** (Fall 2024), supervised by [Prof. Vardan Papyan](https://sites.google.com/view/vardan-papyan/home).

## Empirical Scaling Law

We find that to maintain a target accuracy P% as data quality degrades, the required dataset size grows exponentially:

$$S(\Delta q) = S_0 \cdot 2^{\Delta q / 10}$$

where $\Delta q$ is the percentage-point drop in data quality from the baseline, and $S_0$ is the size of the clean dataset needed to achieve P%.

For example, if 150B tokens of "textbook-quality" data achieve a given performance level, you would need ~300B tokens at 10% noise, ~1.2T tokens at 30% noise, or ~4.8T tokens at 50% noise to match it.

## Results

**Full results grid — test accuracy (%) by dataset size and data quality:**

| DQ \ Size | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|:---------:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:----:|
| **100%**  | 62  | 72  | 77  | 79  | 82  | 83  | 84  | 85  | 87  |  87  |
| **95%**   | 56  | 67  | 72  | 75  | 77  | 78  | 80  |  -  |  -  |   -  |
| **90%**   | 54  | 62  | 68  | 71  | 74  | 75  | 76  | 77  | 79  |  79  |
| **80%**   | 46  | 55  | 60  | 64  | 66  | 67  | 67  | 69  | 71  |  71  |
| **70%**   | 40  | 48  | 52  | 55  | 57  | 58  | 60  | 61  | 62  |  62  |
| **60%**   | 32  | 41  | 44  | 46  | 47  | 49  | 51  | 49  | 52  |  53  |
| **50%**   | 27  | 31  | 35  | 37  | 37  | 38  | 40  | 40  | 40  |  41  |

Each cell represents a separately trained ResNet-18 model, evaluated on the original clean CIFAR-10 test set (10,000 images).

## Motivation

Microsoft's [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) showed that a 1.3B-parameter model (Phi-1) trained on 7B tokens of curated "textbook-quality" data outperformed models 100× its size on coding benchmarks. This raised a natural question: **what is the quantitative relationship between data quality and data quantity?**

We designed a controlled experiment to answer this by treating CIFAR-10 label accuracy as a proxy for data quality, giving us precise control over the quality-quantity axes simultaneously.

## Method

1. **Dataset construction:** Created subsets of CIFAR-10 at 10 size levels (10%–100%) with balanced classes. For each size, generated 6 noise variants (5%–50% of labels randomly flipped to incorrect classes).
2. **Training:** ResNet-18 (11.2M parameters) trained from scratch on each of the 70 dataset variants. Identical hyperparameters: lr=0.001, trained until convergence past 100% training accuracy.
3. **Evaluation:** All models evaluated on the original, unmodified CIFAR-10 test set.
4. **Mutual information analysis:** Attempted to estimate mutual information I(X;H) and I(H;Y) between inputs, hidden representations, and labels using a [MINE](https://arxiv.org/abs/1801.04062) (Mutual Information Neural Estimator) co-trained alongside the main model. The MINE training proved unstable at this scale — an honest negative result documented in the report.

## Repository Contents

| File | Description |
|------|-------------|
| [`notebook.ipynb`](notebook.ipynb) | Full experiment: dataset creation, model training, evaluation, visualization, and MINE analysis |
| [`report.pdf`](report.pdf) | Written project report (4 pages) |
| [`presentation.pdf`](presentation.pdf) | Slide deck presented at UofT (17 slides) |

## Running the Notebook

```bash
pip install torch torchvision numpy matplotlib seaborn pandas timm
jupyter notebook notebook.ipynb
```

Requires a CUDA-capable GPU for reasonable training times (~70 models to train). CIFAR-10 is downloaded automatically on first run.

## Limitations

- **Architecture:** ResNet-18 on CIFAR-10, not Transformers on text — the scaling law may not transfer directly to LLM training.
- **Scale:** Limited to 50,000 training images. Validating at billion-token scale would require significant compute.
- **MINE instability:** The mutual information estimation did not converge reliably, leaving the information-theoretic analysis incomplete.

These limitations are discussed in detail in the report.

## Citation

If you find this work interesting or build on it, feel free to reference:

```
Vaidya, K. (2024). The Data Quality-Quantity Nexus. Course project, MAT1510,
University of Toronto. https://github.com/kmvaidya/data-quality-quantity-nexus
```

## Author

**Kay (Kshitij) Vaidya** — ML Engineer | BMath Mathematical Physics, University of Waterloo | Graduate Studies in Mathematics, University of Toronto

- GitHub: [@KayKv10](https://github.com/KayKv10)
- LinkedIn: [kmvaidya](https://www.linkedin.com/in/kmvaidya/)
