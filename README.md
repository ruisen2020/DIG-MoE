# DIG-MoE

**DIG-MoE: A Domain-Indistinguishability Gated Mixture-of-Experts for Intelligent Multi-Source Transfer in Cross-Project Defect Prediction**

## Overview

DIG-MoE is a multi-source transfer learning framework for Cross-Project Defect Prediction (CPDP). It addresses two structural weaknesses in existing methods: (1) heterogeneous source distributions interfering through shared models, and (2) static pre-computed transfer weights decoupled from representation learning.

The framework follows a **specialize, share, and gate** philosophy:

- **Shared Encoder**: A 2-layer MLP (d -> 128 -> 128) learns domain-invariant features across all sources.
- **Private Heads**: Each source project gets its own classification head (128 -> 64 -> 1), so source-specific decision boundaries never collide.
- **DIS Gate**: A Domain Indistinguishability Score (DIS), computed via domain discriminators, serves as a learned gate weight grounded in H-divergence theory.

## Key Results

Evaluated on **25 projects** from 5 benchmarks (ReLink, AEEEM, JIRA, PROMISE, Kamei) under leave-one-project-out protocol:

- Best mean AUC and MCC among 14 baselines
- ~9x lower training cost than the strongest competitors
- Lowest negative-transfer rate

## Project Structure

```
DIG-MoE/
├── README.md
├── requirements.txt
├── src/                    # Experiment scripts
│   ├── experiment_sp_ablation.py       # Ablation study (Table 5)
│   ├── experiment_sp_sensitivity.py    # Hyperparameter sensitivity (Fig 7)
│   ├── experiment_sp_ntr.py            # Negative transfer rate (Table 6)
│   ├── experiment_sp_effort.py         # Effort-aware evaluation
│   ├── experiment_sp_granularity.py    # Gating granularity (Finding 2)
│   ├── experiment_sp_noise.py          # Noise injection robustness
│   ├── experiment_sp_gradient.py       # Gradient conflict analysis
│   ├── experiment_sp_multi_clf.py      # Multi-classifier comparison
│   ├── experiment_sp_multi_weight.py   # Weighting strategy comparison
│   ├── experiment_sp_domain_gap.py     # Domain gap correlation
│   ├── experiment_sp_tsne.py           # t-SNE visualization
│   ├── experiment_sp_tuning.py         # Hyperparameter tuning
│   ├── experiment_sp_tuning2.py        # Extended tuning
│   ├── experiment_sp_variance.py       # Variance analysis
│   ├── experiment_baselines_published.py  # Published baselines (Table 3)
│   ├── experiment_additional_baselines.py # Additional baselines
│   ├── experiment_more_baselines.py    # Extended baselines
│   ├── experiment_moe.py              # MoE variants (V1-V4)
│   ├── experiment_ablation_loo.py     # Leave-one-out ablation
│   ├── experiment_shared_private.py   # Shared-Private architecture
│   ├── experiment_statistical_tests.py # Wilcoxon + Cliff's delta
│   └── experiment_scott_knott.py      # Scott-Knott ESD test
├── data/
│   └── paper25/            # 25 project datasets (CSV)
├── results/                # Experiment results (CSV/JSON)
└── figures/                # Generated figures (PDF/PNG)
```

## Datasets

25 projects from 5 public benchmarks:

| Benchmark | Projects |
|-----------|----------|
| ReLink    | apache, safe, zxing |
| AEEEM     | equinox, jdt, lucene, mylyn, pde |
| JIRA      | activemq-5.2.0, derby-10.2.1.6, groovy-1_5_7, hbase-0.94.0, hive-0.9.0, jruby-1.1, wicket-1.3.0.a-1 |
| PROMISE   | ant-1.3, ivy-2.0, jedit-4.1, log4j-1.0, synapse-1.2, tomcat, xalan-2.4 |
| Kamei     | bugzilla, columba, postgres |

Data sources: [ReLink](https://zenodo.org/record/268466), [AEEEM](http://bug.inf.usi.ch/), [JIRA](https://github.com/jira-data), [PROMISE](http://promise.site.uottawa.ca/SERepository/), [Kamei](https://doi.org/10.1109/TSE.2012.70)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the main experiment (DIG-MoE vs 14 baselines)
python src/experiment_sp_ablation.py --data-dir data/paper25 --repeats 30

# Run baseline comparison
python src/experiment_baselines_published.py --data-dir data/paper25 --repeats 30

# Run statistical tests
python src/experiment_statistical_tests.py
```

## Training Pipeline (4 Stages)

1. **Stage I** (Warm-up): Train shared encoder on SMOTE-balanced sources for F_f epochs, then freeze.
2. **Stage II** (Specialize): Train per-source private heads on frozen features.
3. **Stage III** (Gate): Train domain discriminators on frozen features to compute DIS weights.
4. **Stage IV** (Inference): Gated fusion of expert predictions on target.

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- scikit-learn >= 1.0
- NumPy, SciPy

## Citation

If you use this code, please cite:

```bibtex
@article{gao2026digmoe,
  title={DIG-MoE: A Domain-Indistinguishability Gated Mixture-of-Experts for Intelligent Multi-Source Transfer in Cross-Project Defect Prediction},
  author={Gao, Xinxiang and Feng, Tie and Hu, Tao and Kang, Hui and Fan, Bowen},
  journal={Expert Systems with Applications},
  year={2026}
}
```

## License

This project is released for academic research purposes.
