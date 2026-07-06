# Soil Degradation Prediction — LMU Journal

Integrated framework for agricultural soil degradation prediction using remote sensing, HMM, ML, and multi-objective optimization.

## Contents

| Directory | Description |
|-----------|-------------|
| `simulator/` | Data generation, ML models (RF/SVM/LSTM), HMM, NSGA-II, figures |
| `paper/` | LMU journal paper (10 pages), compiled PDF |
| `pres/` | Beamer presentation (13 slides), compiled PDF |

## Simulator

```bash
cd simulator
pip install -r requirements.txt
python soil_degradation_simulator.py
```

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|:--------:|:---------:|:------:|:--:|
| Random Forest | 0.9983 | 0.9967 | 0.9983 | 0.9975 |
| LSTM | 0.9983 | 0.9967 | 0.9983 | 0.9975 |

**Author:** Fernando May Fuentes — IPN UPIITA / Beihang University
**Journal:** Land Management and Utilization (LMU), ISSN: 2755-886X
**Contact:** fmayf1500@alumno.ipn.mx
