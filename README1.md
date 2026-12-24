# Week 02 - Mathematics & Statistics for ML: Study-time Statistics

## Data Provenance
Self-created synthetic sample of 8 paired rows. No external file used.

## How to Run
pip install numpy matplotlib
python main.py

## Variance Convention
Population variance uses ddof=0 (divide by N), Sample variance uses ddof=1 (divide by N-1). Both reported.

## Key Observations
1. Outlier (5.0 -> 25.0) jumps mean & variance but median stays 2.75.
2. lr=0.1 converges much faster than lr=0.01 after standardizing data.
3. Correlation 0.995 is very strong, but does NOT prove causation.