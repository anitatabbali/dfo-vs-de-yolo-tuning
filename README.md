# Dispersive Flies Optimisation vs Differential Evolution for Tuning YOLO on Drone Images

Can a swarm algorithm tune an object detector as well as an evolutionary one, with a very small budget?

This project compares **Dispersive Flies Optimisation (DFO)** with **Differential Evolution (DE)** for tuning four hyperparameters of **YOLO11n** (learning rate, batch size, momentum, weight decay) on a subset of the **VisDrone** drone-image dataset. DE is the method used by Gill & Rajendran (2026); DFO is a swarm intelligence algorithm (al-Rifaie, 2014).

Natural Computing mini project, University of Greenwich (2026).

## Results

Each algorithm had the same budget of **29 fitness evaluations** per run, and was run **3 times** (seeds 1-3). Fitness is the harmonic mean of precision, recall and mAP50-95 (higher is better).

| | Run 1 | Run 2 | Run 3 | Mean |
|---|---|---|---|---|
| Default settings | | | | 0.0841 |
| **DFO** | 0.1135 | 0.1066 | 0.1114 | **0.1105** |
| DE | 0.0840 | 0.0987 | 0.1114 | 0.0980 |

- DFO beat the default settings in all 3 runs; DE in 2 of 3.
- Changing DFO's disturbance threshold (delta = 0.01, 0.1, 0.3) still beat the defaults every time.
- After 10 epochs of training, the best settings improved fitness from 0.1331 to 0.1605 (+21%) compared with the defaults.

![Convergence of DFO and DE](results/figures/fig_convergence.png)

![Best score of each run](results/figures/fig_best_scores.png)

## What is in this repository

```
notebooks/
  1_preliminary_study.ipynb      chooses the budget (500 images x 3 epochs per evaluation)
  2_main_runs_DFO_DE.ipynb       fitness function, DFO, DE, 3 runs each, baseline
  3_extras_delta_10epochs.ipynb  DFO delta test + 10-epoch before/after training
  4_results_graphs.ipynb         makes the tables and figures from the CSV files
results/
  *.csv                          raw results (every evaluation, best of each run, extras)
  figures/                       graphs used in the report
report/
  report.pdf                     the full write-up
```

## How to run

- Notebooks 1-3 were run on **Kaggle** (GPU T4, Internet on). Outputs are saved to `/kaggle/working`.
- Notebook 4 runs on Google Colab or any Python setup (CPU is fine), using the CSV files in `results/`.
- The VisDrone dataset is downloaded automatically by Ultralytics.
- A random subset of 500 training and 100 validation images is used (seed 0).
- Notebook 2 takes about 2.5 hours on a Kaggle T4.

Main packages: `ultralytics`, `numpy`, `pandas`, `matplotlib`.

## Notes

- The DFO code is based on my own lab code, adapted to these four settings (5 flies, delta = 0.1, 7 iterations).
- Ultralytics resets NumPy's random generator when it trains. The fitness function saves and restores the generator's state, so DFO and DE keep their own random sequences.
- Limitations: only 3 runs per algorithm, one dataset, a small image subset and short (3-epoch) training per evaluation, so the results are an early indication rather than proof.

## References

- al-Rifaie, M.M. (2014) 'Dispersive flies optimisation', *Proceedings of the 2014 Federated Conference on Computer Science and Information Systems*, pp. 529-538. doi: 10.15439/2014F142.
- Gill, M.U. and Rajendran, P. (2026) 'Hyperparameter optimization of YOLO using differential evolution, multi-fidelity optimization, and Bayesian optimization', *Scientific Reports*, 16(1), 16117.
- Storn, R. and Price, K. (1997) 'Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces', *Journal of Global Optimization*, 11, pp. 341-359.
- Zhu, P. et al. (2022) 'Detection and tracking meet drones challenge' (VisDrone), *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 44(11), pp. 7380-7399.
