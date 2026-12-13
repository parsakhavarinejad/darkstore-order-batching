# Congestion-Aware Order Batching in Dark Stores

A simulation-based optimization framework for solving the **Order Batching Problem (OBP)** in dark stores under picker aisle congestion. This project combines **Discrete-Event Simulation (SimPy)** with a hybrid **Genetic Algorithm – Variable Neighborhood Search (GA-VNS)** metaheuristic and benchmarks performance against a **Greedy heuristic** and an exact congestion-free **MILP** baseline.

## Problem Overview
- **Objective:** Minimize expected wave completion time ($E[C_{\max}]$) subject to cart capacity constraints ($Q$) and narrow-aisle congestion.
- **Routing Policy:** S-Shape routing.
- **Dispatching Rule:** Longest Processing Time (LPT) to isolate batch partitioning decisions.
- **Variance Reduction:** Sample Average Approximation (SAA) with Common Random Numbers (CRN).

## Project Structure
```text
darkstore-order-batching/
├── data/
│   ├── raw/                  # Raw Instacart CSV files
│   └── instances/            # Standardized problem instances (JSON)
├── src/
│   ├── config.py             # Warehouse, simulation, and algorithm parameters
│   ├── warehouse.py          # Physical layout, S-Shape routing, and deterministic t_B
│   ├── data_loader.py        # Instacart parser & synthetic instance generator
│   ├── simulator.py          # SimPy congestion environment & CRN evaluator
│   ├── milp.py               # Exact MILP lower bound (OR-Tools)
│   ├── baselines.py          # Greedy batching heuristic
│   └── ga_vns.py             # Grouping representation, repair, VNS, and GA-VNS
├── results/                  # Output metrics and convergence plots
├── main.py                   # Experiment runner
└── requirements.txt
