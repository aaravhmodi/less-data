# DataValueRank

Can we train better models by throwing away bad data?

This repository is a research scaffold for the paper idea:

**DataValueRank: Can We Train Better Models by Throwing Away Bad Data?**

The core hypothesis is simple:

- many datasets contain duplicates, noisy labels, low-information samples, and redundant easy examples
- if we can score each example by usefulness, we can keep only the highest-value subset
- a smaller, cleaner training set may match full-data accuracy while reducing training time

## Architecture diagram

```mermaid
flowchart TD

subgraph group_benchmark_entry["Benchmark entry"]
  node_cli_runner["CLI runner<br/>[cli.py]"]
  node_fashion_mnist_benchmark["Fashion-MNIST benchmark"]
  node_experiment_orchestration["Experiment orchestration<br/>[experiment.py]"]
end

subgraph group_data_and_models["Data and models"]
  node_fashion_mnist_loader["Fashion-MNIST loader<br/>[datasets.py]"]
  node_fashioncnn_model["FashionCNN model<br/>[models.py]"]
end

subgraph group_scoring_and_training["Scoring and training"]
  node_example_scoring["Example scoring<br/>[scoring.py]"]
  node_training_loop["Training loop<br/>[training.py]"]
end

subgraph group_results_and_reporting["Results and reporting"]
  node_reporting["Reporting<br/>[reporting.py]"]
  node_result_aggregation["Result aggregation"]
  node_figure_plotting["Figure plotting<br/>[plot_results.py]"]
end

node_researcher(("Researcher"))

node_researcher -->|"runs benchmark"| node_cli_runner
node_cli_runner -.->|"launches Fashion-MNIST"| node_fashion_mnist_benchmark
node_fashion_mnist_benchmark -.->|"coordinates experiment"| node_experiment_orchestration
node_experiment_orchestration -.->|"loads dataset"| node_fashion_mnist_loader
node_training_loop -->|"builds network"| node_fashioncnn_model
node_experiment_orchestration -->|"ranks examples"| node_example_scoring
node_example_scoring -.->|"selects subset"| node_training_loop
node_result_aggregation -.->|"plots figures"| node_figure_plotting
node_reporting -.->|"aggregates runs"| node_result_aggregation

click node_cli_runner "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/cli.py"
click node_fashion_mnist_benchmark "https://github.com/aaravhmodi/less-data/blob/main/scripts/run_fashion_mnist.py"
click node_experiment_orchestration "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/experiment.py"
click node_fashion_mnist_loader "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/datasets.py"
click node_fashioncnn_model "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/models.py"
click node_example_scoring "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/scoring.py"
click node_training_loop "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/training.py"
click node_reporting "https://github.com/aaravhmodi/less-data/blob/main/src/datavaluerank/reporting.py"
click node_result_aggregation "https://github.com/aaravhmodi/less-data/blob/main/scripts/aggregate_results.py"
click node_figure_plotting "https://github.com/aaravhmodi/less-data/blob/main/scripts/plot_results.py"

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a
class node_cli_runner,node_fashion_mnist_benchmark,node_experiment_orchestration toneBlue
class node_fashion_mnist_loader,node_fashioncnn_model toneAmber
class node_example_scoring,node_training_loop toneMint
class node_reporting,node_result_aggregation,node_figure_plotting toneRose
class node_researcher toneIndigo
```

Drawn from the code by [GitDiagram](https://gitdiagram.com/aaravhmodi/less-data), where you can explore it.

## What This Project Contains

- a research-grade experiment plan
- a ranking model for scoring individual training examples
- a baseline protocol for comparison
- a manuscript outline with figure plan
- figure generation scripts that export JPEGs
- a place to plug in datasets, models, and training loops

## Research Question

Can we keep only the most useful training examples and still preserve accuracy?

## Method Summary

For each example, DataValueRank combines:

- training loss
- prediction confidence
- embedding uniqueness
- class rarity
- model disagreement
- label noise probability

The examples with the highest final score are kept for training.

Important: the raw signals should be computed in a leakage-safe way. For example, use
cross-validated predictions, a held-out teacher model, or a frozen reference encoder
instead of the final model trained on the same example.

## Baselines

- train on full dataset
- random subset
- remove duplicates
- remove high-loss examples
- remove low-loss examples

## Target Datasets

- CIFAR-10
- Fashion-MNIST
- AG News
- IMDb sentiment
- tabular fraud/churn datasets

## Metrics

- accuracy vs percentage of data kept
- training time reduction
- robustness
- class-level performance
- examples removed

## What You Need To Do

1. Choose the model family for each dataset.
2. Download or prepare the datasets.
3. Run the full-data baseline first.
4. Compute the per-example scoring signals in a leakage-safe way.
5. Rank examples and keep the top percentage.
6. Retrain on the selected subset.
7. Compare against the baselines.
8. Save the results in a table and generate JPEG plots.
9. Repeat across seeds and datasets.
10. Report confidence intervals, not just single-run numbers.

## Recommended Initial Experiments

Start small and reproducible:

1. Fashion-MNIST with a simple CNN
2. IMDb with a lightweight text classifier
3. One tabular dataset with XGBoost or logistic regression

Then scale to the rest of the benchmark suite.

## Repository Layout

- `docs/` project notes and experiment protocol
- `src/datavaluerank/` scoring and experiment scaffold

## Status

This is a scaffold, not a finished paper. The code structure and documentation are in place, but you still need to connect real dataset loaders, model training, and result collection.
