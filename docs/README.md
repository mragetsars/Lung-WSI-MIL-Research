# Model A documentation

| Question | Guide |
| --- | --- |
| What does the model do? | [Overview](../README.md) and [architecture](architecture.md) |
| What data does it use? | [Dataset audit](data/dataset-audit.md), [preprocessing](workflows/preprocessing.md) and [patch storage](data/augmentation.md) |
| How are training and testing separated? | [Study protocol](research/protocol.md) |
| How do I reproduce the experiment? | [Run the pipeline](workflows/pipeline.md) and [verify it](workflows/experiments.md) |
| What does a prediction look like? | [Two annotated test slides](examples/README.md) |
| Where are the scores and files? | [Final report](results/README.md), [tables](results/summary.csv) and [provenance](results/provenance.json) |

## Implementation guides

- [Full dataset preparation](workflows/full-dataset.md) and [feature extraction](workflows/amil-validation.md)
- [Batch training API](workflows/training.md) and [optional fold export utility](workflows/all-fold-delivery.md)
- [Preprocessing smoke test](workflows/pilot14.md) for checking a small input fixture

## Development

- [Workspace](development/workspace.md) and [contributing](../.github/CONTRIBUTING.md)
- [Ownership](development/ownership.md), [pipeline history](development/pipeline-history.md) and [Git history](development/git-history.md)
