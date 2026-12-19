# Workspace and external data

Keep the source checkout separate from the study data. All paths below are examples. Substitute the corresponding locations on the host.

| Directory | Contents | Tracked in Git |
| --- | --- | --- |
| Project root | Package, tests, study metadata, splits and documentation | Yes |
| `/data/slides/` | Authorized whole-slide images and companions | No |
| `/data/patches/` | Aligned patch views, coordinates and slide metadata | No |
| `/data/weights/` | Official KimiaNet weights | No |
| `/data/` | Verified whole-cohort feature HDF5 and any condition caches | No |
| `/runs/` | Training state, checkpoints, predictions, logs and evaluation artifacts | No |
| `docs/results/` | Final aggregate tables, provenance, report and plot | Yes |

## Run isolation

Use an editable installation and a fresh output directory for the [model command](../workflows/pipeline.md). Training checkpoints bind their input, execution settings, source and runtime. Resume only a matching training stage. Never overwrite the private artifacts that support a published table.

## Software checks

The [quality runner](../../scripts/run_quality_checks.py) writes reports outside the source checkout by default. Use `--output-dir` to choose another external directory. The [small preprocessing fixture](../workflows/pilot14.md) is optional and separate from the study cohort workflow.
