# Tredence AI Engineer Case Study

This bundle contains:
- `self_pruning_cifar10.py` - full solution script
- `report.md` - concise markdown write-up

## What the script does
- Implements a custom `PrunableLinear` layer
- Builds a self-pruning MLP for CIFAR-10
- Trains with classification loss + lambda * sparsity loss
- Sweeps multiple lambda values
- Reports test accuracy and sparsity
- Saves a histogram of final gate values

## Recommended run
```bash
python self_pruning_cifar10.py --data_dir ./data --download --sweep
```

## Note
If you are running in an offline environment, download CIFAR-10 separately and place it under `./data`.
