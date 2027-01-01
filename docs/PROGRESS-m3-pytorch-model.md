# Milestone 3: the same network in PyTorch

Progress record for the third milestone of the plan in [ADR 001](adr/001-build-the-network-twice.md). The decisions are in [ADR 004](adr/004-pytorch-model.md). The pictures are in [diagrams/pytorch-training.md](diagrams/pytorch-training.md).

## Status

Built, tested, reviewed twice and corrected on 2026-12-26. Both reviews and what was done about them are recorded under Review.

The repository now holds the network twice, and the two are tied together on the real data. Three results came out of that, and they are stated here as they came out.

1. **The two implementations compute the same thing.** Started from the same weights and given the same batches, the from-scratch engine and PyTorch were each trained for 20 epochs on the 144,786 real training rows by their own training loops. After 5,660 updates no weight differed by more than 3.3e-16, on any of five seeds. That is the size of the rounding of a single 64-bit operation.
2. **PyTorch does not change the result.** Trained by its own script from its own starting weights, the PyTorch network reaches a validation average precision of 0.857, against 0.859 for the engine. The difference is well inside the spread between seeds. The finding of milestone 2 stands in PyTorch too: the network ranks frauds no better than a single linear layer.
3. **PyTorch is slower here, and its graphics processor slower still.** One epoch takes the engine 0.15 seconds, PyTorch 0.33 seconds on the processor and 0.48 seconds on the graphics processor. The network is so small that the cost of an update is bookkeeping, not arithmetic.

Two small pieces were deliberately left unwritten as exercises for the repository author. Neither is needed for the three results above. Both were written on 2026-12-26, after the milestone was merged: the forward pass of the dropout layer, and the formula of the learning-rate schedule. What each changes on the real data is under Results.

## Phases

| Phase | State |
|---|---|
| Measure what the design depends on, and record the decisions ([ADR 004](adr/004-pytorch-model.md)) | Done |
| The model, and copying weights from the engine (`pytorch/model.py`) | Done. The forward pass of the dropout layer, exercise 5, was written on 2026-12-26 |
| The training loop (`pytorch/training.py`) | Done |
| Parity of whole training runs with the engine (`pytorch/parity.py`) | Done |
| The model file, checkpoints and exact resuming (`pytorch/saving.py`) | Done |
| Learning-rate schedules (`pytorch/schedule.py`) | Done. The schedule's formula, exercise 6, was written on 2026-12-26 |
| Command-line training script (`train_torch.py`), sharing its common parts with `train_engine.py` (`runs.py`) | Done |
| Results on the real data | Done |
| A check of the tests against planted bugs | Done |
| Independent review, and fixes for what it found | Done |

## Results

All figures are for the validation part: 47,445 transactions from hours 24 to 36, of which 96 are fraud. The test part has not been scored. (True when this was written. The test part was scored once, on 2026-12-29: see the [milestone 4 record](PROGRESS-m4-evaluation.md).) Every run used the default settings of milestone 2: hidden layers of 32 and 16, 20 epochs, batches of 512 rows, Adam at a learning rate of 0.001, a weight decay of 0.001 and no class weight.

The machine is a Windows laptop with 20 processor threads and an NVIDIA RTX A1000 graphics processor with 6 GB of memory. The versions are Python 3.12.1, NumPy 2.5.5 and PyTorch 2.14.1 (CUDA 12.6 build).

### The two implementations agree

`python -m fraudnet.pytorch.parity` trains both networks from the same starting weights on the same batches, each with its own training loop, in 64-bit on the processor. Five seeds, 20 epochs each.

| Seed | Largest difference in any weight after 20 epochs | Largest relative difference in an epoch's training loss | Largest relative difference in an epoch's validation loss | Validation average precision |
|---|---|---|---|---|
| 0 | 3.3e-16 | 4.9e-16 | 2.8e-16 | Identical in all 20 epochs |
| 1 | 2.2e-16 | 4.9e-16 | 2.2e-16 | Identical in all 20 epochs |
| 2 | 3.3e-16 | 6.7e-16 | 3.7e-16 | Identical in all 20 epochs |
| 3 | 2.8e-16 | 3.2e-16 | 3.5e-16 | Identical in all 20 epochs |
| 4 | 3.3e-16 | 4.2e-16 | 2.2e-16 | Identical in all 20 epochs |

How to read this:

- **These are differences of rounding, not of method.** A 64-bit number carries about 16 significant digits, and 2.2e-16 is the smallest step between two such numbers near 1. During the same 20 epochs the weights themselves moved by between 0.86 and 1.19, so the agreement is not that of two networks standing still.
- **It covers what the two implementations do separately**: the forward pass, the loss with its class weight, every gradient, Adam with its weight decay, and the validation loss. Those are the parts in which the two could disagree. These five runs used no class weight and no early stopping; the two are compared under each of those by tests on a small file (see Evidence).
- **It does not cover what the two sides share.** Both receive their batches from the engine's shuffling function, and both have their scores turned into average precision by the project's own function. A mistake in either would appear on both sides alike, and the comparison would still agree. Those two functions have their own tests (`tests/data/test_batches.py` and `tests/test_metrics.py`). The PyTorch script's own shuffling, `ShuffledBatches`, is not run by the parity check at all, and is tested in `tests/pytorch/test_torch_fit.py`. The first version of this record claimed more than this; the review corrected it.
- **It is tighter than the tests demand.** The tests ask for a relative agreement of 1e-9, the tolerance of the milestone 1 parity tests. Agreement to the last digit depends on both libraries multiplying matrices in the same way on this machine, and was not checked on another one.

### The PyTorch network trained by its own script

`python -m fraudnet.train_torch` draws its own starting weights and its own shuffles, so its runs are not the engine's runs. The comparison here is of results, not of individual numbers. Five seeds each.

| Model | Trained by | Average precision, mean of 5 seeds | Lowest and highest seed | Frauds caught at probability 0.5, of 96 | False alarms at probability 0.5 |
|---|---|---|---|---|---|
| Network, hidden layers of 32 and 16 | Engine, 64-bit | 0.859 | 0.852 to 0.862 | 78 to 79 | 7 to 15 |
| Network, hidden layers of 32 and 16 | PyTorch, 32-bit, processor | 0.857 | 0.855 to 0.859 | 68 to 79 | 4 to 13 |
| Network, hidden layers of 32 and 16 | PyTorch, 64-bit, processor | 0.857 | 0.855 to 0.859 | 68 to 79 | 4 to 13 |
| Network, hidden layers of 32 and 16 | PyTorch, 32-bit, graphics processor | 0.857 | 0.855 to 0.859 | 68 to 79 | 4 to 13 |
| Linear control, no hidden layer | Engine, 64-bit | 0.856 | 0.855 to 0.857 | 50 to 61 | 0 to 2 |
| Linear control, no hidden layer | PyTorch, 32-bit, processor | 0.856 | 0.855 to 0.856 | 53 to 55 | 0 |

How to read this:

- **The two implementations give the same result.** The means differ by 0.002 and each lies inside the other's range of seeds. Milestone 2 put the 95% interval for one run at 0.78 to 0.92, so a difference of this size carries no information.
- **The network still does not beat the linear control**, in either implementation.
- **The count at the default cut-off varies more than the ranking.** One PyTorch seed caught 68 frauds with 4 false alarms where the others caught 76 to 79 with 10 to 13. Its average precision, 0.858, is ordinary. That run simply sits at a more cautious point of the same trade-off, which is one more reason why milestone 4 chooses the cut-off from costs and does not use 0.5.

### Speed

The median time for one epoch, as each run recorded it. An epoch here is one pass over the 144,786 training rows followed by scoring the 47,445 validation rows. The runs were made one after another on 2026-12-26.

| Model | Trained by | Seconds per epoch | Seconds for 20 epochs |
|---|---|---|---|
| Network | Engine | 0.15 | 3.1 to 3.3 |
| Network | PyTorch, 32-bit, processor | 0.33 | 6.2 to 7.0 |
| Network | PyTorch, 64-bit, processor | 0.36 | 7.0 to 7.9 |
| Network | PyTorch, 32-bit, graphics processor | 0.48 | 9.5 to 10.5 |
| Linear control | Engine | 0.04 | 0.7 |
| Linear control | PyTorch, 32-bit, processor | 0.19 | 3.6 to 4.0 |

The from-scratch engine is about twice as fast as PyTorch on this network, and the graphics processor is the slowest of the three. That is not a general statement about PyTorch. An update of this network multiplies a few small matrices, which takes microseconds, and what remains is the fixed cost of each step: recording the operations, running the optimiser, and on the graphics processor moving work to the device and back. PyTorch pays more of that fixed cost per step than the engine does. The linear control shows it most clearly: there is almost no arithmetic left, and PyTorch takes five times as long.

A network large enough for arithmetic to dominate would reverse this. No such network was trained here, so that remains an expectation and not a measurement.

A whole command takes longer than its 20 epochs, because it also reads and prepares the 151 MB file and loads its libraries. Timed from start to finish on the final code, with nothing else running:

| Command | Runs timed | Seconds for the whole command |
|---|---|---|
| `python -m fraudnet.train_engine` | 3 | 5.7 to 5.8 |
| `python -m fraudnet.train_torch` | 3 | 11.8 to 12.5 |
| `python -m fraudnet.pytorch.parity` | 2 | 15.0 to 15.3 |
| `python -m pytest -q` | 2 | 38.8 to 40.4 |

How the time outside the epochs divides between reading the file and loading PyTorch was not measured.

Two further measurements were taken before the code was written and are in [ADR 004](adr/004-pytorch-model.md): PyTorch's `DataLoader` was four times slower than indexing tensors in memory, and PyTorch with one thread was faster than with its default of 20.

### Precision and device

With the same seed, the PyTorch script draws the same starting weights and the same shuffles whatever the precision or device. The runs still differ, because rounding differs.

| Compared, with the same seed | Largest difference in an epoch's validation average precision, over 5 seeds |
|---|---|
| 32-bit against 64-bit, both on the processor | 0.0029 |
| Processor against graphics processor, both 32-bit | 0.00035 on one seed; below 0.00000002 on the other four |

Rounding differences grow as training goes on, because each update starts from the slightly different weights the last one left. They do not grow into a different result: the mean over seeds is 0.857 in all three cases.

### Resuming

A run on the real data was interrupted and resumed, and compared with the same run left alone.

| Run | Epochs | Interrupted in epoch | Measurements of every epoch | Final weights |
|---|---|---|---|---|
| Default settings | 20 | 19 | Identical | Identical |
| No weight decay, `--patience 5`, up to 40 epochs | 14 (stopped early, epoch 9 kept) | 13 | Identical | Identical |

In the second run the best epoch came before the interruption, so the weights the resumed run ended with were taken from the checkpoint and not computed again. A second uninterrupted run with the same seed also reproduced the first exactly.

Both rows were measured again on the final code, after the review's fixes, with the same outcome. In that repetition the run folder was renamed between the interruption and the resumed run, and the interrupted folder held no `metrics.json`.

### Dropout on the overfitting run (exercise 5)

Milestone 2 found that this network overfits when the weight decay is taken away and training goes on for 40 epochs. Dropout is another guard against that, so it was tried in the weight decay's place. Each line is five runs of `train_torch`, seeds 0 to 4, made on 2026-12-26. The average precision is that of the last epoch, on the validation part.

| Weight decay | Dropout | Epochs | Average precision, mean of 5 seeds | Lowest and highest seed | Frauds caught at probability 0.5, of 96 | False alarms at probability 0.5 |
|---|---|---|---|---|---|---|
| 0.001 | none | 20 | 0.857 | 0.855 to 0.859 | 68 to 79 | 4 to 13 |
| none | none | 40 | 0.706 | 0.580 to 0.787 | 62 to 78 | 35 to 101 |
| none | 0.2 | 40 | 0.788 | 0.743 to 0.835 | 65 to 78 | 19 to 32 |
| none | 0.5 | 40 | 0.822 | 0.784 to 0.841 | 47 to 77 | 0 to 17 |
| 0.001 | 0.2 | 20 | 0.859 | 0.856 to 0.863 | 78 to 79 | 10 to 14 |

The first line is the default run, repeated from "The PyTorch network trained by its own script".

How to read this:

- **Dropout reduces the overfitting and does not remove it.** Without any guard the network ends at 0.706, with false alarms in the dozens. With a dropout rate of 0.2 it ends at 0.788, and with 0.5 at 0.822. Both are still short of the 0.857 that weight decay gives, and their seeds are spread over 0.06 to 0.09 where the default's agree to within 0.004.
- **The losses show the same thing.** Without a guard the training loss ends at 0.0009 and the validation loss at 0.016, about eighteen times as high (means of five seeds). With dropout the validation loss ends between 0.009 and 0.010: better, and still more than twice the 0.004 of the default run.
- **Added to weight decay, dropout changes nothing that can be told apart.** 0.859 against 0.857 is a difference of 0.002, inside the spread between seeds. Milestone 2 put the 95% interval for one run at 0.78 to 0.92.
- **Weight decay remains the better guard on this data**, as it did against early stopping in milestone 2. Only two dropout rates were tried, each with five seeds, and the layer sizes were left as they are. A larger network, where dropout is usually used, was not trained.
- **Dropout costs time here.** In seeds 2 to 4, during which nothing else ran on the machine, the median epoch took 0.45 to 0.49 seconds with dropout and 0.33 to 0.34 without. The likely reason, which was not measured separately, is that the layer draws a random number for each of the 48 hidden values of every row, and in a network this small that is a large share of the work.

A run with dropout was also interrupted and resumed on the real data: no weight decay, a rate of 0.2, 10 epochs, interrupted in epoch 6. On the processor and on the graphics processor, the resumed run gave the measurements of the uninterrupted one in every epoch and the same final weights, and a second uninterrupted run with the same seed was identical to the first.

One detail of the layer was measured while it was written. PyTorch's random numbers run from 0 up to, and not including, 1, so exactly 0 can come up. A first version of the layer dropped a value whenever its number was not above the rate, which at a rate of 0 dropped the values whose number was exactly 0: 5 of 160 million. The final version returns its input untouched at a rate of 0, as PyTorch's own layer does, and dropped none of the same 160 million.

### The learning-rate schedule (exercise 6)

With `--schedule warmup-cosine` the learning rate no longer stays at 0.001. It rises in equal steps over the first 5% of the updates and then falls to zero along half a cosine wave. Each line is five runs of `train_torch`, seeds 0 to 4, made on 2026-12-26. The average precision is that of the last epoch, on the validation part.

| Weight decay | Learning rate | Epochs | Average precision, mean of 5 seeds | Lowest and highest seed | Frauds caught at probability 0.5, of 96 | False alarms at probability 0.5 |
|---|---|---|---|---|---|---|
| 0.001 | constant | 20 | 0.857 | 0.855 to 0.859 | 68 to 79 | 4 to 13 |
| 0.001 | warm-up, then cosine | 20 | 0.855 | 0.849 to 0.861 | 72 to 79 | 9 to 15 |
| none | constant | 40 | 0.706 | 0.580 to 0.787 | 62 to 78 | 35 to 101 |
| none | warm-up, then cosine | 40 | 0.800 | 0.763 to 0.828 | 74 to 80 | 33 to 55 |

The first and third lines are repeated from the tables above.

How to read this:

- **With the default settings the schedule changes nothing that can be told apart.** 0.855 against 0.857 is a difference of 0.002, inside the spread between seeds. The default run was already training well at a constant rate, so there was little for a schedule to improve.
- **Without weight decay it limits the overfitting, as a side effect.** The run ends at 0.800 where the constant rate ends at 0.706, and the validation loss ends at 0.007 where it had ended at 0.016. A schedule is not built as a guard against overfitting. It helps here because the learning rate falls towards zero, so the late epochs, in which the damage is done, change the weights less and less. In seed 0 the validation average precision was 0.809 after epoch 10 and 0.814 after epoch 40.
- **It still falls short of weight decay**, by 0.06, and its false alarms stay in the dozens. Side by side, the default run with weight decay scores 0.857 after its 20 epochs. On the run without weight decay, of up to 40 epochs, the figures are: early stopping 0.827 (milestone 2, with the engine), dropout at a rate of 0.5 0.822, the schedule 0.800, dropout at a rate of 0.2 0.788, and no guard 0.706. Those four guards overlap in their ranges of seeds, so their order among themselves is not established. Each of them is clearly below weight decay and clearly above no guard on the mean, though the lowest dropout seed at 0.2 is below the highest seed with no guard.
- **Only one shape of schedule was tried**: a warm-up of 5% and a decay to zero, at the default learning rate.

The learning rates of a real run were also recorded, update by update, in a run of 10 epochs (2,830 updates, of which 142 are warm-up). The first update was made at 0.000007, which is 0.001 divided by 142. The rate reached 0.001 at update 141, the last of the warm-up, stood at 0.0005 half-way down, and the last update was made at 3.4e-10. It rose at every update of the warm-up and fell at every update after it.

That run was also interrupted in epoch 6 and resumed. The resumed run gave the measurements of the uninterrupted one in every epoch and the same final weights, and a second uninterrupted run with the same seed was identical to the first.

## Evidence

Command: `python -m pytest -q`, run on 2026-12-26 with the versions above, with the dataset file present and a graphics processor available.

Result: 427 passed, none skipped, and no expected failures left. `ruff check` and `ruff format --check` report no findings.

Two earlier runs on the same day show the exercises being closed. Before either was written the result was 402 passed and 25 expected failures; that is the state the two reviews and the planted-bug runs below refer to. After exercise 5 it was 415 passed and 12 expected failures. The 25 exercise tests have all moved from expected failures to passes.

Before this milestone the result was 246 passed. Of the 181 new passing tests, 174 are the PyTorch side, 25 of them the tests of the two exercises, and 3 are the import rules. The other 4 were added to the tests of the engine's script, `tests/test_train_engine.py`: one for the time-of-day flag, and three for the order in which a run folder is written. The remaining tests of milestones 1 and 2 are unchanged and still pass.

The suite also ran on GitHub's servers when the pull request for this milestone was opened, on 2026-12-26. That was its first run on Linux, and the first with a PyTorch other than the one on the laptop: Python 3.12.16, NumPy 2.5.5, and PyTorch 2.16.0 in its CPU build.

| Job | Result | Skipped, and why |
|---|---|---|
| Lint, and tests without PyTorch | `ruff check` and `ruff format --check` without findings; 236 passed | 13: the 7 test files that need PyTorch, and 6 tests that need the dataset file |
| Tests with PyTorch | 391 passed, 24 expected failures | 12: 7 tests that need the dataset file, and 5 that need a graphics processor, one of them an exercise test |

So the tests that compare the two implementations, which ask for a relative agreement of 1e-9, and the tests that require a resumed run to equal an uninterrupted one exactly, also pass on a second machine and a second version of PyTorch. The comparisons on the real data were not made there, since the dataset is not in the repository.

What the passing tests establish:

- **The PyTorch network has the engine's architecture and starting scheme.** The same layers and the same number of weights; He initialisation and zero biases, decided by the generator it is given and by nothing else.
- **Weights copied from the engine give the engine's scores**, including for square layers, where a missing transpose would raise no error.
- **PyTorch follows the engine through whole training runs.** With the same starting weights and batches, every epoch's training loss, validation loss and average precision agree to a relative 1e-9, and so do the final weights. This is checked with the default network, with a class weight, without weight decay, with no hidden layer, with three hidden layers, and with early stopping, where both must stop at the same epoch and keep the same weights. A seventh check runs two epochs on the real file and is skipped when the file is absent.
- **The figures the parity check reports are themselves right.** Runs that agree cannot show this, because a comparison that always answered zero would pass too. So the weight comparison is given two models that differ in one known value, in each of the six weight and bias arrays of a three-layer network and in both directions, and must find it. The whole check is also run once with PyTorch alone given twice the learning rate, and must report that the two runs differ. The relative difference is checked against a case worked by hand. With a learning rate of zero the recorded movement of the weights is exactly zero. Every flag of the parity command is shown to reach the comparison, together with the training and validation rows and nothing of the test part, and every setting of the comparison is shown to reach both training runs.
- **The training loop measures honestly.** Batches run in training mode and scoring runs in evaluation mode without gradient bookkeeping, also in the second epoch, after an evaluation has happened. The epoch's loss is the mean over rows. The validation loss carries no class weight. A schedule moves after each update and not before it, so the first update is made with the first learning rate.
- **Early stopping keeps the right weights.** The weights of the best epoch are kept, the first on a tie, and they are a copy that later updates cannot change.
- **A resumed run is the run that never stopped.** Interrupted and resumed, a run gives exactly the measurements and weights of an uninterrupted one: plain, with early stopping when the best epoch came before the interruption, with a learning-rate schedule, with dropout, and with dropout on the graphics processor. The last three use stand-ins for the two exercises: a simple falling schedule, and PyTorch's own dropout layer. A schedule that answers with NumPy's kind of number can be resumed as well.
- **A run is continued only as the run it was.** Each setting that decides what a run computes is changed in turn, and each time the checkpoint is refused with a message that names that setting and no other. A checkpoint is also refused when a single value differs from the data the run was started on: one feature or one label, in the middle of the training part or of the validation part. A run folder that was moved, and a data file under another path, do not prevent resuming.
- **Saved files hold only tensors and plain values.** Each of the two loaders refuses a file that holds any other kind of object. A write that fails half-way leaves the previous checkpoint in place.
- **`metrics.json` never describes a model that is not beside it.** In both scripts, a run that fails while saving its model leaves no summary in the folder, also when an earlier run had left one there, and the model file exists before the summary is written. A run that fails earlier, while training, leaves the earlier run's model and its summary byte for byte as they were.
- **`--device cuda` is obeyed.** The model and its batches are on the graphics processor while training with the flag, and on the processor without it.
- **The saved model is the measured model.** Reloading `model.pt` with nothing but the file and scoring the validation rows gives exactly the average precision, loss and counts at probability 0.5 written to `metrics.json`, in 32-bit and in 64-bit, without and with early stopping, and with dropout.
- **Nothing reaches training that should not.** A run in which the test part can be counted but raises an error on any other use completes with the same weights. Training with other validation rows and labels gives bit-for-bit the same weights.
- **The two scripts write the same layout** of `metrics.json`. In the PyTorch script the learning rate, the weight decay, the batch size, the precision, the seed, the hidden sizes, the class weight and the time-of-day flag are each shown to reach the training.
- **The import rules hold.** The engine, the data code and `train_engine` import in a fresh interpreter without loading PyTorch, and no file outside `pytorch/` and `train_torch.py` contains an import of it. (True when this was written. Milestone 4 added a second script that imports it, `score_torch.py`, and the test now allows the package and those two scripts.)
- **The dropout layer of exercise 5 does what its description says.** In evaluation it returns its input. In training, at rates of 0.2, 0.5 and 0.8, the share of 100,000 values it drops is within 0.01 of the rate, every surviving value is divided by 1 minus the rate, and the average stays where it was. The choice is made afresh for every value on every call. The precision of the input is kept, and the gradient flows through the survivors only. The choices come from PyTorch's seeded generator, so the same seed drops the same values, and the layer works on the graphics processor. The training script repeats a run with dropout from its seed.
- **The schedule of exercise 6 follows its formula.** With 20 warm-up updates out of 100, the factor is 0.05 at the first update, 0.5 at the tenth and 1 at the twentieth. In the decay it is 1 at the start, then 0.854, 0.5 and 0.146 after each further quarter, and 0 at the end and at any update after it. It rises at every warm-up update and falls at every update after, stays between 0 and 1, and is a plain number. With a single warm-up update it starts at the full rate. The training script runs with it.

Commands for the results, run from the repository root on 2026-12-26:

```bash
for seed in 0 1 2 3 4; do python -m fraudnet.pytorch.parity --seed $seed --run-dir runs/parity-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --seed $seed --run-dir runs/engine-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --hidden --seed $seed --run-dir runs/engine-linear-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --seed $seed --run-dir runs/torch-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --float64 --seed $seed --run-dir runs/torch64-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --device cuda --seed $seed --run-dir runs/torch-cuda-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --hidden --seed $seed --run-dir runs/torch-linear-seed$seed; done
```

Commands for the dropout table, run on 2026-12-26 after exercise 5 was written:

```bash
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --weight-decay 0 --epochs 40 --seed $seed --run-dir runs/torch-no-decay-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --weight-decay 0 --dropout 0.2 --epochs 40 --seed $seed --run-dir runs/dropout-0.2-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --weight-decay 0 --dropout 0.5 --epochs 40 --seed $seed --run-dir runs/dropout-0.5-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --dropout 0.2 --seed $seed --run-dir runs/dropout-0.2-with-decay-seed$seed; done
```

Commands for the schedule table, run on 2026-12-26 after exercise 6 was written:

```bash
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --schedule warmup-cosine --seed $seed --run-dir runs/schedule-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_torch --weight-decay 0 --epochs 40 --schedule warmup-cosine --seed $seed --run-dir runs/schedule-no-decay-seed$seed; done
```

Each parity run writes its comparison to `parity.json`, and each training run its measurements, including the seconds per epoch, to `metrics.json`.

What this evidence does not establish:

- **Performance on unseen data.** Every figure is a validation figure, and the settings were chosen on the validation part in milestone 2. The test part is for milestone 4.
- **Agreement to the last digit on another machine or another version.** The parity runs on the real data were made on one machine with one version each of NumPy and PyTorch. On GitHub's Linux servers, with a newer PyTorch, only the tests ran, on small files, and the tests would accept a difference a million times larger than the one measured here.
- **That a graphics processor always repeats a run.** One test interrupts and resumes a short run on the graphics processor and requires the result of the uninterrupted run, exactly. It passed every time it was run here. PyTorch does not promise that in general. Two runs of 10 epochs with dropout on the graphics processor, with the same seed, were compared on the real data and were identical; no two full-length runs were.
- **That PyTorch would be slower on a larger network.** See Speed.
- **What the schedule does elsewhere.** One shape was tried, at one learning rate, on this small network and on the validation part only.
- **What dropout does elsewhere.** It was tried at two rates, on this small network and on the validation part only. Nothing here says how it behaves on a larger network or at other rates.
- **That `metrics.json` is always written whole.** It is written directly, and not to a second file that is then renamed, as the checkpoint is. A failure during that one write could leave a cut-off file. This was read from the code by the second reviewer and not tried. Such a file would not open as a summary, so it could not be mistaken for the description of another model.

Seven parts of the evidence came from one-off scripts that are not in the repository: the measurements for ADR 004, the tables under "Precision and device", the resuming check on the real data, the comparison of runs made before and after the fixes (see Review), the resuming check with dropout and the count of dropped values at a rate of 0, the learning rates and the resuming check of a run with the schedule, and the planted-bug runs described next. The tables under "The two implementations agree", "The PyTorch network trained by its own script" and "Speed" are read from the files the commands above write, and can be repeated with those commands.

## Planted bugs

Bugs were planted in a scratch copy of the code, one at a time, and the whole test suite was run against each. A bug the tests do not notice shows a gap in the tests. Examples: a weight copied without its transpose, the optimiser's state left out of a restored checkpoint, scoring left in training mode, the best weights stored without copying them, `AdamW` in place of Adam, the class weight computed from validation labels.

The list grew with each review, and every bug that got through led to a test.

| Run | Bugs planted | Caught | What got through, and what was done |
|---|---|---|---|
| Before the first review | 59 | 58, then all 59 | A model file that kept its weights on the graphics processor. The test reloaded the model and looked at the result, which hid where the file's tensors lived. The test now looks at the file itself. |
| After the first review's fixes: the 59, the 28 the first reviewer had planted, and 19 aimed at the fixes | 106 | 103 | Three of the reviewer's 28. The validation loss taken from the last 8,192 rows only, which the small test files never reach. A schedule accepted for a run of a single update. The starting weights drawn from the output layer backwards. A test was added for each. |
| On the final code: those 106, and 8 aimed at the changes made since | 114 | 114 | Nothing. |

The two reviewers also planted bugs of their own, in their own copies, as recorded under Review.

Both exercises were written in the scratch copy as well, to check their tests. The 25 exercise tests pass against those solutions, and against a second correct solution of exercise 6 that is written with NumPy; with either, the rest of the suite passes too. Twelve deliberately wrong solutions each fail at least one exercise test. Nine are from before the review, for example dropout that does not scale up the surviving values, or a schedule whose warm-up starts at zero. Three are the first reviewer's: dropout that fails on the graphics processor, and two that draw their random choices from outside PyTorch's seeded generator.

One limit: the scratch copies do not hold the dataset file, so the seven tests that need it are skipped in these runs. A bug that only those tests would catch counts as missed here. No such bug remained on the final code.

## Review

The code, the tests and this record were reviewed on 2026-12-26 by a reviewer working in a fresh context, which had not seen any of it being written. It was asked to report defects and gaps against the stated requirements, and not matters of style.

**Verdict: changes requested.** Twelve findings: three defects, seven gaps in the tests, and two about statements in the documents. None of them changes a figure under Results. All twelve are fixed.

That the figures are unchanged was also measured, on the final code and after both reviews. With seed 0, `python -m fraudnet.pytorch.parity`, `python -m fraudnet.train_engine` and `python -m fraudnet.train_torch` were each run again on the real data. Each gave the measurements of the run recorded under Results in every one of its 20 epochs, and the parity run the same largest weight difference, 3.3e-16. Seeds 1 to 4 were not run again.

What the reviewer confirmed with its own scripts, before the fixes:

- The parity figure for seed 0 on the real data, 3.3e-16, with a comparison it wrote itself.
- That `train_engine`, rewritten on top of `runs.py`, gives the measurements it gave before.
- That the tests which do not need PyTorch pass when PyTorch cannot be imported.
- That an interrupted run resumes exactly, in four combinations of settings.
- That the tables under Results match the files under `runs/`.

| # | Finding | Kind | What was done |
|---|---|---|---|
| 1 | A correct solution of exercise 6 written with NumPy returns NumPy's own kind of number. The learning rate then became one too, went into the checkpoint, and the restricted loader refused the file. Any run with `--schedule warmup-cosine` could not have been resumed. | Defect, blocking | `make_schedule` turns the factor into a plain number. A test interrupts and resumes a run whose schedule answers with NumPy numbers. |
| 2 | The two figures the parity check reports were not themselves tested. The tests still passed with the weight difference always 0, with only the last layer compared, with the biases left out, and with the sign of a relative difference kept. | Gap in the tests | The weight comparison is now a function of its own, tested on two models that differ in one known value, in each of six arrays and in both directions. The relative difference is tested against a case worked by hand. |
| 3 | This record said the parity check covers the batching and the evaluation. Both sides share those two functions, and the script's own shuffling is not run by the check. | Overstated claim | The claim under "The two implementations agree" is narrowed, and says where the shared parts are tested. |
| 4 | `--device cuda` could be ignored without a test failing: the summary only repeats the flag. | Gap in the tests | The tests now record where the model and its batches are while training, with and without the flag. |
| 5 | The tests of exercise 5 accepted a dropout layer that fails on the graphics processor, and one that draws its random choices from outside PyTorch's seeded generator, which a repeated or resumed run cannot reproduce. | Gap in the tests | Three more exercise tests: the same seed gives the same choices, the layer works on the graphics processor, and the script repeats a run with dropout from its seed. |
| 6 | The refusal of a checkpoint written under other settings was tested for the learning rate only. | Gap in the tests | Each setting is changed in turn, and the refusal must name that setting and no other. |
| 7 | The tests passed with the schedule moved before the update, which skips the first learning rate. | Gap in the tests | A test records the rate each update was made with. |
| 8 | Nothing checked that the two loaders use the restricted mode. | Gap in the tests | Both loaders now ask for it by name and do not rely on the default. A test gives each a file that holds another kind of object and requires a refusal. |
| 9 | The parity command could ignore most of its flags, and compare a run other than the one asked for. | Gap in the tests | One test checks that every flag, and the training and validation rows, reach the comparison. Another checks that every setting of the comparison reaches both training runs. |
| 10 | A run could be resumed on other data. The settings hold the path of the data file, not what is in it. | Defect, minor | The checkpoint stores a fingerprint of the training and validation arrays. A run is refused if a single value differs. The test part is not read for it. |
| 11 | `metrics.json` was written before the model. A run that failed while saving its model left a summary of the new run beside the model of an earlier one. `train_engine` has had the same order since milestone 2. | Defect, minor | Both scripts write the model file first and the summary last, and remove an earlier run's summary just before the model is replaced. The first version of this fix removed it too early; see the second review. |
| 12 | Wrong statements: the test counts in this record were out of date, it called the tests of earlier milestones unchanged although one had been added, and two docstrings named a test file at the wrong path. | Documents | The docstrings were corrected at once. The counts were corrected after the second review, which found them still out of date. |

What the review did not cover: the parity runs of seeds 1 to 4, the timings in ADR 004, the 59 planted bugs of the first run, the README, and any other machine or version of PyTorch.

### The second review, of the fixes

The fixes are a change of their own, so they were reviewed as well: by a second reviewer in a fresh context, which was given the code as it stood at the first review and the code after the fixes, and asked the same narrow question.

**Verdict: changes requested.** Ten of the twelve fixes were closed. Four findings remained, one of them a defect that a fix had introduced. None changes a figure under Results. All four are fixed.

| | Finding | Kind | What was done |
|---|---|---|---|
| A | The fix for finding 11 removed the earlier summary before training started. A run that then failed while training left the earlier run's model in the folder without its summary, although the two still belonged together. The reviewer reproduced it on a copy of a real run folder. | Defect, minor, introduced by a fix | The earlier summary is now removed at the last moment, just before the model is replaced. A test in each script fails a run while it trains and requires the earlier model and summary to be unchanged, byte for byte. |
| B | Finding 2 was only partly closed. The weight comparison was tested, but nothing checked that the parity check uses it: a check that always reported a difference of zero passed every test, and hid a second planted bug that the parity tests otherwise catch. | Gap in the tests | A test runs the whole check with PyTorch alone given twice the learning rate. The check must report a weight difference and a loss difference, and the tests' own acceptance rule must reject the result. |
| C | Finding 12 was not closed: the test counts in this record were still the old ones. | Documents | Corrected, after the last change to the tests. |
| D | The test for finding 10 changed only the first value of an array. A fingerprint that leaves out the middle of a large array passed it. The fingerprint as delivered was correct. | Gap in the tests | The test now changes one value in a middle row and a middle column, for the features and the labels of both parts. |

What the second reviewer confirmed with its own scripts:

- **The fingerprint.** The smallest possible change to each of 6,270 training and validation values changed it, every time. Data cut into rows of another length, with parts swapped, or in another number type gave no equal fingerprints. It never reads the test part.
- **Resuming.** With the two paths no longer compared, it found no run that is resumed and should have been refused. A resume that is refused, or finds no checkpoint, leaves an existing `metrics.json` in place.
- **The exercise tests.** A correct dropout layer passes them, and four wrong ones each fail.
- **Its own planted bugs.** It planted 59, and 55 were caught. The four that were not are two variants each of findings B and D.

What the second review did not cover: the changes to the documents other than the counts, the result tables, the timings, the README, a machine without a graphics processor, and other versions of PyTorch and NumPy. Its planted bugs were run without the dataset file, so the seven tests that need the file were skipped in those runs.

### Confirmation of the second review's fixes

The same reviewer then checked the four fixes. **Verdict: approved.** All four findings are closed, and it found no new defect.

- **Planted bugs.** It planted 20 more in a copy of the final code, around the four fixes, and each failed at least one test.
- **The run folder, step by step.** In both scripts it started a second run in the folder of a finished one and made the second run fail at eight points, from the middle of training to just after the summary was written. It then scored the saved model and compared it with whatever summary was left. Every summary that could be read described the model beside it. For the PyTorch script, `--resume` then finished the run correctly in all eight cases.

It named three edge cases and counted none of them as a finding:

| Case | What happens | How it was established |
|---|---|---|
| The run fails half-way through writing `metrics.json` | A cut-off file is left that does not open as a summary. It cannot describe another model, but the folder then holds neither a true summary nor none. Milestone 2 wrote the file the same way. | Read from the code |
| Another program holds `metrics.json` open, on Windows | The run stops with an error after training. The earlier model and its summary stay as they were and still belong together. | Tried |
| Two runs write to the same folder at the same time | Their files could be mixed. Nothing in the project claims to support this. | Read from the code |

What the confirmation did not cover: this record beyond the test counts and the paragraph about `metrics.json`, the seven tests that need the dataset file, and a failure of the model file at its final rename. From the code, that last failure would leave the earlier model with no summary.

## Decisions made during implementation

- **The parts common to both training scripts moved to `runs.py`.** `train_engine.py` was rewritten on top of it. A run of the rewritten script with seed 0 gave the measurements of the run made before the change, in every epoch, and the tests of milestone 2 pass unchanged. One key was added to `metrics.json`: `implementation`, which says which network was trained.
- **The optimiser is built in one function, `make_optimizer`**, used by the training script and by the parity check. The parity check then covers the script's choice of optimiser, and not only its own.
- **The stopping rule is asked before an epoch starts, not after it ends.** The epochs that run are the same. The difference is that a resumed run which had already stopped does not train one epoch more.
- **Each function of the loop sets the mode it needs.** `train_one_epoch` calls `model.train()` and scoring calls `model.eval()`, so no order of calls can leave the model in the wrong mode.
- **The model file is written from the processor's copy of the weights**, so that it opens on a machine without a graphics processor.
- **The number of threads is left at PyTorch's default.** One thread was faster in the measurement for ADR 004. Fixing the count would tune the script to this network on this machine, for a saving of about two seconds per run.
- **Resuming needs the settings of the interrupted run, and the rows it was trained on.** Every setting that decides what the run computes is compared. That includes the number of epochs, so a finished run cannot be extended by resuming it; it has to be run again. After the review a fingerprint of the training and validation arrays was added to the checkpoint, because the settings name the data file and say nothing of its content. With the fingerprint in place, the path of the data file and the path of the run folder are no longer compared: they say where things are, not what the run computes, and comparing them refused a run that had only been moved.
- **A run folder is written in an order that keeps its summary true.** When a run has finished training, the earlier run's `metrics.json` is removed, then the model file is replaced, then the new summary is written. This was changed after the first review, in both scripts. The first version of the change removed the earlier summary before training, which the second review showed to be too early: a run that failed while training left an earlier model without the summary that still described it.
- **Checkpoints written before the fingerprint was added are refused.** They do not hold one. Only run folders on the author's machine are affected, since `runs/` is not in the repository.
- **The two loaders ask for PyTorch's restricted mode by name.** It is the default in the version used here, and a default can change.
- **A schedule's factor is turned into a plain number before PyTorch sees it.** Otherwise a solution of exercise 6 written with NumPy would put a NumPy number into the checkpoint, which the restricted loader refuses.
- **The exercise tests live with the other PyTorch tests**, in `tests/pytorch/`, so that everything in that folder has one rule: it is skipped when PyTorch is not installed.
- **The tests now also run on GitHub, on every pull request and every push to `main`** (`.github/workflows/ci.yml`). There are two jobs, because the project has two sets of dependencies. One installs only what `pyproject.toml` lists, checks that PyTorch is absent, and runs the lint checks and the tests; that holds the rule that the engine, the data code and `train_engine` need NumPy alone. The other adds the CPU build of PyTorch and first checks that it imports, since the PyTorch tests would otherwise skip themselves and the job would pass having tested nothing. Neither job has the dataset or a graphics processor. (True when this was written. Milestone 4 added scikit-learn to the second job, and milestone 5 added a third job, with FastAPI and without PyTorch or scikit-learn.)

## Open items

| Item | Owner | Where | Status |
|---|---|---|---|
| Exercise 5: write `Dropout.forward` (drop a random share of the hidden values in training, and nothing in evaluation) | Repository author | `src/fraudnet/pytorch/model.py` | Done on 2026-12-26 |
| Exercise 6: write `warmup_cosine` (the learning-rate factor: a linear warm-up, then half a cosine wave down to zero) | Repository author | `src/fraudnet/pytorch/schedule.py` | Done on 2026-12-26 |
| Remove the expected-failure markers of an exercise once its tests pass | Repository author | `tests/pytorch/test_exercises_5_and_6.py` | Done for both on 2026-12-26 |

No open items remain. Each exercise is switched on by a flag of `train_torch` that is off by default: `--dropout` for exercise 5 and `--schedule warmup-cosine` for exercise 6. The code around both was written and tested with stand-ins before the exercises were done: the model places the dropout layers, the loop moves a schedule one step per update, and a checkpoint carries what both need in order to resume. Both have been tried on the real data; see "Dropout on the overfitting run" and "The learning-rate schedule" under Results.

## Next

Milestone 4: evaluation. A gradient-boosted tree baseline, precision and recall, a cut-off chosen from costs, calibration, and the one measurement on the test part that every milestone so far has left untouched.
