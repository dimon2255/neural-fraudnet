"""Tests for the two pieces of milestone 3 left as exercises.

Until an exercise is written its tests are reported as `xfail` (expected
failure). Once it is written correctly they are reported as `XPASS`; remove
the marker then, so the test guards the code from that point on.

Skipped when PyTorch is not installed.
"""

import json
import math

import pytest

torch = pytest.importorskip("torch")

from fraudnet.pytorch.model import Dropout, TorchMLP
from fraudnet.pytorch.schedule import warmup_cosine
from fraudnet.train_torch import main

exercise_5 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 5: Dropout.forward is not written yet"
)
exercise_6 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 6: warmup_cosine is not written yet"
)

# ------------------------------------------------------------------ exercise 5


def values(shape=(2000, 50), seed=0):
    """Values between 1 and 2: none is zero, so a zero in the output was dropped."""
    return 1.0 + torch.rand(shape, generator=torch.Generator().manual_seed(seed))


@exercise_5
def test_dropout_changes_nothing_in_evaluation_mode():
    layer = Dropout(0.5).eval()
    x = values()

    assert torch.equal(layer(x), x)


@exercise_5
def test_dropout_at_rate_zero_changes_nothing_in_training_mode():
    layer = Dropout(0.0).train()
    x = values()

    assert torch.equal(layer(x), x)


@exercise_5
@pytest.mark.parametrize("p", [0.2, 0.5, 0.8])
def test_in_training_each_value_is_dropped_or_scaled_up(p):
    torch.manual_seed(0)
    layer = Dropout(p).train()
    x = values()

    out = layer(x)

    assert out.shape == x.shape
    kept = out != 0
    torch.testing.assert_close(out[kept], x[kept] / (1 - p))  # the survivors are divided by 1 - p
    # 100,000 values: the share dropped is within 0.01 of the rate.
    assert (~kept).float().mean().item() == pytest.approx(p, abs=0.01)


@exercise_5
def test_dropout_keeps_the_average_where_it_was():
    torch.manual_seed(1)
    layer = Dropout(0.3).train()
    x = values()

    assert layer(x).mean().item() == pytest.approx(x.mean().item(), rel=0.01)


@exercise_5
def test_dropout_makes_a_fresh_choice_for_every_value_on_every_call():
    torch.manual_seed(2)
    layer = Dropout(0.5).train()
    x = values(shape=(200, 50))

    first, second = layer(x) != 0, layer(x) != 0

    assert not torch.equal(first, second)  # another call, another mask
    # The choice is made per value: no row and no column is kept or dropped as a whole.
    for axis in (0, 1):
        kept_share = first.float().mean(dim=axis)
        assert 0.0 < kept_share.min().item() and kept_share.max().item() < 1.0


@exercise_5
def test_dropout_keeps_the_precision_of_its_input():
    layer = Dropout(0.5).train()

    assert layer(values().double()).dtype == torch.float64
    assert layer(values()).dtype == torch.float32


@exercise_5
def test_the_gradient_flows_through_the_survivors_only():
    torch.manual_seed(3)
    layer = Dropout(0.25).train()
    x = values(shape=(100, 20)).requires_grad_()

    out = layer(x)
    out.sum().backward()

    kept = out != 0
    assert torch.count_nonzero(x.grad[~kept]) == 0
    torch.testing.assert_close(x.grad[kept], torch.full_like(x.grad[kept], 1 / (1 - 0.25)))


@exercise_5
def test_a_network_with_dropout_is_random_in_training_and_fixed_in_evaluation():
    torch.manual_seed(4)
    model = TorchMLP(in_features=4, hidden_sizes=[64], dropout=0.5)
    x = values(shape=(10, 4))

    model.train()
    assert not torch.equal(model(x), model(x))
    model.eval()
    assert torch.equal(model(x), model(x))


@exercise_5
def test_dropout_draws_its_choices_from_pytorchs_seeded_generator():
    # A repeated run and a resumed run both rely on this. The training script
    # seeds PyTorch's generator and the checkpoint stores it. Choices drawn
    # from anywhere else (NumPy, Python's `random`) would not come back.
    layer = Dropout(0.5).train()
    x = values(shape=(200, 50))

    torch.manual_seed(7)
    first = layer(x)
    torch.manual_seed(7)
    again = layer(x)
    torch.manual_seed(8)
    other = layer(x)

    assert torch.equal(again, first)  # the same seed, the same values dropped
    assert not torch.equal(other, first)  # another seed, other values


@exercise_5
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics processor here")
def test_dropout_works_on_the_graphics_processor_too():
    # The random numbers have to be made where `x` is. `torch.rand_like(x)`
    # does that; `torch.rand(x.shape)` always makes them on the processor.
    torch.manual_seed(5)
    layer = Dropout(0.5).train()
    x = values().to("cuda")

    out = layer(x)

    assert out.device == x.device
    kept = out != 0
    torch.testing.assert_close(out[kept], x[kept] / 0.5)
    assert (~kept).float().mean().item() == pytest.approx(0.5, abs=0.01)


def script_history(path, run_dir, *extra):
    main(["--data", str(path), "--run-dir", str(run_dir), "--epochs", "2", *extra])
    summary = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return summary, [
        (epoch["train_loss"], epoch["validation_loss"], epoch["validation_average_precision"])
        for epoch in summary["history"]
    ]


@exercise_5
def test_the_script_trains_with_dropout_and_repeats_the_run_from_its_seed(csv_file, tmp_path):
    path, _ = csv_file

    summary, first = script_history(path, tmp_path / "first", "--dropout", "0.2")
    _, again = script_history(path, tmp_path / "again", "--dropout", "0.2")
    _, without = script_history(path, tmp_path / "without")

    assert summary["settings"]["dropout"] == 0.2
    assert len(first) == 2
    assert again == first  # the same seed, the same run
    assert without != first  # and dropout did take part in the training


# ------------------------------------------------------------------ exercise 6


@exercise_6
@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 0.05),  # warm-up: one twentieth at the first update
        (9, 0.5),
        (19, 1.0),  # the last warm-up step reaches the full learning rate
        (20, 1.0),  # the decay starts from the full learning rate
        (40, 0.5 * (1 + math.cos(math.pi * 0.25))),  # a quarter of the way down: 0.854
        (60, 0.5),  # half-way down
        (80, 0.5 * (1 + math.cos(math.pi * 0.75))),  # three quarters of the way: 0.146
        (100, 0.0),  # the end of the run
        (150, 0.0),  # and it stays there
    ],
)
def test_warmup_cosine_at_known_points(step, expected):
    # Twenty warm-up steps, then eighty steps of decay.
    assert warmup_cosine(step, warmup_steps=20, total_steps=100) == pytest.approx(
        expected, abs=1e-12
    )


@exercise_6
def test_warmup_cosine_rises_then_falls_and_stays_between_zero_and_one():
    factors = [warmup_cosine(step, warmup_steps=20, total_steps=300) for step in range(301)]

    assert all(isinstance(factor, float) for factor in factors)
    assert all(0.0 <= factor <= 1.0 for factor in factors)
    rising, falling = factors[:20], factors[20:]
    assert all(later > earlier for earlier, later in zip(rising, rising[1:], strict=False))
    assert all(later < earlier for earlier, later in zip(falling, falling[1:], strict=False))
    assert max(factors) == 1.0


@exercise_6
def test_warmup_cosine_with_a_single_warmup_step_starts_at_the_full_rate():
    assert warmup_cosine(0, warmup_steps=1, total_steps=10) == pytest.approx(1.0)
    assert warmup_cosine(1, warmup_steps=1, total_steps=10) == pytest.approx(1.0)
    assert warmup_cosine(10, warmup_steps=1, total_steps=10) == pytest.approx(0.0, abs=1e-12)


@exercise_6
def test_the_script_trains_with_the_schedule(csv_file, tmp_path):
    path, _ = csv_file

    main(
        [
            "--data",
            str(path),
            "--run-dir",
            str(tmp_path),
            "--epochs",
            "2",
            "--schedule",
            "warmup-cosine",
        ]
    )

    summary = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert summary["settings"]["schedule"] == "warmup-cosine"
    assert len(summary["history"]) == 2
