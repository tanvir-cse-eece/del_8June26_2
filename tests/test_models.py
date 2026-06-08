import torch

from realrf.models import SpectralTemporalEncoder
from realrf.module import RealRFModule, supervised_contrastive_loss


def test_spectral_temporal_encoder_shape() -> None:
    encoder = SpectralTemporalEncoder(
        width=8,
        embedding_dim=32,
        dropout=0.0,
        branch_mode="both",
    )
    output = encoder(torch.randn(4, 2, 256))
    assert output.shape == (4, 32)
    assert torch.isfinite(output).all()


def test_module_loss_is_finite_for_multiple_sources(tmp_path) -> None:
    module = RealRFModule(
        source_names=["source_a", "source_b"],
        class_counts={"source_a": 3, "source_b": 2},
        class_names={
            "source_a": ["a", "b", "c"],
            "source_b": ["x", "y"],
        },
        model_cfg={
            "name": "stemrf",
            "width": 8,
            "embedding_dim": 32,
            "projection_dim": 16,
            "dropout": 0.0,
            "branch_mode": "both",
            "compile": False,
        },
        loss_cfg={"contrastive_weight": 0.2, "temperature": 0.1},
        optimizer_cfg={"lr": 0.001, "weight_decay": 0.0001, "warmup_fraction": 0.0},
        run_dir=tmp_path,
    )
    batch = {
        "iq": torch.randn(6, 2, 256),
        "label": torch.tensor([0, 1, 0, 0, 1, 1]),
        "source": torch.tensor([0, 0, 0, 1, 1, 1]),
    }
    loss, parts = module.compute_training_loss(batch)
    assert torch.isfinite(loss)
    assert torch.isfinite(parts["classification_loss"])
    assert torch.isfinite(parts["contrastive_loss"])


def test_contrastive_loss_has_paired_positives() -> None:
    first = torch.randn(4, 8)
    second = torch.randn(4, 8)
    labels = torch.arange(4)
    loss = supervised_contrastive_loss(first, second, labels, temperature=0.1)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
