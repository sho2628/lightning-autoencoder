import lightning as L
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import LitAutoEncoder


class TestLitAutoEncoder:
    @pytest.fixture(scope="class")
    def model(self) -> LitAutoEncoder:
        encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
        decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))
        return LitAutoEncoder(encoder, decoder)

    @pytest.mark.parametrize("batch_size", [1, 4, 16])
    def test_output_shape(self, model: LitAutoEncoder, batch_size: int) -> None:
        dummy_x = torch.randn(batch_size, 28 * 28)
        z = model(dummy_x)
        x_hat = model.decoder(z)

        assert z.shape == (batch_size, 3)
        assert x_hat.shape == (batch_size, 28 * 28)

    def test_invalid_input_dimension_raises_error(self, model: LitAutoEncoder) -> None:
        invalid_x = torch.randn(4, 100)
        with pytest.raises(RuntimeError):
            model(invalid_x)

    def test_training_step_fast_dev_run(self, model: LitAutoEncoder) -> None:
        dummy_images = torch.randn(8, 1, 28, 28)
        dummy_labels = torch.zeros(8, dtype=torch.long)
        loader = DataLoader(TensorDataset(dummy_images, dummy_labels), batch_size=4)

        trainer = L.Trainer(fast_dev_run=True)
        trainer.fit(model=model, train_dataloaders=loader)
