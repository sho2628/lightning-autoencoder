import lightning as L
from torch import nn, utils
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from src.model import LitAutoEncoder


def build_autoencoder() -> LitAutoEncoder:
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))
    return LitAutoEncoder(encoder, decoder)


def main() -> None:
    L.seed_everything(42)

    autoencoder = build_autoencoder()

    dataset = MNIST("./data", download=True, transform=ToTensor())
    train_loader = utils.data.DataLoader(dataset, batch_size=32)

    trainer = L.Trainer(limit_train_batches=100, max_epochs=1)
    trainer.fit(model=autoencoder, train_dataloaders=train_loader)


if __name__ == "__main__":
    main()
