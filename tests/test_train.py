import torch

from chromalux.losses import CharbonnierLoss, ColorConsistencyLoss, FinetuneLoss, GTMeanLoss
from chromalux.metrics import validate
from chromalux.model import ChromaLuxGenerator
from chromalux.train import BestCheckpointSaver, make_loaders, train_one_epoch


def test_losses_are_zero_for_identical_images():
    x = torch.rand(2, 3, 32, 32)
    assert GTMeanLoss()(x, x) == 0
    assert ColorConsistencyLoss()(x, x) < 1e-5
    assert CharbonnierLoss()(x, x) < 1.1e-3  # eps floor


def test_one_epoch_and_checkpointing(tiny_dataset, tmp_path):
    device = torch.device("cpu")
    train_loader, test_loader = make_loaders(tiny_dataset, crop_size=64, batch_size=2, num_workers=0, device=device)
    model = ChromaLuxGenerator(residual_mode="hvi_dynamic")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    loss = train_one_epoch(model, train_loader, FinetuneLoss(), optimizer, scaler, device)
    assert loss > 0
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())

    psnr, ssim = validate(model, test_loader, device)
    saver = BestCheckpointSaver(tmp_path / "run", config={})
    saver.update(model, 1, loss, psnr, ssim)
    assert (tmp_path / "run" / "best_psnr.pth").exists()
    assert (tmp_path / "run" / "history.csv").read_text().count("\n") == 2
