from torch.utils.data import DataLoader

from .dataset import JesterDataset


class JesterDataLoaders:
    def __init__(self, root, batch_size=64, num_workers=0):
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers

    def loader(self, split):
        # Shuffle only train, keep the last batch 仅打乱训练集，保留最后一批
        return DataLoader(
            JesterDataset(self.root, split),
            batch_size=self.batch_size,
            shuffle=split == "train",
            num_workers=self.num_workers,
            drop_last=False,
        )
