"""Streaming PyTorch view of hash-checked scene shards."""
from pathlib import Path

from torch.utils.data import IterableDataset,get_worker_info

from .scene_dataset import iter_scenes,read_manifest


class SceneDataset(IterableDataset):
    def __init__(self,root,split='train',*,allow_unreviewed_for_smoke=False):
        super().__init__()
        self.root=Path(root).resolve();self.split=split
        self.allow_unreviewed_for_smoke=allow_unreviewed_for_smoke
        self.manifest=read_manifest(self.root)
        if not self.manifest['training_ready'] and not allow_unreviewed_for_smoke:
            raise ValueError('Reviewed train/validation splits are required; smoke inspection must be explicit')

    def __iter__(self):
        worker=get_worker_info()
        for i,scene in enumerate(iter_scenes(self.root,self.split,allow_unreviewed=self.allow_unreviewed_for_smoke)):
            if worker is None or i%worker.num_workers==worker.id:yield scene
