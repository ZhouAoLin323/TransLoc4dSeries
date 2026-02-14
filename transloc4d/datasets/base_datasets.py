# Code adapted or modified from MinkLoc3DV2 repo: https://github.com/jac99/MinkLoc3Dv2
# Base dataset classes, inherited by dataset-specific classes
import os
import pickle
from typing import List
from typing import Dict
import torch
import numpy as np
from torch.utils.data import Dataset

from .pc_loader import PointCloudLoader


class TrainingTuple:
    # Tuple describing an element for training/validation
    def __init__(self, id: int, timestamp: int, rel_scan_filepath: str, positives: np.ndarray,
                 non_negatives: np.ndarray, position: np.ndarray):
        # id: element id (ids start from 0 and are consecutive numbers)
        # ts: timestamp
        # rel_scan_filepath: relative path to the scan
        # positives: sorted ndarray of positive elements id
        # negatives: sorted ndarray of elements id
        # position: x, y position in meters (northing, easting)
        assert (position.shape == (2,) or position.shape == (3,))

        self.id = id
        self.timestamp = timestamp
        self.rel_scan_filepath = rel_scan_filepath
        self.positives = positives
        self.non_negatives = non_negatives
        self.position = position


class EvaluationTuple:
    # Tuple describing an evaluation set element
    def __init__(self, timestamp: int, rel_scan_filepath: str, position: np.array):
        # position: x, y position in meters
        assert position.shape == (2,)
        self.timestamp = timestamp
        self.rel_scan_filepath = rel_scan_filepath
        self.position = position

    def to_tuple(self):
        return self.timestamp, self.rel_scan_filepath, self.position


class TrainingDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        query_filename,
        transform=None,
        set_transform=None,
        freq_feature_dir: str = None,
        freq_feature_suffix: str = "_freq.npz",
        freq_feature_key: str = "spectrum",
        freq_feature_reduce: str = "mean",
    ):
        # remove_zero_points: remove points with all zero coords
        print(f"==> Loading training dataset from {dataset_path}")
        assert os.path.exists(dataset_path), 'Cannot access dataset path: {}'.format(dataset_path)
        self.dataset_path = dataset_path
        self.query_filepath = os.path.join(dataset_path, query_filename)
        assert os.path.exists(self.query_filepath), 'Cannot access query file: {}'.format(self.query_filepath)
        self.transform = transform
        self.set_transform = set_transform
        self.queries: Dict[int, TrainingTuple] = pickle.load(open(self.query_filepath, 'rb'))
        print(f"  Loaded {len(self.queries)} queries")

        # Optional frequency feature settings
        self.freq_feature_dir = freq_feature_dir
        self.freq_feature_suffix = freq_feature_suffix
        self.freq_feature_key = freq_feature_key
        self.freq_feature_reduce = freq_feature_reduce

        # pc_loader must be set in the inheriting class
        self.pc_loader: PointCloudLoader = None

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, ndx):
        # Load point cloud and apply transform
        file_pathname = os.path.join(self.dataset_path, self.queries[ndx].rel_scan_filepath)
        query_pc = self.pc_loader(file_pathname)
        query_pc = torch.tensor(query_pc, dtype=torch.float) #(4096, 3)
        if self.transform is not None:
            query_pc = self.transform(query_pc)
        freq_feat = self._load_freq_feature(file_pathname)
        if freq_feat is None:
            return query_pc, ndx
        return query_pc, ndx, freq_feat

    def _reduce_freq_feature(self, feat: np.ndarray) -> np.ndarray:
        if feat.ndim <= 1:
            return feat
        if self.freq_feature_reduce == "mean":
            return feat.mean(axis=-1)
        if self.freq_feature_reduce == "max":
            return feat.max(axis=-1)
        if self.freq_feature_reduce == "sum":
            return feat.sum(axis=-1)
        if self.freq_feature_reduce == "flatten":
            return feat.reshape(-1)
        raise ValueError(f"Unknown freq_feature_reduce: {self.freq_feature_reduce}")

    def _load_freq_feature(self, file_pathname: str) -> torch.Tensor:
        if not self.freq_feature_dir:
            return None
        stem = os.path.splitext(os.path.basename(file_pathname))[0]
        freq_path = os.path.join(self.freq_feature_dir, f"{stem}{self.freq_feature_suffix}")
        if not os.path.isfile(freq_path):
            raise FileNotFoundError(f"Frequency feature not found: {freq_path}")
        if freq_path.endswith(".npy"):
            feat = np.load(freq_path)
        elif freq_path.endswith(".npz"):
            npz = np.load(freq_path)
            if self.freq_feature_key not in npz:
                raise KeyError(f"Key '{self.freq_feature_key}' not found in {freq_path}")
            feat = npz[self.freq_feature_key]
        else:
            raise ValueError(f"Unsupported frequency feature file: {freq_path}")
        feat = self._reduce_freq_feature(np.asarray(feat))
        return torch.tensor(feat, dtype=torch.float32)

    def get_positives(self, ndx):
        return self.queries[ndx].positives

    def get_non_negatives(self, ndx):
        return self.queries[ndx].non_negatives


class EvaluationSet:
    # Evaluation set consisting of map and query elements
    def __init__(self, query_set: List[EvaluationTuple] = None, map_set: List[EvaluationTuple] = None):
        self.query_set = query_set
        self.map_set = map_set

    def save(self, pickle_filepath: str):
        # Pickle the evaluation set

        # Convert data to tuples and save as tuples
        query_l = []
        for e in self.query_set:
            query_l.append(e.to_tuple())

        map_l = []
        for e in self.map_set:
            map_l.append(e.to_tuple())
        pickle.dump([query_l, map_l], open(pickle_filepath, 'wb'))

    def load(self, pickle_filepath: str):
        # Load evaluation set from the pickle
        query_l, map_l = pickle.load(open(pickle_filepath, 'rb'))

        self.query_set = []
        for e in query_l:
            self.query_set.append(EvaluationTuple(e[0], e[1], e[2]))

        self.map_set = []
        for e in map_l:
            self.map_set.append(EvaluationTuple(e[0], e[1], e[2]))

    def get_map_positions(self):
        # Get map positions as (N, 2) array
        positions = np.zeros((len(self.map_set), 2), dtype=self.map_set[0].position.dtype)
        for ndx, pos in enumerate(self.map_set):
            positions[ndx] = pos.position
        return positions

    def get_query_positions(self):
        # Get query positions as (N, 2) array
        positions = np.zeros((len(self.query_set), 2), dtype=self.query_set[0].position.dtype)
        for ndx, pos in enumerate(self.query_set):
            positions[ndx] = pos.position
        return positions

