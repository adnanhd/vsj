"""Pascal VOC keypoint pairs in BB-GM's unfiltered setting (Pascal VOC-U).

Each sample is two objects of one class, cropped to their visible bounds and resized to 256x256, with all of their
keypoints, a Delaunay graph on each keypoint set and the 0/1 matching of keypoints with the same name. Keypoints present
in one image only stay unmatched. Sampling is random and follows BB-GM's order of random draws, so that a seed gives the
pairs BB-GM draws."""
import os
import random
import xml.etree.ElementTree as ET
from functools import partial
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import Delaunay, QhullError
from torch_geometric.data import Batch, Data
from torchvision import transforms

CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
           "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
SIZE = 256
NORMALIZE = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def object_lists(root, split):
    """The annotation files of each class in a split, without difficult, occluded, truncated and uncleaned objects."""
    with np.load(os.path.join(root, "voc2011_pairs.npz"), allow_pickle=True) as stream:
        lists = [list(names) for names in stream[split]]
    for cls, names in zip(CLASSES, lists):
        for name in list(names):
            image, index = os.path.basename(name)[:-4].rsplit("_", 1)
            tree = ET.parse(os.path.join(root, "VOC2011", "Annotations", image + ".xml"))
            obj = tree.getroot().findall("object")[int(index) - 1]
            flags = [obj.find(tag) for tag in ("difficult", "occluded", "truncated")]
            if any(flag is not None and int(flag.text) for flag in flags) or (
                    cls == "person" and int(image.split("_")[0]) > 2008):
                names.remove(name)
    return lists


def load_object(root, name):
    """The object of an annotation file resized to SIZE x SIZE, and its keypoints inside that frame."""
    tree = ET.parse(os.path.join(root, "annotations", name)).getroot()
    bounds = tree.find("./visible_bounds").attrib
    x0, y0, w, h = (float(bounds[key]) for key in ("xmin", "ymin", "width", "height"))
    with Image.open(os.path.join(root, "VOC2011", "JPEGImages", tree.find("./image").text + ".jpg")) as image:
        image = image.resize((SIZE, SIZE), resample=Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))
    keypoints = []
    for keypoint in tree.findall("./keypoints/keypoint"):
        x = (float(keypoint.attrib["x"]) - x0) * SIZE / w
        y = (float(keypoint.attrib["y"]) - y0) * SIZE / h
        if -1e-5 < x < SIZE + 1e-5 and -1e-5 < y < SIZE + 1e-5:
            keypoints.append((keypoint.attrib["name"], x, y))
    return image, keypoints


def delaunay_graph(points):
    """Directed edges of the Delaunay triangulation in row-major order (all pairs below three points or when
    degenerate), and each edge's pseudo-coordinates 0.5 + 0.5 (p_i - p_j) / SIZE."""
    n = len(points)
    adjacency = np.ones((n, n)) - np.eye(n)
    if n >= 3:
        try:
            adjacency = np.zeros((n, n))
            for simplex in Delaunay(points).simplices:
                for i, j in combinations(simplex, 2):
                    adjacency[i, j] = adjacency[j, i] = 1
        except QhullError:
            adjacency = np.ones((n, n)) - np.eye(n)
    src, dst = np.nonzero(adjacency)
    offsets = 0.5 + 0.5 * (points[src] - points[dst]) / SIZE if n else np.zeros((0, 2))
    return np.stack([src, dst]).astype(int), offsets.reshape(-1, 2)


class PascalVOCPairs(torch.utils.data.Dataset):
    """`length` random pairs of one class (or of a random class each when `cls` is None)."""

    def __init__(self, root, split, length):
        self.root, self.length, self.cls = root, length, None
        self.lists = object_lists(root, split)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        cls = random.randrange(0, len(CLASSES)) if self.cls is None else self.cls
        objects = []
        for name in random.sample(self.lists[cls], 2):
            image, keypoints = load_object(self.root, name)
            random.shuffle(keypoints)
            objects.append((image, keypoints))
        for _, keypoints in objects:
            random.shuffle(keypoints)
        (image1, kp1), (image2, kp2) = objects
        if not kp1 or not kp2:
            return self[index]
        names2 = [name for name, _, _ in kp2]
        matching = np.array([[float(a == b) for b in names2] for a, _, _ in kp1], dtype=np.float32)
        sample = {"images": [], "points": [], "graphs": [], "matching": torch.from_numpy(matching)}
        for image, keypoints in objects:
            points = np.array([(x, y) for _, x, y in keypoints])
            edges, offsets = delaunay_graph(points)
            position = torch.tensor(points).to(torch.float32) / SIZE
            graph = Data(edge_attr=torch.tensor(offsets).to(torch.float32),
                         edge_index=torch.tensor(edges, dtype=torch.long), x=position, pos=position)
            graph.num_nodes = len(points)
            sample["images"].append(NORMALIZE(image))
            sample["points"].append(torch.Tensor(points))
            sample["graphs"].append(graph)
        return sample


def pad_stack(tensors):
    """Tensors zero-padded at the end of every dimension to a common shape and stacked."""
    shape = np.max([t.shape for t in tensors], axis=0)
    return torch.stack([F.pad(t, [p for d in reversed(range(t.dim())) for p in (0, int(shape[d] - t.shape[d]))])
                        for t in tensors])


def collate(samples):
    """A batch: per side the images, padded keypoints, keypoint counts and batched graphs; the padded matchings."""
    sides = range(2)
    return {"images": [torch.stack([s["images"][k] for s in samples]) for k in sides],
            "points": [pad_stack([s["points"][k] for s in samples]) for k in sides],
            "counts": [torch.tensor([s["points"][k].shape[0] for s in samples]) for k in sides],
            "graphs": [Batch.from_data_list([s["graphs"][k] for s in samples]) for k in sides],
            "matching": pad_stack([s["matching"] for s in samples])}


def seed_worker(seed, worker):
    """Seed a worker's random and numpy: from its torch seed in training, from `seed` in evaluation, as BB-GM does."""
    if seed is None:
        random.seed(torch.initial_seed())
        np.random.seed(torch.initial_seed() % 2 ** 32)
    else:
        random.seed(seed + worker)
        np.random.seed(seed + worker)


def loader(dataset, batch, seed=None):
    """BB-GM's loader: two workers, training workers seeded from torch, evaluation workers from `seed`."""
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=2, collate_fn=collate,
                                       worker_init_fn=partial(seed_worker, seed))
