"""BB-GM's network: VGG16 features at the keypoints, two SplineConv layers on each Delaunay graph, and unary and
pairwise matching costs from affinities weighted by a global feature of the image pair."""
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SplineConv
from torchvision.models import VGG16_BN_Weights, vgg16_bn

from data import SIZE
from lpmp import Matching

DIM = 1024


def unit_channels(x):
    """x divided by its norm over the channel dimension."""
    return x / torch.norm(x, dim=1, keepdim=True).clamp_min(1e-8)


def at_keypoints(maps, points, counts):
    """(sum of counts, channels) features at the keypoints, interpolated from the four nearest cells of the map."""
    size = maps.shape[-1]
    step = SIZE / size
    p = (points - step / 2) / step
    corners = torch.stack([p.floor() + torch.tensor(shift, device=p.device)
                           for shift in ((0, 0), (0, 1), (1, 0), (1, 1))])
    cells = corners.clamp(0, size - 1)
    flat = (cells[..., 1] * size + cells[..., 0]).long()
    weight = 1 - (p - corners).abs()
    weight = weight[..., 0] * weight[..., 1]
    b, c, n = maps.shape[0], maps.shape[1], points.shape[1]
    values = maps.flatten(2, 3).unsqueeze(0).expand(4, b, c, size * size)
    values = values.gather(3, flat.unsqueeze(2).expand(4, b, c, n))
    features = torch.sum(values * weight.unsqueeze(2).expand(4, b, c, n), dim=0)
    return torch.cat([f[:, :k] for f, k in zip(features, counts)], dim=-1).transpose(0, 1)


def affinity(layer, x, y, weights):
    """softplus(x diag(tanh(A w)) y^T) - 1/2: the learned similarity of every row of x to every row of y."""
    return F.softplus(torch.matmul(x * torch.tanh(layer(weights)), y.transpose(0, 1))) - 0.5


class Net(nn.Module):
    """Costs of matching the keypoints of two images, and the matching LPMP finds for them."""

    def __init__(self):
        super().__init__()
        layers = list(vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features)
        self.node_layers = nn.Sequential(*layers[:30])  # up to relu4_2
        self.edge_layers = nn.Sequential(*layers[30:37])  # up to relu5_1
        self.final_layers = nn.Sequential(*layers[37:], nn.AdaptiveMaxPool2d(1))
        self.convs = nn.ModuleList(SplineConv(DIM, DIM, dim=2, kernel_size=5, aggr="max") for _ in range(2))
        for conv in self.convs:  # initialized a second time as in BB-GM, so that a seed gives its weights and data
            conv.reset_parameters()
        self.vertex_affinity = nn.Linear(DIM, DIM)
        self.edge_affinity = nn.Linear(DIM, DIM)

    def backbone(self):
        """The VGG16 parameters, trained at a hundredth of the learning rate."""
        return [p for part in (self.node_layers, self.edge_layers, self.final_layers) for p in part.parameters()]

    def costs(self, images, points, counts, graphs, matching=None, margin=1.0):
        """Unary (ns, nt) and pairwise (E1, E2) costs of each pair, with `margin` added on the true matches."""
        nodes_of, edges_of, global_of = [], [], []
        for image, p, n, graph in zip(images, points, counts, graphs):
            nodes = self.node_layers(image)
            edges = self.edge_layers(nodes)
            global_of.append(self.final_layers(edges).reshape(nodes.shape[0], -1))
            x = torch.cat([at_keypoints(unit_channels(nodes), p, n), at_keypoints(unit_channels(edges), p, n)], dim=-1)
            h = F.relu(self.convs[0](x, graph.edge_index, graph.edge_attr))
            x = x + 0.1 * self.convs[1](h, graph.edge_index, graph.edge_attr)
            nodes_of.append(x.split(n.tolist()))
            edges_of.append([g.edge_index for g in graph.to_data_list()])
        weights = unit_channels(torch.cat(global_of, dim=-1))
        unary, quadratic = [], []
        for b, (x1, x2, e1, e2, w) in enumerate(zip(*nodes_of, *edges_of, weights)):
            u = -affinity(self.vertex_affinity, x1, x2, w)
            if matching is not None:
                u = u + margin * matching[b, :x1.shape[0], :x2.shape[0]]
            unary.append(u)
            quadratic.append(-0.5 * affinity(self.edge_affinity, x1[e1[0]] - x1[e1[1]], x2[e2[0]] - x2[e2[1]], w))
        return unary, quadratic, edges_of

    def forward(self, images, points, counts, graphs, matching=None, vsj=None):
        """The (B, max ns, max nt) 0/1 matchings; costs carry the margin when `matching` is given (training)."""
        unary, quadratic, (left, right) = self.costs(images, points, counts, graphs, matching)
        return Matching.apply(list(zip(left, right)), vsj, *unary, *quadratic)
