import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_EDGES = [
    (1, 0), (0, 14), (0, 15), (14, 16), (15, 17),
    (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10),
    (1, 11), (11, 12), (12, 13),
    (8, 11),
]

def build_adjacency(num_nodes=18, edges=None, graph_type="full"):
    """返回 (num_nodes, num_nodes) 邻接矩阵(0/1)。

    graph_type:
      - "limb" : 使用 DEFAULT_EDGES 人体骨架链(需关节顺序与数据集对齐)
      - "full" : 全连接(去自环)，顺序无关 —— 多源混合(合成+UAV-Human+v3输出)
    """
    A = torch.zeros(num_nodes, num_nodes)
    if edges:
        for i, j in edges:
            if i < num_nodes and j < num_nodes:
                A[i, j] = 1.0
                A[j, i] = 1.0
    elif graph_type == "limb":
        for i, j in DEFAULT_EDGES:
            if i < num_nodes and j < num_nodes:
                A[i, j] = 1.0
                A[j, i] = 1.0
    elif graph_type == "full":
        idx = torch.arange(num_nodes)
        A[idx[:, None], idx[None, :]] = 1.0
        A[idx, idx] = 0.0
    else:
        raise ValueError(f"unknown graph_type={graph_type}")
    return A

def _norm(A):
    """按行归一化邻接矩阵（入度归一），避免数值爆炸。"""
    D = A.sum(dim=1, keepdim=True)
    D[D == 0] = 1.0
    return A / D

class SpatialGraphConv(nn.Module):
    """ST-GCN 空间图卷积：3 个子集(自身/入边/出边)聚合。

    用一次批量 einsum 完成 3 个子集，替代原先的 Python for 循环 + 3 次 einsum，
    在 CPU 上明显更快，数值等价。
    """

    def __init__(self, in_c, out_c, A):
        super().__init__()
        I = torch.eye(A.size(0))
        A_in = _norm(A)
        A_out = _norm(A.T)
        self.register_buffer("A_self", I)
        self.register_buffer("A_in", A_in)
        self.register_buffer("A_out", A_out)
        self.W = nn.Parameter(torch.zeros(3, in_c, out_c))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x):  # x: (B, C, T, V)
        A = torch.stack([self.A_self, self.A_in, self.A_out], dim=0)  # (3,V,V)
        g = torch.einsum("bctv,kvw->kbctw", x, A)       # (3,B,C,T,V)
        return torch.einsum("kbctv,kco->botv", g, self.W)  # (B,out_c,T,V)，k 已求和

class STGCNBlock(nn.Module):
    def __init__(self, in_c, out_c, A, dropout=0.2):
        super().__init__()
        self.sgc = SpatialGraphConv(in_c, out_c, A)
        self.bn = nn.BatchNorm2d(out_c)
        self.tcn = nn.Sequential(
            nn.Conv2d(out_c, out_c, (9, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout, inplace=False),
        )
        self.relu = nn.ReLU(inplace=True)
        self.residual = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):  # (B,C,T,V)
        res = self.residual(x)
        x = self.sgc(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.tcn(x)
        x = x + res
        return self.relu(x)

class SkeletonActionModel(nn.Module):
    def __init__(self, num_classes=6, num_nodes=18, in_channels=3,
                 window=30, edges=None, graph_type="full", hidden=64, layers=4, dropout=0.2):
        super().__init__()
        A = build_adjacency(num_nodes, edges, graph_type)
        self.A = A
        self.window = window
        self.num_nodes = num_nodes
        self.config = dict(num_classes=num_classes, num_nodes=num_nodes,
                           in_channels=in_channels, window=window,
                           graph_type=graph_type, hidden=hidden,
                           layers=layers, dropout=dropout)
        self.input_block = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        channels = [hidden] * (layers + 1)
        self.blocks = nn.ModuleList(
            STGCNBlock(channels[i], channels[i + 1], A, dropout) for i in range(layers)
        )
        self.fc = nn.Conv2d(channels[-1], num_classes, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):  # 接受 (B,3,T,V) 或 (B,T,V,3)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2).contiguous()  # (B,T,V,3) -> (B,3,T,V)
        x = self.input_block(x)
        for b in self.blocks:
            x = b(x)
        x = F.avg_pool2d(x, (x.size(2), x.size(3)))
        x = self.fc(x)
        return x.view(x.shape[0], -1)

    @torch.no_grad()
    def predict(self, seq):
        """seq: (1,3,T,V) 或 (T,V,3) → 类别索引与 softmax 概率。"""
        if seq.dim() == 3:
            seq = seq.permute(2, 0, 1).unsqueeze(0)
        self.eval()
        probs = F.softmax(self.forward(seq), dim=1)
        return int(probs.argmax(1).item()), probs.squeeze().tolist()
