# Author: Jacek Komorowski
# Warsaw University of Technology

import torch
import torch.nn as nn
import torch.nn.functional as F
import MinkowskiEngine as ME

from .layers.pooling_wrapper import PoolingWrapper
from .transformer import LocalFeatureTransformer
from .cbam import SpatialAttGate

from .interpolate_layer import Interpolate


class FrequencyEncoder(nn.Module):
    def __init__(
        self,
        encoder_type: str,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout

        if encoder_type == "mlp":
            if input_dim > 0:
                fc1 = nn.Linear(input_dim, hidden_dim)
            else:
                fc1 = nn.LazyLinear(hidden_dim)
            self.net = nn.Sequential(
                fc1,
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.ReLU(inplace=True),
            )
        elif encoder_type == "conv1d":
            self.conv = nn.Sequential(
                nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
            )
            self.proj = nn.Sequential(
                nn.Linear(hidden_dim, output_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        else:
            raise ValueError(f"Unsupported freq_encoder_type: {encoder_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.view(x.shape[0], -1)
        if self.encoder_type == "mlp":
            return self.net(x)
        x = x.unsqueeze(1)
        x = self.conv(x).squeeze(-1)
        return self.proj(x)


class MinkLoc(torch.nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        pooling: PoolingWrapper,
        normalize_embeddings: bool = False,
        self_att: bool = False,
        spatial_att: bool = False,
        add_FTU: bool = False,
        freq_enabled: bool = False,
        freq_encoder_type: str = "mlp",
        freq_input_dim: int = 0,
        freq_hidden_dim: int = 128,
        freq_output_dim: int = 64,
        freq_dropout: float = 0.1,
        freq_fusion_mode: str = "concat_linear",
    ): 
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.normalize_embeddings = normalize_embeddings
        self.stats = {}
        self.linearselfatt = LocalFeatureTransformer() if self_att else None
        # self.linearselfatt = asvt_module() if self_att else None
        self.spatialatt = SpatialAttGate() if spatial_att else None
        self.FTU = Interpolate(64, 256) if add_FTU else None

        self.freq_enabled = freq_enabled
        if self.freq_enabled:
            self.freq_fusion_mode = freq_fusion_mode
            if self.freq_fusion_mode not in ["concat_linear", "scalar_gate"]:
                raise ValueError(f"Unsupported freq_fusion_mode: {self.freq_fusion_mode}")
            self.freq_encoder = FrequencyEncoder(
                encoder_type=freq_encoder_type,
                input_dim=freq_input_dim,
                hidden_dim=freq_hidden_dim,
                output_dim=freq_output_dim,
                dropout=freq_dropout,
            )
            if self.freq_fusion_mode == "concat_linear":
                self.freq_point_fuse = nn.Linear(self.pooling.in_dim + freq_output_dim, self.pooling.in_dim)
                self.freq_proj = None
                self.freq_gate = None
            else:
                self.freq_proj = nn.Linear(freq_output_dim, self.pooling.in_dim)
                gate_hidden = max(1, self.pooling.in_dim // 4)
                self.freq_gate = nn.Sequential(
                    nn.Linear(self.pooling.in_dim + freq_output_dim, gate_hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(gate_hidden, 1),
                    nn.Sigmoid(),
                )
                self.freq_point_fuse = None
        else:
            self.freq_encoder = None
            self.freq_point_fuse = None
            self.freq_proj = None
            self.freq_gate = None
            self.freq_fusion_mode = "none"

    def forward(self, batch):
        x = ME.SparseTensor(batch["features"], coordinates=batch["coords"])
        x, x_conv0 = self.backbone(x)
        assert x.shape[1] == self.pooling.in_dim, (
            f"Backbone output tensor has: {x.shape[1]} channels. "
            f"Expected: {self.pooling.in_dim}"
        )
        if self.FTU is not None:
            x = self.FTU(x, x_conv0)
        if self.freq_enabled:
            if "freq" not in batch:
                raise KeyError("Frequency features missing in batch while freq_enabled=True")
            freq_x = batch["freq"]
            if not torch.is_tensor(freq_x):
                freq_x = torch.as_tensor(freq_x)
            freq_x = freq_x.to(x.device, dtype=x.dtype)
            freq_emb = self.freq_encoder(freq_x)
            batch_indices = x.coordinates[:, 0].long()
            freq_per_point = freq_emb[batch_indices]
            if self.freq_fusion_mode == "concat_linear":
                fused = torch.cat([x.F, freq_per_point], dim=1)
                fused = self.freq_point_fuse(fused)
            else:
                gate_in = torch.cat([x.F, freq_per_point], dim=1)
                alpha = self.freq_gate(gate_in)
                freq_projected = self.freq_proj(freq_per_point)
                fused = (1.0 - alpha) * x.F + alpha * freq_projected
            x = ME.SparseTensor(
                features=fused,
                coordinates=x.coordinates,
                coordinate_manager=x.coordinate_manager,
            )

        if self.linearselfatt is not None:
            x = self.linearselfatt(x, x)
        x = self.pooling(x)
        if hasattr(self.pooling, "stats"):
            self.stats.update(self.pooling.stats)

        # x = x.flatten(1)
        assert (
            x.dim() == 2
        ), f"Expected 2-dimensional tensor (batch_size,output_dim). Got {x.dim()} dimensions."
        assert x.shape[1] == self.pooling.output_dim, (
            f"Output tensor has: {x.shape[1]} channels. "
            f"Expected: {self.pooling.output_dim}"
        )

        if self.normalize_embeddings:
            x = F.normalize(x, dim=1)

        # x is (batch_size, output_dim) tensor
        return {"global": x}

    def print_info(self):
        def _count_params(params):
            total = 0
            for param in params:
                try:
                    total += param.nelement()
                except ValueError:
                    # Skip uninitialized lazy parameters
                    continue
            return total

        total_params = _count_params(self.parameters())
        print(f"  Model class: {type(self).__name__} #parameters: {total_params}")
        n_params = _count_params(self.backbone.parameters())
        print(f"  Backbone: {type(self.backbone).__name__} #parameters: {n_params}")
        if self.linearselfatt is not None:
            n_params = _count_params(self.linearselfatt.parameters())
            print(f"  Self-attention: {type(self.linearselfatt).__name__} #parameters: {n_params}")
        fse_params = 0
        pwff_params = 0
        if self.freq_enabled:
            fse_params = _count_params(self.freq_encoder.parameters())
            print(f"  Freq encoder: {type(self.freq_encoder).__name__} #parameters: {fse_params}")
            print(f"  Freq fusion mode: {self.freq_fusion_mode}")
            if self.freq_fusion_mode == "concat_linear":
                pwff_params = _count_params(self.freq_point_fuse.parameters())
                print(f"  Freq fuse layer: {type(self.freq_point_fuse).__name__} #parameters: {pwff_params}")
            elif self.freq_fusion_mode == "scalar_gate":
                proj_params = _count_params(self.freq_proj.parameters())
                gate_params = _count_params(self.freq_gate.parameters())
                pwff_params = proj_params + gate_params
                print(f"  Freq proj layer: {type(self.freq_proj).__name__} #parameters: {proj_params}")
                print(f"  Freq gate layer: {type(self.freq_gate).__name__} #parameters: {gate_params}")

            freq_branch_total = fse_params + pwff_params
            ratio = 100.0 * freq_branch_total / max(1, total_params)
            print(f"  FSE params: {fse_params}")
            print(f"  PWFF params: {pwff_params}")
            print(f"  Freq branch total params: {freq_branch_total} ({ratio:.3f}% of total)")
        n_params = _count_params(self.pooling.parameters())
        print(f"  Pooling: {self.pooling.pool_method}   #parameters: {n_params}")
        print("  Channels from the backbone: {}".format(self.pooling.in_dim))
        print("  Output channels : {}".format(self.pooling.output_dim))
        print(f"  Embedding normalization: {self.normalize_embeddings}")

    def forward_local(self, batch):
        x = ME.SparseTensor(batch["features"], coordinates=batch["coords"])
        x = self.backbone(x)[0].features
        assert x.shape[1] == self.pooling.in_dim, (
            f"Backbone output tensor has: {x.shape[1]} channels. "
            f"Expected: {self.pooling.in_dim}"
        )

        x = F.normalize(x, p=2, dim=1)

        return {"local": x}


class SpectralEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        encoder_type: str = "mlp",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        if encoder_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.ReLU(inplace=True),
            )
        elif encoder_type == "cnn":
            self.net = nn.Sequential(
                nn.Conv1d(1, hidden_dim, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
            )
            self.proj = nn.Linear(hidden_dim, output_dim)
        else:
            raise NotImplementedError(f"Unsupported freq_encoder_type: {encoder_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "mlp":
            return self.net(x)
        x = x.unsqueeze(1)
        x = self.net(x).squeeze(-1)
        return self.proj(x)


class MinkLocWithFreq(MinkLoc):
    def __init__(
        self,
        backbone: nn.Module,
        pooling: PoolingWrapper,
        normalize_embeddings: bool = False,
        self_att: bool = False,
        spatial_att: bool = False,
        add_FTU: bool = False,
        freq_input_dim: int = 0,
        freq_hidden_dim: int = 128,
        freq_output_dim: int = 64,
        freq_encoder_type: str = "mlp",
        freq_dropout: float = 0.1,
    ):
        super().__init__(
            backbone=backbone,
            pooling=pooling,
            normalize_embeddings=normalize_embeddings,
            self_att=self_att,
            spatial_att=spatial_att,
            add_FTU=add_FTU,
        )
        if freq_input_dim <= 0:
            raise ValueError("freq_input_dim must be > 0 when freq branch is enabled")
        self.freq_encoder = SpectralEncoder(
            input_dim=freq_input_dim,
            hidden_dim=freq_hidden_dim,
            output_dim=freq_output_dim,
            encoder_type=freq_encoder_type,
            dropout=freq_dropout,
        )
        self.fuse = nn.Sequential(
            nn.Linear(pooling.output_dim + freq_output_dim, pooling.output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=freq_dropout),
        )

    def forward(self, batch):
        x = ME.SparseTensor(batch["features"], coordinates=batch["coords"])
        x, x_conv0 = self.backbone(x)
        assert x.shape[1] == self.pooling.in_dim, (
            f"Backbone output tensor has: {x.shape[1]} channels. "
            f"Expected: {self.pooling.in_dim}"
        )
        if self.FTU is not None:
            x = self.FTU(x, x_conv0)
        if self.linearselfatt is not None:
            x = self.linearselfatt(x, x)
        x = self.pooling(x)
        if hasattr(self.pooling, "stats"):
            self.stats.update(self.pooling.stats)

        assert (
            x.dim() == 2
        ), f"Expected 2-dimensional tensor (batch_size,output_dim). Got {x.dim()} dimensions."
        assert x.shape[1] == self.pooling.output_dim, (
            f"Output tensor has: {x.shape[1]} channels. "
            f"Expected: {self.pooling.output_dim}"
        )

        freq = batch.get("freq", None)
        if freq is not None:
            if freq.dim() == 1:
                freq = freq.unsqueeze(0)
            freq_emb = self.freq_encoder(freq)
            x = self.fuse(torch.cat([x, freq_emb], dim=1))

        if self.normalize_embeddings:
            x = F.normalize(x, dim=1)

        return {"global": x}