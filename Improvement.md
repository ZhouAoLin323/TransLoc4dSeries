训练命令：cd /root/autodl-tmp/TransLoc4D-main && PYTHONPATH=/root/autodl-tmp/TransLoc4D-main python scripts/train.py --config config/train/ntu-rsvi.txt --model_config config/model/transloc4d.txt

点云预处理后：计算幅度 f_a = W_a f_in 与相位 θ = 2π·sigmoid(W_θ f_in)。
欧拉展开：real = f_a·cosθ，imag = f_a·sinθ。
通过实/虚分支卷积做“实虚通信 + 线性变换”。
输出每点局部特征（不做池化）。
将局部特征 [B,N,C] 送入 dense 版线性 Transformer 做增强。
全局池化得到 [B,C]，再 FC 输出最终描述。
不用 GeM / softNetVLAD

# ----- Dense Linear Transformer (替代 SparseTensor 版) -----
class LocalFeatureTransformerDense(nn.Module):
    def __init__(self, d_model=256, nhead=2, num_layers=1, attention="linear"):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        encoder_layer = LoFTREncoderLayer(d_model, nhead, attention=attention)
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(self, feat, mask=None):
        # feat: [B, N, C]
        assert feat.dim() == 3 and feat.size(2) == self.d_model
        x = feat
        for layer in self.layers:
            x = layer(x, x, mask, mask)  # self-att
        return x

# ----- Wave + STN3d (你给的) -----
# class STN3d(nn.Module): ...
# class Wave(nn.Module): ...

# Wave 输出局部特征：max_pool=False
# 返回形状: [B, C, N, 1]

# ----- 替代 Backbone：Wave → Dense Transformer → Pooling -----
class WaveTransformerBackbone(nn.Module):
    def __init__(self, num_points=4096, feat_dim=1024, out_dim=256):
        super().__init__()
        self.wave = Wave(
            num_points=num_points,
            global_feat=True,
            feature_transform=False,
            max_pool=False,           # 只输出局部特征
            feature_dim=feat_dim,
            output_dim=out_dim
        )
        self.lft = LocalFeatureTransformerDense(d_model=feat_dim, nhead=2, num_layers=1)
        self.fc = nn.Linear(feat_dim, out_dim)

    def forward(self, x):
        # x: [B,1,N,3]
        feat = self.wave(x)           # [B, C, N, 1]
        feat = feat.squeeze(-1).transpose(1, 2)  # [B, N, C]
        feat = self.lft(feat)         # [B, N, C] 线性Transformer增强
        feat = feat.max(dim=1)[0]     # 全局池化 -> [B, C]
        out = self.fc(feat)           # [B, out_dim]
        return out

归一化：强度/速度需单独归一化，否则相位/幅度不稳定。
A)  编进幅度/相位（推荐，波函数一致性强）
    设输入特征为 [x,y,z, I, V, s]。
    幅度：f_a = W_a · f_in（线性投影到 3 或 C 维），再做归一化。
    相位：θ = 2π · sigmoid(W_θ · f_in)。
这样 I/V/方位直接影响幅度和相位。


## 频率融合结构图（已保存）

- 查看文件： [docs/freq_fusion_flow.md](docs/freq_fusion_flow.md)
- 图是 Mermaid 格式，可在 VS Code Markdown 预览中直接查看。

频谱特征融合：
![alt text](image.png)
![alt text](image-1.png)

自适应权重融合
![alt text](image-2.png)

参数量：
![alt text](image-3.png)