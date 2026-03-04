# Frequency-Point Fusion Flow

```mermaid
flowchart LR
    A[Batch 输入\ncoords, features, freq] --> B[Minkowski Backbone\n输出 sparse 特征 x.F (N_total x C)]
    A --> C[FrequencyEncoder\nfreq (B x F) -> freq_emb (B x Df)]
    B --> D[提取 batch 索引\nx.coordinates[:,0]]
    C --> E[按 batch 广播\nfreq_emb -> freq_per_point (N_total x Df)]
    D --> E
    B --> F[点云点级特征\nx.F (N_total x C)]
    E --> G[通道拼接\nconcat(x.F, freq_per_point)\n(N_total x (C+Df))]
    F --> G
    G --> H[freq_point_fuse 线性层\n投影回 (N_total x C)]
    H --> I[重建 SparseTensor]
    I --> J[LocalFeatureTransformer\n(self_att 可选)]
    J --> K[Pooling\n输出 global descriptor]
```
