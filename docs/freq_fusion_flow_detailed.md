# Frequency-Point Fusion Flow (Detailed)

```mermaid
flowchart TD
    A[Batch input coords N_total x 4 features N_total x C_in freq B x F]
    A --> B[Build sparse tensor from features and coords]
    B --> C[Run backbone get x and x_conv0]
    C --> C1[Check x channel equals pooling in_dim C]
    C1 --> D{FTU enabled}
    D -->|yes| D1[Apply FTU with x and x_conv0]
    D -->|no| E
    D1 --> E

    E{freq enabled} -->|no| J
    E -->|yes| F1[Read freq from batch and cast to same device and dtype]
    F1 --> F2[Frequency encoder output freq_emb B x Df]
    F2 --> F3[Read batch index from sparse coordinates first column]
    F3 --> F4[Gather freq embedding per point to get N_total x Df]
    F4 --> F5[Concat point feature xF with freq per point to get N_total x C plus Df]
    F5 --> F6[Linear fuse C plus Df to C]
    F6 --> F7[Rebuild sparse tensor with fused feature and same coordinates]
    F7 --> J

    J{self attention enabled} -->|yes| J1[Apply LocalFeatureTransformer]
    J -->|no| K
    J1 --> K

    K[Pooling output B x D_out]
    K --> L{normalize embedding}
    L -->|yes| L1[L2 normalize on dim 1]
    L -->|no| M
    L1 --> M
    M[Return global descriptor]

    subgraph FrequencyEncoder details
        R1[Input B x F and flatten if input rank greater than 2]
        R2{encoder type}
        R2 -->|mlp| R3[Linear F to H then relu then dropout then linear H to Df then relu]
        R2 -->|conv1d| R4[Unsqueeze to B x 1 x F then two conv1d blocks then avg pool then linear to Df]
    end
    F1 -. use .-> R1
```
