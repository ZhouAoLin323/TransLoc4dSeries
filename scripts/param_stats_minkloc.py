import os
import sys
import torch
from transloc4d.models.minkloc import MinkLoc
from transloc4d.models.funcs import create_resnet_block

def count_params(params):
    return sum(p.numel() for p in params if p.requires_grad)

def get_freq_modules(model):
    fse = getattr(model, 'freq_encoder', None)
    gdff = None
    if hasattr(model, 'freq_fusion_mode'):
        if model.freq_fusion_mode == 'concat_linear':
            gdff = getattr(model, 'freq_point_fuse', None)
        elif model.freq_fusion_mode == 'scalar_gate':
            proj = getattr(model, 'freq_proj', None)
            gate = getattr(model, 'freq_gate', None)
            gdff = (proj, gate)
    return fse, gdff

def main():
    # 可根据实际需求批量设置K值
    K_list = [32, 64, 128, 256]
    freq_fusion_modes = ['concat_linear', 'scalar_gate']
    for k in K_list:
        for fusion_mode in freq_fusion_modes:
            class DummyParams:
                def __init__(self, k, fusion_mode):
                    self.input_representation = 'default'
                    self.block = 'BasicBlock'
                    self.feature_size = k
                    self.num_top_down = 4
                    self.conv0_kernel_size = 5
                    self.layers = [1, 2, 3, 4]
                    self.planes = [32, 64, 128, 256]
                    self.pooling = 'netvlad'
                    self.output_dim = k
                    self.normalize_embeddings = True
                    self.self_att = False
                    self.add_FTU = False
                    self.freq_enabled = True
                    self.freq_encoder_type = 'mlp'
                    self.freq_input_dim = 3
                    self.freq_hidden_dim = 32
                    self.freq_output_dim = k
                    self.freq_dropout = 0.0
                    self.freq_fusion_mode = fusion_mode
                    self.num_clusters = 32
            params = type('Params', (), {'model_params': DummyParams(k, fusion_mode)})()
            device = torch.device('cpu')
            # 只统计FSE和GDFF参数量
            # FSE: FrequencyEncoder
            from transloc4d.models.minkloc import FrequencyEncoder
            fse = FrequencyEncoder(
                encoder_type='mlp',
                input_dim=3,
                hidden_dim=32,
                output_dim=k,
                dropout=0.0
            )
            fse_count = count_params(fse.parameters())
            # GDFF: freq_point_fuse 或 freq_proj+freq_gate
            import torch.nn as nn
            if fusion_mode == 'concat_linear':
                # freq_point_fuse: nn.Linear(in_dim + freq_output_dim, in_dim)
                # 这里假设in_dim = k
                gdff = nn.Linear(k + k, k)
                gdff_count = count_params(gdff.parameters())
            elif fusion_mode == 'scalar_gate':
                # freq_proj: nn.Linear(freq_output_dim, in_dim)
                # freq_gate: nn.Linear(freq_output_dim, in_dim)
                # 这里假设in_dim = k
                freq_proj = nn.Linear(k, k)
                freq_gate = nn.Linear(k, k)
                gdff_count = count_params(freq_proj.parameters()) + count_params(freq_gate.parameters())
            else:
                gdff_count = 0
            out_dir = f'weights/param_stats_minkloc_k{k}_{fusion_mode}'
            os.makedirs(out_dir, exist_ok=True)
            with open(f'{out_dir}/param_stats.txt', 'w') as f:
                f.write(f'K={k}\nFusionMode={fusion_mode}\nFSE: {fse_count}\nGDFF: {gdff_count}\n')
    print('FSE、GDFF、整体参数量统计已完成。')

if __name__ == '__main__':
    sys.path.append(os.path.abspath(os.path.dirname(__file__) + '/../'))
    main()
