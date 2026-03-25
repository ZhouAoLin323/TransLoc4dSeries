import os
import sys
sys.path.append(os.path.abspath(os.path.dirname(__file__) + '/../'))
import torch
from transloc4d.models.ptcnet import PTC_Net, PTC_Net_L

def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def get_module_by_name(model, name):
    for n, m in model.named_modules():
        if name.lower() in n.lower():
            return m
    return None

class Params:
    def __init__(self, k):
        self.quantization_step = 0.01
        self.use_sparse_tensor = False
        self.conv0_kernel_size = 5
        self.base_channel = 32
        self.stride = 2
        self.kernel_size = 3
        self.c = 3
        self.num_top_down_trans = 4
        self.use_group_trans = True
        self.groups = [4, 4, 4, 4]
        self.group_strategy = 'interval'
        self.cross_trans = True
        self.sap = [1024, 256, 64, 16]
        self.fs = [256, 256, 256, 256]
        self.gp = 8
        self.mlp_base_layers = [self.base_channel, 2 * self.base_channel]
        self.mlp_bn = True
        self.mlp_gp = 1
        self.k = k
        # 可根据k调整部分参数，如输出维度等

K_list = [32, 64, 128, 256]
model_types = ["PTC_Net", "PTC_Net_L"]
output_dirs = [
    "weights/20260318_2259_transloc4d_k32_ntu-rsvi_k32",
    "weights/20260319_0934_transloc4d_k64_ntu-rsvi_k64",
    "weights/20260319_1455_transloc4d_k128_ntu-rsvi_k128",
    "weights/20260319_2028_transloc4d_k256_ntu-rsvi_k256"
]

for k, out_dir in zip(K_list, output_dirs):
    for model_type in model_types:
        params = Params(k)
        # 可根据K值调整模型参数
        model = PTC_Net(params) if model_type == "PTC_Net" else PTC_Net_L(params)
        model.eval()
        total = count_params(model)
        fse = get_module_by_name(model, "FSE")
        gdff = get_module_by_name(model, "GDFF")
        fse_count = count_params(fse) if fse else 0
        gdff_count = count_params(gdff) if gdff else 0
        os.makedirs(out_dir, exist_ok=True)
        with open(f"{out_dir}/param_stats_{model_type}.txt", "w") as f:
            f.write(f"K={k}\nTotal: {total}\nFSE: {fse_count}\nGDFF: {gdff_count}\n")
print("参数统计已完成，结果已保存到各weights目录下。")
