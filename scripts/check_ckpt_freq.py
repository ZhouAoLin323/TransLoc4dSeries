import torch
import sys
import transloc4d.misc as transloc_misc

sys.modules.setdefault('misc', transloc_misc)

weights = [
    'transloc4d_weights/transloc4d.pth',
    'transloc4d_weights/transloc4d_snail.pth',
    'transloc4d_weights/transloc3d.pth',
]

for w in weights:
    ck = torch.load(w, map_location='cpu')
    sd = ck['net'] if isinstance(ck, dict) and 'net' in ck else ck
    keys = list(sd.keys())
    has_freq = any(k.startswith('freq_') for k in keys)
    print(w, 'has_freq=', has_freq, 'nkeys=', len(keys))
    print('  freq keys sample:', [k for k in keys if 'freq' in k][:10])
