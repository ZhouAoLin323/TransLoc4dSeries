#!/usr/bin/env python3
from pathlib import Path
import io
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

out = Path('/root/autodl-tmp/TransLoc4D-main/docs/new_picture/smoke_cp_selected8_v2')
out.mkdir(parents=True, exist_ok=True)

plan = [
    ('smoke_2022-05-21_0.bag', [900, 1200, 3000, 3600]),
    ('smoke_2022-05-21_1.bag', [420, 780, 1500, 2100]),
]

typestore = get_typestore(Stores.ROS1_NOETIC)
root = Path('/root/autodl-tmp/TransLoc4D-main/TransLoc4D/smoke_cp')
written = []

for bag_name, wanted in plan:
    bag = root / bag_name
    wanted_set = set(wanted)
    with Reader(str(bag)) as r:
        conns = [c for c in r.connections if c.topic == '/rgb_cam/image_raw/compressed']
        for i, (conn, ts, raw) in enumerate(r.messages(connections=conns)):
            if i in wanted_set:
                msg = typestore.deserialize_ros1(raw, conn.msgtype)
                img = Image.open(io.BytesIO(bytes(msg.data))).convert('RGB')
                bid = '0' if bag_name.endswith('_0.bag') else '1'
                out_name = f"{len(written)+1:02d}_alt_smoke_2022-05-21_{bid}_{ts}.jpg"
                img.save(out / out_name, quality=95)
                written.append((out_name, bag_name, i, ts))
            if len(written) >= 8:
                break

meta = out / 'frames_info.txt'
with meta.open('w') as f:
    for x in written:
        f.write(f"{x[0]} | bag={x[1]} | idx={x[2]} | ts={x[3]}\n")

print('saved', len(written), 'to', out)
print('meta', meta)
