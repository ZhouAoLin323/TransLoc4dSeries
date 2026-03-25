#!/usr/bin/env python3
from pathlib import Path
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

bag = Path('/root/autodl-tmp/TransLoc4D-main/TransLoc4D/smoke_cp/smoke_2022-05-21_0.bag')
out = Path('/root/autodl-tmp/TransLoc4D-main/docs/new_picture/smoke_cp_rgb_samples')
out.mkdir(parents=True, exist_ok=True)

typestore = get_typestore(Stores.ROS1_NOETIC)
count = 0
with Reader(str(bag)) as reader:
    conns = [c for c in reader.connections if c.topic == '/rgb_cam/image_raw/compressed']
    for conn, ts, raw in reader.messages(connections=conns):
        msg = typestore.deserialize_ros1(raw, conn.msgtype)
        (out / f'{ts}.jpg').write_bytes(bytes(msg.data))
        count += 1
        if count >= 12:
            break

print('saved_frames', count)
print('out_dir', out)
