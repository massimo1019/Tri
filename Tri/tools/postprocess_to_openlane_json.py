import os
import json
import numpy as np
import copy
import sys
sys.path.append('/home/chufeng/Desktop/openLane/bev_lane_det')

# 配置路径
np_save_path = '../saved_model/tmp/tmp_openlane/np'   # 你的 .np 文件存放目录
gt_paths = '../../OpenLaneV1_codes/lane3d_1000/training'      # GT JSON 文件目录
res_save_path = '../saved_model/tmp/tmp_openlane/result'      # 转换后存放 JSON 的目录

# 创建目标目录
validation_dir = os.path.join(res_save_path, 'validation')
os.makedirs(validation_dir, exist_ok=True)

# 参数
x_range = [0, 100]        # 根据你的配置
meter_per_pixel = 0.25     # 根据你的配置

# 遍历所有 np 文件
for np_file in os.listdir(np_save_path):
    if not np_file.endswith('.npy'):
        continue

    # 加载 np 文件
    loaded = np.load(os.path.join(np_save_path, np_file))
    prediction = (loaded[:, 0:1, :, :], loaded[:, 1:3, :, :])
    offset_y = loaded[:, 3:4, :, :][0][0]
    z_pred = loaded[:, 4:5, :, :][0][0]

    # 提取文件名信息
    files = np_file.split('.')[0].split('__')
    segment = files[0]
    frame_name = files[1]

    # 读取对应 GT JSON
    gt_file = os.path.join(gt_paths, segment, frame_name + '.json')
    with open(gt_file, 'r') as f:
        gt = json.load(f)

    intrinsic = gt['intrinsic']
    extrinsic = gt['extrinsic']
    file_path = os.path.join(segment, frame_name + '.jpg')

    # 对预测进行后处理
    from models.util.cluster import embedding_post
    from models.util.post_process import bev_instance2points_with_offset_z

    canvas, ids = embedding_post(prediction, conf=-0.7, emb_margin=6.0, min_cluster_size=15, canvas_color=False)
    lines = bev_instance2points_with_offset_z(canvas, max_x=x_range[1],
                                              meter_per_pixal=(meter_per_pixel, meter_per_pixel),
                                              offset_y=offset_y, Z=z_pred)

    lane_lines = []
    for lane in lines:
        pred_in_persformer = np.array([-1 * lane[1], lane[0], lane[2]])
        lane_lines.append({
            "xyz": pred_in_persformer.T.tolist(),
            "category": 0   # 预测的 lane 分类可以统一为 0
        })

    # 构造 JSON
    json_data = {
        "intrinsic": intrinsic,
        "extrinsic": extrinsic,
        "file_path": file_path,
        "lane_lines": lane_lines
    }

    # 保存到 validation/segment-xxx 目录
    segment_dir = os.path.join(validation_dir, segment)
    os.makedirs(segment_dir, exist_ok=True)
    out_json_file = os.path.join(segment_dir, frame_name + '.json')
    with open(out_json_file, 'w') as f_out:
        json.dump(json_data, f_out)

print(f"转换完成，生成目录：{validation_dir}")
