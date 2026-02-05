# TransLoc4D：基于 Transformer 的 4D 雷达地点识别

## 摘要
地点识别对于无人车辆的定位与建图至关重要。近年来该领域出现了诸多探索，2D 相机与 3D 激光雷达被广泛使用。尽管它们表现优异，但在雨雾等恶劣天气下可能面临挑战。4D 毫米波雷达由于更长的波长，几乎不受雾雨微粒干扰，因此成为一种有前景的替代方案。本文提出一种新的 4D 雷达地点识别模型 TransLoc4D，基于稀疏卷积与 Transformer 结构。具体而言，我们首先提出 MinkLoc4D 主干以利用 4D 雷达扫描的多模态信息。MinkLoc4D 不仅捕获点云几何结构，还进一步挖掘其强度与速度属性。特征提取后，引入 Transformer 层以增强局部特征，其中线性自注意力可捕获点云长程依赖，缓解稀疏性与噪声问题。为验证 TransLoc4D，我们构建了两个数据集并建立 4D 雷达地点识别基准。实验验证了该方法的可行性，并表明其能在动态与恶劣环境下保持鲁棒性。

## 安装
### 1. 使用 Docker
为便于部署，可使用 Docker-compose 文件或 VSCode 的 Remote - Containers 扩展的 `.devcontainer` 配置。运行前请修改 `docker-compose.yml`，正确映射数据集路径。

### 2. 手动安装
1. 安装 PyTorch：
   请安装与 CUDA 版本匹配的 PyTorch 以利用 GPU 加速。可访问 [PyTorch 官方网站](https://pytorch.org/get-started/locally/) 获取命令，或使用通用命令：
   ```
   pip install torch torchvision torchaudio
   ```

2. 克隆并安装 MinkowskiEngine：
   ```
   git clone --recursive "https://github.com/NVIDIA/MinkowskiEngine"
   cd MinkowskiEngine
   python setup.py install --force_cuda --blas=openblas
   ```

3. 安装其他依赖：
   ```
   cd {Project Folder}
   pip install -r requirements.txt
   pip install -e .
   ```

## 数据集与模型权重

## NTU4DPR+SJTU4DPR
本文使用的数据集（已通过速度移除动态点）可在 [此处](https://entuedu-my.sharepoint.com/:f:/g/personal/heshan001_e_ntu_edu_sg/EtDhy41KPAFFqTD6wb9-1EABl-bXqnez8HXFRJgIPOJosg?e=IRzzft) 获取。

### 模型性能
在 `NTU4DPR` 上训练的权重（`transloc4d.pth`）可在 [此处](https://entuedu-my.sharepoint.com/:f:/g/personal/heshan001_e_ntu_edu_sg/EpNaXwtTW99KghTTzrkbisEBQX5wDyVvmIjRBQZF8e7_Kg?e=55Qpup) 获取。

| 测试集        | nyl-night | nyl-rain | src-night | sjtu4dpr-testa | sjtu4dpr-testb |
| ------------ | --------- | -------- | --------- | -------------- | -------------- |
| Recall@1 (%) | 97.1      | 86.8     | 94.5      | 90.8           | 85.9           |


## [SNAIL-RADAR](https://snail-radar.github.io/)
数据集准备请参考 [此处](scripts/snail-radar/README.md)。

### 模型性能
在 `SNAIL-RADAR` 上训练的权重（`transloc4d_snail.pth`）可在 [此处](https://entuedu-my.sharepoint.com/:f:/g/personal/heshan001_e_ntu_edu_sg/EpNaXwtTW99KghTTzrkbisEBQX5wDyVvmIjRBQZF8e7_Kg?e=55Qpup) 获取。

| 路线 | Recall@1 | Recall@5 | Recall@10 |
|:------|---------:|---------:|----------:|
| bc    |    0.6162 |    0.7509 |     0.8028 |
| sl    |    0.7105 |    0.8079 |     0.8420 |
| ss    |    0.6227 |    0.7336 |     0.7785 |
| if    |    0.9375 |    0.9760 |     0.9849 |
| iaf   |    0.9381 |    0.9764 |    0.9830 |
| iaef  |    0.9039 |    0.9477 |     0.9587 |
| st    |    0.9539 |    0.9691 |     0.9772 |
| 81r   |    0.8600 |    0.9239 |     0.9425 |


## 使用方法
### NTU4DPR+SJTU4DPR
为训练与评测准备数据集，请运行以下脚本：
- 训练集生成：修改 `scripts/generate_trainset.py` 中的路径与配置，然后运行：
  ```
  python scripts/generate_trainset.py
  ```
- 测试集生成：修改 `scripts/generate_testsets.py` 中的路径与配置：
  ```
  python scripts/generate_testsets.py
  ```

### [SNAIL-RADAR](https://snail-radar.github.io/)
详细步骤请参考 [此处](scripts/snail-radar/README.md#generate-pickles-files)。

### 评测与训练
#### 评测
执行以下命令：
```
python scripts/eval.py --database_pickle "/path/to/database_pickle" --query_pickle "/path/to/query_pickle" --model_config "config/model/transloc4d.txt" --weights "path/to/weights"
```
**参数说明：**
- `--database_pickle`：数据库 pickle 文件路径
- `--query_pickle`：查询 pickle 文件路径
- `--model_config`：模型配置文件路径
- `--weights`：训练好的权重路径

#### 批量评测
同时评测多个测试集/权重：
```
python scripts/batch_eval.py --config_path "config/eval/snail.json"
```

**参数说明：**
- `--config_path`：测试配置文件路径

#### 训练
训练命令：
```
python scripts/train.py --config "config/train/ntu-rsvi.txt" --model_config "config/model/transloc4d.txt"
```
**参数说明：**
- `--config`：训练配置文件路径
- `--model_config`：模型配置文件路径

训练结果可在 `weights` 中查看。

## 引用
如果本工作对你有帮助，请引用论文：
```
@inproceedings{peng2024transloc4d,
  title={TransLoc4D: Transformer-based 4D Radar Place Recognition},
  author={Peng, Guohao and Li, Heshan and Zhao, Yangyang and Zhang, Jun and Wu, Zhenyu and Zheng, Pengyu and Wang, Danwei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={17595--17605},
  year={2024}
}
```
## 
## 致谢

本项目代码基于 [PointNetVLAD](https://github.com/mikacuy/pointnetvlad)、[MinkLoc3Dv2](https://github.com/jac99/MinkLoc3Dv2)、[PPT-Net](https://github.com/fpthink/PPT-Net) 与 [PTC-Net](https://github.com/LeegoChen/PTC-Net)。
