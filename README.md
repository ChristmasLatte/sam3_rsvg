# SAM3 Text Inference on DIOR-RSVG

本项目包含用于在 DIOR-RSVG 数据集上进行 SAM3 模型批量推理和精度评估的脚本。

## 1. 准备环境

### 1.1 安装依赖

本项目依赖于以下 Python 库：

- `python>=3.12`
- `torch>=2.7.0`

```bash
pip install numpy==2.2.6 opencv-python==4.12.0.88  pycocotools==2.0.11  scipy  scikit-image==0.26.0
```

安装sam3
```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e .
```

## 2. 准备模型 (Model Preparation)

请确保预训练模型和相关资源文件已放置在正确的位置：

- **SAM3 模型权重**:
  - 路径: `/root/autodl-tmp/pre-trained-models/sam3/sam3.pt`，可以从modelscope下载：`modelscope download --model facebook/sam3 --local_dir ./path/to/checkpoint_path`
  - 如果文件位置不同，请在 `dior_batch_inference.py` 脚本中修改 `checkpoint_path` 变量。
  

- **BPE 词表**:
  - 路径: `/path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz`
  - 这是文本编码所需的词表文件。

## 3. 准备数据 (Data Preparation)

DIOR-RSVG 数据集应位于 `/path/to/datasets/DIOR-RSVG` 目录下，且需包含以下文件结构：

```text
/root/autodl-tmp/datasets/DIOR-RSVG/
├── JPEGImages/                 # 存放所有测试图片
└── dior_rsvg_annotations_test.json  # 测试集标注文件 (Ground Truth)
```
`dior_rsvg_annotations_test.json `文件的格式如下：

```json
[
    {
        "id": "00001",
        "image": "/path/to/DIOR-RSVG/JPEGImages/00001.jpg",
        "width": 800,
        "height": 800,
        "annotation_xml": "/path/to/DIOR-RSVG/Annotations/00001.xml",
        "objects": [
            {
                "name": "golffield",
                "bbox_xyxy": [133, 237, 684, 672],
                "description": "A green and brown golf field"
            }
        ]
    },
]
```

脚本默认会从上述路径读取标注文件和图片。

## 4. 运行推理 (Run Inference)

使用 `dior_batch_inference.py` 脚本进行批量推理。该脚本会加载模型，读取测试集数据，并将预测结果保存为 JSON 文件。

### 基本用法

```bash
python dior_batch_inference.py
```

### 常用参数

- `--batch_size`: 设置推理时的批量大小 (默认为 2)。显存允许的情况下建议调大以加快速度（如 8 或 16）。
- `--test_limit`: 仅测试前 N 个样本（用于快速调试）。设置为 0 表示测试所有样本 (默认为 0)。
- `--output_json`: 输出结果文件的路径 (默认为 `dior_rsvg_results.json`)。
- `--input_json`: 输入标注文件的路径 (默认为 `/root/autodl-tmp/datasets/DIOR-RSVG/dior_rsvg_annotations_test.json`)。

### 示例

**全量推理 (Batch Size = 8):**
```bash
python dior_batch_inference.py --batch_size 8 --test_limit 0
```

**快速测试 (仅跑前 10 个样本):**
```bash
python dior_batch_inference.py --batch_size 4 --test_limit 10 --output_json debug_results.json
```

## 5. 计算精度 (Calculate Accuracy)

推理完成后，使用 `evaluate_dior_rsvg.py` 脚本计算 IoU (Intersection over Union) 准确率。

### 基本用法

```bash
python evaluate_dior_rsvg.py
```

该脚本会自动对比推理结果 JSON 和真值 JSON，计算 IoU >= 0.3, 0.5, 0.7 的准确率。

### 常用参数

- `--pred_json`: 推理生成的预测结果文件路径 (默认为 `dior_rsvg_results.json`)。
- `--gt_json`: 真值标注文件路径 (默认为 `/root/autodl-tmp/datasets/DIOR-RSVG/dior_rsvg_annotations_test.json`)。

### 示例

```bash
python evaluate_dior_rsvg.py --pred_json dior_rsvg_results.json
```

### 输出示例

```text
========================================
Evaluation Results
========================================
Total Predictions: 7500
Matched Ground Truths: 7500
Total Predictions: 7500
Matched Ground Truths: 7500
Accuracy @ IoU 0.3: 45.03% (3377/7500)
Accuracy @ IoU 0.5: 37.63% (2822/7500)
Accuracy @ IoU 0.7: 30.87% (2315/7500)
========================================
```

## 注意事项

- **多框处理**: 如果模型输出了多个预测框，推理脚本默认会保存置信度最高 (Top-1) 的框。评估脚本也包含逻辑，确保在存在多个框时选取 Score 最高的一个进行评估。
- **Mask 保存**: 推理脚本中包含保存 Mask 二值图像的代码逻辑（默认注释），如需保存 Mask，请取消 `dior_batch_inference.py` 中相关代码的注释。
