from flask import Blueprint, request, jsonify, session
import os
import numpy as np
from PIL import Image
import torch
from segment_anything import SamPredictor, sam_model_registry
import cv2
import base64
import json
import logging
import io

logging.basicConfig(level=logging.DEBUG)
bp_segment_object = Blueprint('segment_object', __name__)
logger = logging.getLogger(__name__)

# 全局变量用于管理 SAM 模型
global_sam = None
global_predictor = None
sam_checkpoint = "/home_data/lipy/program/segmentProject/models/segment-anything/sam_ckpt/sam_vit_h_4b8939.pth"
model_type = "vit_h"
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_sam_model():
    """加载 SAM 模型和预测器"""
    global global_sam, global_predictor
    if global_sam is None or global_predictor is None:
        logger.debug("Loading SAM model...")
        global_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        global_sam.to(device=device)
        global_predictor = SamPredictor(global_sam)
        logger.debug("SAM model loaded")
    return global_predictor

def release_sam_model():
    """释放 SAM 模型资源"""
    global global_sam, global_predictor
    if global_sam is not None or global_predictor is not None:
        logger.debug("Releasing SAM model...")
        global_sam = None
        global_predictor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.debug("SAM model released")
    return True

@bp_segment_object.route('/sam_segmentation', methods=['POST'])
def sam_segmentation():
    try:
        # 1. 从session获取项目名并加载图像
        project_name = session.get('project_name')
        if not project_name:
            logger.error("No project name in session")
            return jsonify({"error": "未在session中找到项目名"}), 400

        data = request.get_json()
        image_id = data.get('image_id')
        image_name = data.get('image_name')
        left_clicks = data.get('left_clicks', [])
        right_clicks = data.get('right_clicks', [])

        if not image_name:
            logger.error("No image name provided")
            return jsonify({"error": "未提供图像名"}), 400

        # 构建图像路径
        image_dir = os.path.join('datasets', project_name, 'images')
        image_path = os.path.join(image_dir, image_name)

        logger.debug(f"Project name: {project_name}")
        logger.debug(f"Image ID: {image_id}")
        logger.debug(f"Image name: {image_name}")
        logger.debug(f"Image path: {image_path}")

        if not os.path.exists(image_dir):
            logger.error(f"Image directory not found: {image_dir}")
            return jsonify({"error": "图像目录不存在"}), 404

        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            return jsonify({"error": f"图像文件未找到: {image_name}"}), 404

        # 加载图像并获取原始尺寸
        image = Image.open(image_path).convert('RGB')
        original_width, original_height = image.size
        image_np = np.array(image)

        # 2. 将图像调整为1024x1024以符合SAM输入
        target_size = 1024
        image_resized = cv2.resize(image_np, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

        # 3. 调整正向和负向提示点的坐标到1024x1024
        scale_x = target_size / original_width
        scale_y = target_size / original_height

        input_points = []
        input_labels = []

        for point in left_clicks:
            x, y = point['x'], point['y']
            input_points.append([x * scale_x, y * scale_y])
            input_labels.append(1)  # 正向标签

        for point in right_clicks:
            x, y = point['x'], point['y']
            input_points.append([x * scale_x, y * scale_y])
            input_labels.append(0)  # 负向标签

        input_points = np.array(input_points) if input_points else np.empty((0, 2))
        input_labels = np.array(input_labels) if input_labels else np.empty((0,))

        # 4. 加载 SAM 模型并生成掩码
        predictor = load_sam_model()
        predictor.set_image(image_resized)
        masks, scores, _ = predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=True
        )

        # 选择得分最高的掩码
        best_mask_idx = np.argmax(scores)
        best_mask = masks[best_mask_idx]

        # 5. 将掩码调整回原始图像尺寸
        mask_resized = cv2.resize(
            best_mask.astype(np.uint8),
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST
        )

        # 将掩码转换为base64格式以返回前端
        _, buffer = cv2.imencode('.png', mask_resized * 255)
        mask_base64 = base64.b64encode(buffer).decode('utf-8')

        logger.debug("Segmentation successful")
        return jsonify({
            "message": "分割完成",
            "mask": f"data:image/png;base64,{mask_base64}",
            "original_width": original_width,
            "original_height": original_height
        })

    except Exception as e:
        logger.error(f"Error in sam_segmentation: {str(e)}")
        return jsonify({"error": str(e)}), 500

@bp_segment_object.route('/save_segmented_image', methods=['POST'])
def save_segmented_image():
    try:
        project_name = session.get('project_name')
        if not project_name:
            logger.error("No project name in session")
            return jsonify({"error": "未在session中找到项目名"}), 400

        data = request.get_json()
        image_id = data.get('image_id')
        image_name = data.get('image_name')
        mask_base64 = data.get('mask')

        if not image_name:
            logger.error("No image name provided")
            return jsonify({"error": "未提供图像名"}), 400

        if not mask_base64:
            logger.error("No mask provided")
            return jsonify({"error": "未提供掩码"}), 400

        image_dir = os.path.join('datasets', project_name, 'images')
        image_path = os.path.join(image_dir, image_name)

        logger.debug(f"Project name: {project_name}")
        logger.debug(f"Image ID: {image_id}")
        logger.debug(f"Image name: {image_name}")
        logger.debug(f"Image path: {image_path}")

        if not os.path.exists(image_dir):
            logger.error(f"Image directory not found: {image_dir}")
            return jsonify({"error": "图像目录不存在"}), 404

        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            return jsonify({"error": f"图像文件未找到: {image_name}"}), 404

        # 加载原始图像
        image = Image.open(image_path).convert('RGB')
        original_width, original_height = image.size
        image_np = np.array(image)

        # 解码前端传来的base64掩码
        mask_data = base64.b64decode(mask_base64.split(',')[1])  # 移除"data:image/png;base64,"前缀
        mask_image = Image.open(io.BytesIO(mask_data)).convert('L')  # 转换为灰度图像
        mask_np = np.array(mask_image) // 255  # 转换为二值掩码 (0 or 1)

        # 验证掩码尺寸与图像匹配
        if mask_np.shape != (original_height, original_width):
            logger.error(f"Mask size {mask_np.shape} does not match image size ({original_height}, {original_width})")
            return jsonify({"error": "掩码尺寸与图像不匹配"}), 400

        # 创建分割图像：目标区域保留原始RGB，其他区域为白色
        segmented_image = np.ones_like(image_np) * 255  # 白色背景
        mask_3d = np.repeat(mask_np[:, :, np.newaxis], 3, axis=2)  # 扩展掩码到3通道
        segmented_image = np.where(mask_3d, image_np, segmented_image)

        # 保存分割图像，直接替换原始图像
        segmented_path = os.path.join('datasets', project_name, 'images', image_name)
        Image.fromarray(segmented_image).save(segmented_path)

        logger.debug(f"Original image replaced at: {segmented_path}")
        return jsonify({"message": f"分割图像已保存"})

    except Exception as e:
        logger.error(f"Error in save_segmented_image: {str(e)}")
        return jsonify({"error": str(e)}), 500

@bp_segment_object.route('/release_sam', methods=['POST'])
def release_sam():
    try:
        if release_sam_model():
            return jsonify({"message": "SAM 模型已释放"})
        else:
            return jsonify({"message": "无 SAM 模型需要释放"})
    except Exception as e:
        logger.error(f"Error in release_sam: {str(e)}")
        return jsonify({"error": str(e)}), 500
