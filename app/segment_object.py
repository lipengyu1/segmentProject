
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
sam_checkpoint = "/home_data/lipy/program/SegmentAnythingin3D/third_party/segment-anything/sam_ckpt/sam_vit_h_4b8939.pth"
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

        # 构建图像路径 - 从original_images目录读取
        image_dir = os.path.join('datasets', project_name, 'original_images')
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

        # 将掩码转换为原始图像尺寸的PNG
        mask_resized = (mask_resized * 255).astype(np.uint8)

        # 将掩码转换为base64格式以返回前端
        _, buffer = cv2.imencode('.png', mask_resized)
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

        # 构建项目目录路径
        base_dir = os.path.join('datasets', project_name)
        original_dir = os.path.join(base_dir, 'original_images')
        mask_dir = os.path.join(base_dir, 'masks')
        segmented_dir = os.path.join(base_dir, 'segmented_images')  # 修改为新的分割图像目录

        # 创建目录（如果不存在）
        os.makedirs(mask_dir, exist_ok=True)
        os.makedirs(segmented_dir, exist_ok=True)

        # 原始图像路径 - 从original_images目录读取
        orig_path = os.path.join(original_dir, image_name)

        logger.debug(f"Project name: {project_name}")
        logger.debug(f"Image ID: {image_id}")
        logger.debug(f"Image name: {image_name}")
        logger.debug(f"Image path: {orig_path}")

        if not os.path.exists(original_dir):
            logger.error(f"Original image directory not found: {original_dir}")
            return jsonify({"error": "原始图像目录不存在"}), 404

        if not os.path.exists(orig_path):
            logger.error(f"Image file not found: {orig_path}")
            return jsonify({"error": f"图像文件未找到: {image_name}"}), 404

        # 加载原始图像
        image = Image.open(orig_path).convert('RGB')
        image_np = np.array(image)
        h, w, _ = image_np.shape

        # 解码前端传来的base64掩码
        mask_data = base64.b64decode(mask_base64.split(',')[1])
        mask_image = Image.open(io.BytesIO(mask_data)).convert('L')
        mask_np = np.array(mask_image)

        # ===== 1. 保存原始掩码（用于VGGT）=====
        # VGGT需要单通道掩码图：前景255，背景0
        mask_name = f"{os.path.splitext(image_name)[0]}_mask.png"
        mask_path = os.path.join(mask_dir, mask_name)
        Image.fromarray(mask_np).save(mask_path)
        logger.debug(f"Mask saved for VGGT: {mask_path}")

        # ===== 2. 生成白色背景预览图 =====
        binary_mask = mask_np > 128  # 二值化掩码
        white_bg = np.ones_like(image_np) * 255
        mask_3d = np.repeat(binary_mask[:, :, np.newaxis], 3, axis=2)
        segmented_image = np.where(mask_3d, image_np, white_bg)

        # 保存分割后的图像到segmented_images目录
        # 使用原始文件名（不带后缀）加上_preview.jpg
        preview_name = f"{os.path.splitext(image_name)[0]}.jpg"
        preview_path = os.path.join(segmented_dir, preview_name)
        Image.fromarray(segmented_image).save(preview_path, quality=95)
        logger.debug(f"Segmented image saved: {preview_path}")

        # 生成预览图像的base64（用于前端显示）
        _, preview_buffer = cv2.imencode('.jpg', segmented_image)
        preview_base64 = base64.b64encode(preview_buffer).decode('utf-8')

        return jsonify({
            "message": "分割结果已保存",
            "mask_path": mask_path,  # VGGT将使用这个
            "preview_path": preview_path,
            "preview_image": f"data:image/jpeg;base64,{preview_base64}",
            "segmented_image_path": preview_path  # 添加分割图像路径
        })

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