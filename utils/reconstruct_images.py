import glob
import time
import threading
import numpy as np
import torch
import gc
from tqdm.auto import tqdm
import requests
from flask import redirect, jsonify
import logging
import cv2
import base64
import warnings
import json
import hashlib
from pathlib import Path

# 忽略特定的警告
warnings.filterwarnings("ignore", message="No module named 'olefile'")

from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
import viser.transforms as viser_tf

# 配置日志
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

try:
    import onnxruntime
except ImportError:
    logger.warning("onnxruntime not found. Sky segmentation may not work.")
    onnxruntime = None

# 全局变量跟踪 VGGT 资源
vggt_model = None
vggt_device = None
vggt_resources = {}


def load_vggt_model():
    """加载 VGGT 模型"""
    global vggt_model, vggt_device, vggt_resources
    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        import viser
        import viser.transforms as viser_tf
        from models.vggt.visual_util import segment_sky, download_file_from_url

        # 安全地确定设备
        vggt_device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.debug(f"Using device: {vggt_device}")

        vggt_model = VGGT()

        # 定义可能的模型路径
        model_paths = [
            Path(r"/home_data/lipy/.cache/torch/hub/checkpoints/model.pt"),
            Path(__file__).parent / "model.pt",
            Path(__file__).parent.parent / "model.pt"
        ]

        model_loaded = False
        for path in model_paths:
            if path.exists():
                logger.debug(f"Loading model weights from {path}")
                vggt_model.load_state_dict(torch.load(str(path), map_location=torch.device(vggt_device)))
                model_loaded = True
                break

        if not model_loaded:
            logger.warning("Local model.pt not found, downloading from Hugging Face")
            vggt_model.load_state_dict(
                torch.hub.load_state_dict_from_url(
                    "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt",
                    map_location=torch.device(vggt_device))
            )

        vggt_model.eval()
        vggt_model = vggt_model.to(vggt_device)

        vggt_resources = {
            "model": vggt_model,
            "load_and_preprocess_images": load_and_preprocess_images,
            "unproject_depth_map_to_point_map": unproject_depth_map_to_point_map,
            "pose_encoding_to_extri_intri": pose_encoding_to_extri_intri,
            "viser": viser,
            "viser_tf": viser_tf,
            "segment_sky": segment_sky,
            "download_file_from_url": download_file_from_url
        }
        return True
    except Exception as e:
        logger.error(f"Failed to load VGGT model: {str(e)}", exc_info=True)
        vggt_model = None
        vggt_device = "cpu"
        return False


def cleanup_vggt():
    """清理 VGGT 相关资源"""
    global vggt_model, vggt_device, vggt_resources
    try:
        if vggt_model is not None:
            vggt_model.cpu()
            del vggt_model
            vggt_model = None

        vggt_resources.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        logger.debug("VGGT resources cleaned up successfully")
    except Exception as e:
        logger.error(f"Failed to cleanup VGGT resources: {str(e)}")


def apply_sky_segmentation(conf, image_folder, segment_sky, download_file_from_url):
    """应用天空分割到置信度分数"""
    if onnxruntime is None:
        logger.warning("onnxruntime not available, skipping sky segmentation")
        return conf

    # 添加维度检查和修复
    if conf.ndim == 4 and conf.shape[0] == 1:
        logger.debug(f"Removing batch dimension from confidence map: {conf.shape} -> {conf.squeeze(0).shape}")
        conf = conf.squeeze(0)

    if conf.ndim != 3:
        logger.error(f"Confidence map has unexpected shape: {conf.shape}, skipping sky segmentation")
        return conf

    S, H, W = conf.shape
    sky_masks_dir = Path(image_folder).parent / "sky_masks"
    sky_masks_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).parent.parent
    skyseg_path = project_root / "skyseg.onnx"

    if not skyseg_path.exists():
        logger.error("skyseg.onnx not found. Skipping sky segmentation.")
        return conf

    try:
        skyseg_session = onnxruntime.InferenceSession(str(skyseg_path))
        logger.debug("Successfully loaded skyseg.onnx into InferenceSession")
    except Exception as e:
        logger.error(f"Failed to load skyseg.onnx: {str(e)}")
        return conf

    image_files = sorted(glob.glob(str(Path(image_folder) / "*")))
    sky_mask_list = []

    logger.debug("Generating sky masks...")
    for i, image_path in enumerate(tqdm(image_files[:S], desc="Processing sky masks")):
        image_name = Path(image_path).name
        mask_filepath = sky_masks_dir / f"{Path(image_path).stem}.png"

        if mask_filepath.exists():
            sky_mask = cv2.imread(str(mask_filepath), cv2.IMREAD_GRAYSCALE)
            if sky_mask is not None:
                logger.debug(f"Loaded cached sky mask: {mask_filepath}")
            else:
                logger.warning(f"Failed to load cached mask: {mask_filepath}")
                sky_mask = np.zeros((H, W), dtype=np.uint8)
        else:
            try:
                # 确保图像尺寸一致
                img = cv2.imread(image_path)
                if img is None:
                    logger.error(f"Failed to read image: {image_path}")
                    sky_mask = np.zeros((H, W), dtype=np.uint8)
                else:
                    # 调整图像尺寸以匹配H和W
                    if img.shape[0] != H or img.shape[1] != W:
                        img = cv2.resize(img, (W, H))
                    sky_mask = segment_sky(img, skyseg_session, str(mask_filepath))
                    logger.debug(f"Generated sky mask for {image_name}")
            except Exception as e:
                logger.error(f"Failed to generate sky mask for {image_name}: {str(e)}")
                sky_mask = np.zeros((H, W), dtype=np.uint8)

        # 确保掩码尺寸一致
        if sky_mask.shape[0] != H or sky_mask.shape[1] != W:
            sky_mask = cv2.resize(sky_mask, (W, H), interpolation=cv2.INTER_NEAREST)
        sky_mask_list.append(sky_mask)

    sky_mask_array = np.array(sky_mask_list)
    sky_mask_binary = (sky_mask_array > 128).astype(np.float32)
    conf = conf * (1 - sky_mask_binary)

    logger.debug("Sky segmentation applied successfully")
    return conf


def prepare_viser_data(
        pred_dict,
        init_conf_threshold=25.0,
        use_point_map=False,
        mask_sky=True,
        image_folder=None,
        segment_sky=None,
        download_file_from_url=None
):
    """准备点云数据供前端使用"""
    images = pred_dict["images"]
    world_points_map = pred_dict["world_points"]
    conf_map = pred_dict["world_points_conf"]
    depth_map = pred_dict["depth"]
    depth_conf = pred_dict["depth_conf"]
    extrinsics_cam = pred_dict["extrinsic"]
    intrinsics_cam = pred_dict["intrinsic"]

    if not use_point_map:
        if depth_map.shape[-1] != 1:
            depth_map = depth_map[..., np.newaxis]
        world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)
        conf = depth_conf
    else:
        world_points = world_points_map
        conf = conf_map

    if mask_sky and image_folder is not None and segment_sky is not None:
        try:
            conf = apply_sky_segmentation(conf, image_folder, segment_sky, download_file_from_url)
        except Exception as e:
            logger.error(f"Sky segmentation failed: {str(e)}")

    # 修复图像转置问题 - 处理额外的批次维度
    logger.debug(f"Images shape before processing: {images.shape}")

    # 处理额外的批次维度 (1, S, C, H, W) -> (S, C, H, W)
    if images.ndim == 5 and images.shape[0] == 1:
        logger.debug(f"Removing batch dimension from images: {images.shape} -> {images.squeeze(0).shape}")
        images = images.squeeze(0)

    # 处理额外的批次维度 (1, S, H, W, C) -> (S, H, W, C)
    if images.ndim == 5 and images.shape[0] == 1:
        logger.debug(f"Removing batch dimension from images: {images.shape} -> {images.squeeze(0).shape}")
        images = images.squeeze(0)

    # 标准形状处理
    if images.ndim == 4:
        # 标准形状 (S, C, H, W)
        colors = np.transpose(images, (0, 2, 3, 1))  # 变为 (S, H, W, C)
    elif images.ndim == 3:
        # 单通道图像？添加通道维度
        colors = images[..., np.newaxis]
        colors = np.repeat(colors, 3, axis=-1)  # 变为 (S, H, W, 3)
    else:
        logger.error(f"Unexpected images shape: {images.shape}")
        # 尝试自动修复
        if images.shape[1] == 3 and images.ndim == 4:
            colors = np.transpose(images, (0, 2, 3, 1))
        else:
            # 回退到简单处理
            colors = images

    # 确保所有图像尺寸相同
    if colors.ndim != 4:
        logger.error(f"Unexpected color shape after processing: {colors.shape}")
        return {
            "error": f"Invalid color shape after processing: {colors.shape}"
        }

    S, H, W, C = colors.shape
    logger.debug(f"Final color shape: ({S}, {H}, {W}, {C})")

    # 裁剪点云以匹配图像尺寸
    world_points = world_points[:S, :H, :W, :] if world_points.shape[0] >= S and world_points.shape[1] >= H and \
                                                  world_points.shape[2] >= W else world_points
    conf = conf[:S, :H, :W] if conf.shape[0] >= S and conf.shape[1] >= H and conf.shape[2] >= W else conf

    # 展平数据
    points = world_points.reshape(-1, 3)
    colors_flat = (colors.reshape(-1, 3) * 255).astype(np.uint8)
    conf_flat = conf.reshape(-1)

    # ====== 新增点云数量限制和格式验证 ======
    max_points = 1000000  # 限制最大点数为100万

    if len(conf_flat) > max_points:
        logger.warning(f"Too many points ({len(conf_flat)}), downsampling to {max_points}")
        indices = np.random.choice(len(conf_flat), max_points, replace=False)
        points = points[indices]
        colors_flat = colors_flat[indices]
        conf_flat = conf_flat[indices]

    # 确保点云和颜色数组维度匹配
    if len(points) != len(colors_flat):
        logger.error(f"Points and colors count mismatch: {len(points)} vs {len(colors_flat)}")
        # 取最小值以匹配
        min_length = min(len(points), len(colors_flat))
        points = points[:min_length]
        colors_flat = colors_flat[:min_length]
        conf_flat = conf_flat[:min_length]
    # ====== 结束新增 ======

    cam_to_world_mat = closed_form_inverse_se3(extrinsics_cam)
    cam_to_world = cam_to_world_mat[:, :3, :]

    valid_points = points[np.isfinite(points).all(axis=1)]
    scene_center = np.zeros(3) if len(valid_points) == 0 else np.mean(valid_points, axis=0)

    points_centered = points - scene_center
    cam_to_world[..., -1] -= scene_center

    frame_indices = np.repeat(np.arange(S), H * W)

    cameras = []
    for i in range(S):
        position = cam_to_world[i, :, -1].tolist()
        rotation = viser_tf.SO3.from_matrix(cam_to_world[i, :, :3]).wxyz.tolist()

        # 从原始数组获取图像，确保尺寸正确
        img_array = (images[i] * 255).astype(np.uint8)
        if img_array.ndim == 3 and img_array.shape[0] == 3:  # (C, H, W)
            img = np.transpose(img_array, (1, 2, 0))  # 变为 (H, W, C)
        elif img_array.ndim == 2:  # 灰度图
            img = np.stack([img_array] * 3, axis=-1)
        else:
            img = img_array

        # 确保图像尺寸正确
        if img.shape[0] != H or img.shape[1] != W:
            img = cv2.resize(img, (W, H))

        _, buffer = cv2.imencode('.jpg', img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        cameras.append({
            "position": position,
            "rotation": rotation,
            "image": img_base64,
            "fov": 2 * np.arctan2(W / 2, intrinsics_cam[i, 0, 0]),
            "aspect": W / H
        })

    if len(conf_flat) > 0:
        valid_conf = conf_flat[conf_flat > 0]
        if len(valid_conf) > 0:
            init_threshold_val = np.percentile(valid_conf, init_conf_threshold)
            init_conf_mask = (conf_flat >= init_threshold_val) & (conf_flat > 0.1)
        else:
            init_conf_mask = np.zeros_like(conf_flat, dtype=bool)
    else:
        init_conf_mask = np.zeros_like(conf_flat, dtype=bool)

    if not np.any(init_conf_mask):
        logger.warning("No valid points after confidence thresholding")
        return {
            "points": [],
            "colors": [],
            "conf_flat": [],
            "points_centered": [],
            "colors_flat": [],
            "cameras": cameras,
            "scene_center": scene_center.tolist(),
            "frame_indices": []
        }

    return {
        "points": points_centered[init_conf_mask].tolist(),
        "colors": colors_flat[init_conf_mask].tolist(),
        "conf_flat": conf_flat.tolist(),
        "points_centered": points_centered.tolist(),
        "colors_flat": colors_flat.tolist(),
        "cameras": cameras,
        "scene_center": scene_center.tolist(),
        "frame_indices": frame_indices.tolist()
    }


def tensor_to_numpy(data):
    """递归将张量转换为numpy数组"""
    if isinstance(data, torch.Tensor):
        return data.cpu().numpy()
    elif isinstance(data, dict):
        return {k: tensor_to_numpy(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [tensor_to_numpy(item) for item in data]
    elif isinstance(data, tuple):
        return tuple(tensor_to_numpy(item) for item in data)
    else:
        return data


def reconstruct_images(image_folder):
    """处理图像并生成重建数据，返回点云数据"""
    logger.debug(f"Processing images from folder: {image_folder}")

    image_folder_path = Path(image_folder)
    image_names = sorted(glob.glob(str(image_folder_path / "*")))

    if not image_names:
        logger.error(f"No images found in the folder: {image_folder}")
        return {"error": "No images found in the folder"}, 400

    try:
        if vggt_model is None and not load_vggt_model():
            return {"error": "Failed to load VGGT model"}, 500

        model = vggt_resources.get("model")
        device = vggt_device
        load_and_preprocess_images = vggt_resources.get("load_and_preprocess_images")
        unproject_depth_map_to_point_map = vggt_resources.get("unproject_depth_map_to_point_map")
        pose_encoding_to_extri_intri = vggt_resources.get("pose_encoding_to_extri_intri")
        segment_sky = vggt_resources.get("segment_sky")
        download_file_from_url = vggt_resources.get("download_file_from_url")

        if None in (model, load_and_preprocess_images, unproject_depth_map_to_point_map,
                    pose_encoding_to_extri_intri):
            return {"error": "Required VGGT components not loaded"}, 500

        logger.debug(f"Loading images from {image_folder}...")
        logger.debug(f"Found {len(image_names)} images")

        # 使用全局设备
        device = vggt_device
        model = model.to(device)

        # 直接加载图像，不指定目标尺寸
        images = load_and_preprocess_images(image_names).to(device)
        logger.debug(f"Preprocessed images shape: {images.shape}")

        logger.debug("Running inference...")
        with torch.no_grad():
            predictions = model(images.float())

        pose_enc = predictions["pose_enc"]

        predictions_numpy = {}
        for key, value in predictions.items():
            if key != "pose_enc":
                predictions_numpy[key] = tensor_to_numpy(value)

        logger.debug("Converting pose encoding to extrinsic and intrinsic matrices...")
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])

        predictions_numpy["extrinsic"] = tensor_to_numpy(extrinsic)
        predictions_numpy["intrinsic"] = tensor_to_numpy(intrinsic)

        depth_map = predictions_numpy["depth"]

        # 修复深度图形状问题
        if depth_map.ndim == 5 and depth_map.shape[0] == 1:
            depth_map = depth_map.squeeze(0)
        elif depth_map.ndim == 4 and depth_map.shape[0] == 1:
            depth_map = depth_map.squeeze(0)

        if depth_map.ndim == 3:
            depth_map = depth_map[..., np.newaxis]
        elif depth_map.ndim == 4 and depth_map.shape[-1] != 1:
            if depth_map.shape[1] == 1:
                depth_map = depth_map.transpose(0, 2, 3, 1)
            else:
                depth_map = depth_map[..., np.newaxis]

        num_views = depth_map.shape[0]
        logger.debug(f"Depth map shape after processing: {depth_map.shape}")

        predictions_numpy["depth"] = depth_map

        # 确保视图数匹配
        for key in ["extrinsic", "intrinsic"]:
            if predictions_numpy[key].ndim == 4 and predictions_numpy[key].shape[0] == 1:
                predictions_numpy[key] = predictions_numpy[key].squeeze(0)

            if predictions_numpy[key].shape[0] != num_views:
                if predictions_numpy[key].shape[0] == 1:
                    logger.warning(f"Replicating {key} for {num_views} views")
                    predictions_numpy[key] = np.repeat(predictions_numpy[key], num_views, axis=0)
                else:
                    logger.error(
                        f"Mismatch in views for {key}: expected {num_views}, got {predictions_numpy[key].shape[0]}")
                    return {"error": f"View mismatch for {key}"}, 400

        logger.debug("Computing world points...")
        try:
            world_points = unproject_depth_map_to_point_map(
                depth_map,
                predictions_numpy['extrinsic'],
                predictions_numpy['intrinsic']
            )
            logger.debug(f"World points shape: {world_points.shape}")
        except Exception as e:
            logger.error(f"Error computing world points: {str(e)}", exc_info=True)
            return {"error": f"Failed to generate world points: {str(e)}"}, 400

        predictions_numpy["world_points"] = world_points
        predictions_numpy["world_points_conf"] = predictions_numpy["depth_conf"]

        logger.debug("Preparing viser data...")
        viser_data = prepare_viser_data(
            predictions_numpy,
            init_conf_threshold=25.0,
            use_point_map=False,
            mask_sky=True,
            image_folder=str(image_folder_path),
            segment_sky=segment_sky,
            download_file_from_url=download_file_from_url
        )

        logger.debug("Reconstruction data prepared successfully")
        return viser_data

    except Exception as e:
        logger.error(f"Reconstruction failed: {str(e)}", exc_info=True)
        return {"error": f"Reconstruction failed: {str(e)}"}, 500
    finally:
        cleanup_vggt()