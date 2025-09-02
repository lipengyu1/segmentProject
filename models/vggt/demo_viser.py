
import os
import glob
import time
import threading
import argparse
import numpy as np
import torch
from tqdm.auto import tqdm
import viser
import viser.transforms as viser_tf
import cv2
from typing import List, Tuple

'''
网页可视化
'''

try:
    import onnxruntime
except ImportError:
    print("onnxruntime not found. Sky segmentation may not work.")

from visual_util import segment_sky, download_file_from_url
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map


# 实现四元数到旋转矩阵的转换函数
def quaternion_to_rotation_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    将四元数转换为旋转矩阵

    参数:
        quaternions: 四元数张量，形状为 (..., 4)，顺序为 (w, x, y, z)

    返回:
        rotation_matrix: 旋转矩阵张量，形状为 (..., 3, 3)
    """
    # 确保四元数被归一化
    quaternions = quaternions / torch.norm(quaternions, dim=-1, keepdim=True)

    w, x, y, z = quaternions[..., 0], quaternions[..., 1], quaternions[..., 2], quaternions[..., 3]

    # 计算旋转矩阵的元素
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    rotation_matrix = torch.stack([
        1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
        2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)
    ], dim=-1)

    # 重塑为 (..., 3, 3)
    return rotation_matrix.view(*quaternions.shape[:-1], 3, 3)


# 位姿编码转换函数
def pose_encoding_to_extri_intri(
        pose_enc: torch.Tensor,
        image_shape: Tuple[int, int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将位姿编码转换为外参矩阵和内参矩阵

    参数:
        pose_enc: 位姿编码张量，形状为 (S, 9)
        image_shape: 图像形状 (H, W)

    返回:
        extrinsic: 外参矩阵 (S, 3, 4)
        intrinsic: 内参矩阵 (S, 3, 3)
    """
    S = pose_enc.shape[0]
    device = pose_enc.device
    dtype = pose_enc.dtype

    t = pose_enc[:, :3]  # 平移向量 (S, 3)
    q = pose_enc[:, 3:7]  # 旋转四元数 (S, 4)
    f = pose_enc[:, 7:]  # 焦距 (S, 2) - [fx, fy]

    # 四元数转旋转矩阵
    R = quaternion_to_rotation_matrix(q)  # (S, 3, 3)

    # 外参矩阵: [R | t]
    extrinsic = torch.cat([R, t.unsqueeze(-1)], dim=-1)  # (S, 3, 4)

    # 内参矩阵
    H, W = image_shape
    cx, cy = W / 2, H / 2

    # 创建内参矩阵 (S, 3, 3)
    intrinsics = torch.zeros((S, 3, 3), device=device, dtype=dtype)

    # 设置焦距和主点
    intrinsics[:, 0, 0] = f[:, 0]  # fx
    intrinsics[:, 1, 1] = f[:, 1]  # fy
    intrinsics[:, 0, 2] = cx  # cx
    intrinsics[:, 1, 2] = cy  # cy
    intrinsics[:, 2, 2] = 1.0  # 齐次坐标

    return extrinsic, intrinsics


def viser_wrapper(
        pred_dict: dict,
        port: int = 8080,
        init_conf_threshold: float = 50.0,  # represents percentage (e.g., 50 means filter lowest 50%)
        use_point_map: bool = False,
        background_mode: bool = False,
        mask_sky: bool = False,
        image_folder: str = None,
):
    """
    Visualize predicted 3D points and camera poses with viser.
    """
    print(f"Starting viser server on port {port}")

    # 检查所有必要的键是否存在
    required_keys = ["images", "world_points", "world_points_conf",
                     "depth", "depth_conf", "extrinsic", "intrinsic"]
    for key in required_keys:
        if key not in pred_dict:
            raise ValueError(f"Missing required key in pred_dict: {key}")

    server = viser.ViserServer(host="0.0.0.0", port=port)
    server.gui.configure_theme(titlebar_content=None, control_layout="collapsible")

    # Unpack prediction dict
    images = pred_dict["images"]  # (S, 3, H, W)
    world_points_map = pred_dict["world_points"]  # (S, H, W, 3)
    conf_map = pred_dict["world_points_conf"]  # (S, H, W)

    depth_map = pred_dict["depth"]  # (S, H, W, 1)
    depth_conf = pred_dict["depth_conf"]  # (S, H, W)

    extrinsics_cam = pred_dict["extrinsic"]  # (S, 3, 4)
    intrinsics_cam = pred_dict["intrinsic"]  # (S, 3, 3)

    # Compute world points from depth if not using the precomputed point map
    if not use_point_map:
        print("Using depth-based points")
        world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)
        conf = depth_conf
    else:
        print("Using point map")
        world_points = world_points_map
        conf = conf_map

    # Apply sky segmentation if enabled
    if mask_sky and image_folder is not None:
        print("Applying sky segmentation...")
        conf = apply_sky_segmentation(conf, image_folder)

    # Convert images from (S, 3, H, W) to (S, H, W, 3)
    # Then flatten everything for the point cloud
    colors = images.transpose(0, 2, 3, 1)  # now (S, H, W, 3)
    S, H, W, _ = world_points.shape

    # Flatten
    points = world_points.reshape(-1, 3)
    colors_flat = (colors.reshape(-1, 3) * 255).astype(np.uint8)
    conf_flat = conf.reshape(-1)

    cam_to_world_mat = closed_form_inverse_se3(extrinsics_cam)  # shape (S, 4, 4) typically
    # For convenience, we store only (3,4) portion
    cam_to_world = cam_to_world_mat[:, :3, :]

    # Compute scene center and recenter
    scene_center = np.mean(points, axis=0)
    points_centered = points - scene_center
    cam_to_world[..., -1] -= scene_center

    # Store frame indices so we can filter by frame
    frame_indices = np.repeat(np.arange(S), H * W)

    # Build the viser GUI
    gui_show_frames = server.gui.add_checkbox("Show Cameras", initial_value=True)

    # Now the slider represents percentage of points to filter out
    gui_points_conf = server.gui.add_slider(
        "Confidence Percent", min=0, max=100, step=0.1, initial_value=init_conf_threshold
    )

    gui_frame_selector = server.gui.add_dropdown(
        "Show Points from Frames", options=["All"] + [str(i) for i in range(S)], initial_value="All"
    )

    # Create the main point cloud handle
    # Compute the threshold value as the given percentile
    init_threshold_val = np.percentile(conf_flat, init_conf_threshold)
    init_conf_mask = (conf_flat >= init_threshold_val) & (conf_flat > 0.1)
    point_cloud = server.scene.add_point_cloud(
        name="viser_pcd",
        points=points_centered[init_conf_mask],
        colors=colors_flat[init_conf_mask],
        point_size=0.001,
        point_shape="circle",
    )

    # We will store references to frames & frustums so we can toggle visibility
    frames: List[viser.FrameHandle] = []
    frustums: List[viser.CameraFrustumHandle] = []

    def visualize_frames(extrinsics: np.ndarray, images_: np.ndarray) -> None:
        """
        Add camera frames and frustums to the scene.
        """
        # Clear any existing frames or frustums
        for f in frames:
            f.remove()
        frames.clear()
        for fr in frustums:
            fr.remove()
        frustums.clear()

        # Optionally attach a callback that sets the viewpoint to the chosen camera
        def attach_callback(frustum: viser.CameraFrustumHandle, frame: viser.FrameHandle) -> None:
            @frustum.on_click
            def _(_) -> None:
                for client in server.get_clients().values():
                    client.camera.wxyz = frame.wxyz
                    client.camera.position = frame.position

        img_ids = range(S)
        for img_id in tqdm(img_ids, desc="Adding camera frames"):
            cam2world_3x4 = extrinsics[img_id]
            T_world_camera = viser_tf.SE3.from_matrix(cam2world_3x4)

            # Add a small frame axis
            frame_axis = server.scene.add_frame(
                f"frame_{img_id}",
                wxyz=T_world_camera.rotation().wxyz,
                position=T_world_camera.translation(),
                axes_length=0.05,
                axes_radius=0.002,
                origin_radius=0.002,
            )
            frames.append(frame_axis)

            # Convert the image for the frustum
            img = images_[img_id]  # shape (3, H, W)
            img = (img.transpose(1, 2, 0) * 255).astype(np.uint8)
            h, w = img.shape[:2]

            # If you want correct FOV from intrinsics, do something like:
            # fx = intrinsics_cam[img_id, 0, 0]
            # fov = 2 * np.arctan2(h/2, fx)
            # For demonstration, we pick a simple approximate FOV:
            fy = 1.1 * h
            fov = 2 * np.arctan2(h / 2, fy)

            # Add the frustum
            frustum_cam = server.scene.add_camera_frustum(
                f"frame_{img_id}/frustum", fov=fov, aspect=w / h, scale=0.05, image=img, line_width=1.0
            )
            frustums.append(frustum_cam)
            attach_callback(frustum_cam, frame_axis)

    def update_point_cloud() -> None:
        """Update the point cloud based on current GUI selections."""
        # Here we compute the threshold value based on the current percentage
        current_percentage = gui_points_conf.value
        threshold_val = np.percentile(conf_flat, current_percentage)

        print(f"Threshold absolute value: {threshold_val}, percentage: {current_percentage}%")

        conf_mask = (conf_flat >= threshold_val) & (conf_flat > 1e-5)

        if gui_frame_selector.value == "All":
            frame_mask = np.ones_like(conf_mask, dtype=bool)
        else:
            selected_idx = int(gui_frame_selector.value)
            frame_mask = frame_indices == selected_idx

        combined_mask = conf_mask & frame_mask
        point_cloud.points = points_centered[combined_mask]
        point_cloud.colors = colors_flat[combined_mask]

    @gui_points_conf.on_update
    def _(_) -> None:
        update_point_cloud()

    @gui_frame_selector.on_update
    def _(_) -> None:
        update_point_cloud()

    @gui_show_frames.on_update
    def _(_) -> None:
        """Toggle visibility of camera frames and frustums."""
        for f in frames:
            f.visible = gui_show_frames.value
        for fr in frustums:
            fr.visible = gui_show_frames.value

    # Add the camera frames to the scene
    visualize_frames(cam_to_world, images)

    print("Starting viser server...")
    # If background_mode is True, spawn a daemon thread so the main thread can continue.
    if background_mode:

        def server_loop():
            while True:
                time.sleep(0.001)

        thread = threading.Thread(target=server_loop, daemon=True)
        thread.start()
    else:
        while True:
            time.sleep(0.01)

    return server


def apply_sky_segmentation(conf: np.ndarray, image_folder: str) -> np.ndarray:
    """
    Apply sky segmentation to confidence scores.
    """
    S, H, W = conf.shape
    sky_masks_dir = image_folder.rstrip("/") + "_sky_masks"
    os.makedirs(sky_masks_dir, exist_ok=True)

    # Download skyseg.onnx if it doesn't exist
    if not os.path.exists("skyseg.onnx"):
        print("Downloading skyseg.onnx...")
        download_file_from_url("https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx", "skyseg.onnx")

    skyseg_session = onnxruntime.InferenceSession("skyseg.onnx")
    image_files = sorted(glob.glob(os.path.join(image_folder, "*")))
    sky_mask_list = []

    print("Generating sky masks...")
    for i, image_path in enumerate(tqdm(image_files[:S], desc="Generating sky masks")):
        image_name = os.path.basename(image_path)
        mask_filepath = os.path.join(sky_masks_dir, image_name)

        if os.path.exists(mask_filepath):
            sky_mask = cv2.imread(mask_filepath, cv2.IMREAD_GRAYSCALE)
        else:
            sky_mask = segment_sky(image_path, skyseg_session, mask_filepath)

        # Resize mask to match H×W if needed
        if sky_mask.shape[0] != H or sky_mask.shape[1] != W:
            sky_mask = cv2.resize(sky_mask, (W, H))

        sky_mask_list.append(sky_mask)

    # Convert list to numpy array with shape S×H×W
    sky_mask_array = np.array(sky_mask_list)
    # Apply sky mask to confidence scores
    sky_mask_binary = (sky_mask_array > 0.1).astype(np.float32)
    conf = conf * sky_mask_binary

    print("Sky segmentation applied successfully")
    return conf


parser = argparse.ArgumentParser(description="VGGT demo with viser for 3D visualization")
parser.add_argument(
    "--image_folder", type=str, default="examples/kitchen/images/", help="Path to folder containing images"
)
parser.add_argument("--use_point_map", action="store_true", help="Use point map instead of depth-based points")
parser.add_argument("--background_mode", action="store_true", help="Run the viser server in background mode")
parser.add_argument("--port", type=int, default=8080, help="Port number for the viser server")
parser.add_argument(
    "--conf_threshold", type=float, default=25.0, help="Initial percentage of low-confidence points to filter out"
)
parser.add_argument("--mask_sky", action="store_true", help="Apply sky segmentation to filter out sky points")
parser.add_argument("--batch_size", type=int, default=4, help="Batch size for processing images")
parser.add_argument("--monitor_progress", action="store_true", help="Show detailed progress during inference")
parser.add_argument("--save_debug", action="store_true", help="Save intermediate arrays for debugging")


def main():
    """
    Main function for the VGGT demo with viser for 3D visualization.
    """
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Initializing and loading VGGT model...")
    start_load_time = time.time()

    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"

    print("Downloading and loading model weights...")
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))

    model.eval()
    model = model.to(device)

    load_time = time.time() - start_load_time
    print(f"Model loaded in {load_time:.2f} seconds")

    # Use the provided image folder path
    print(f"Loading images from {args.image_folder}...")
    image_names = sorted(glob.glob(os.path.join(args.image_folder, "*")))
    print(f"Found {len(image_names)} images")

    # 加载所有图像
    print("Preprocessing images...")
    start_preprocess_time = time.time()
    all_images = load_and_preprocess_images(image_names).to(device)
    preprocess_time = time.time() - start_preprocess_time
    print(f"Preprocessed {len(image_names)} images in {preprocess_time:.2f} seconds")
    print(f"Preprocessed images shape: {all_images.shape}")

    # 确定数据类型
    if device.type == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32  # CPU使用标准单精度
        print("Using float32 on CPU")

    # 分批处理
    batch_size = args.batch_size
    num_images = all_images.shape[0]
    S = num_images  # 图像总数

    print("Running inference...")
    start_time = time.time()

    # 创建一个空的字典来存储预测结果
    predictions_dict = {
        "depth": [],
        "depth_conf": [],
        "world_points": [],
        "world_points_conf": [],
        "pose_enc": []
    }

    # 计算总批次数
    total_batches = (num_images + batch_size - 1) // batch_size
    print(f"Total batches to process: {total_batches} (batch size: {batch_size})")

    # 使用tqdm创建进度条
    with tqdm(total=total_batches, desc="Processing batches", mininterval=0.5) as pbar:
        with torch.no_grad():
            # 分批处理
            for batch_idx, start_idx in enumerate(range(0, num_images, batch_size)):
                batch_start_time = time.time()
                end_idx = min(start_idx + batch_size, num_images)
                batch = all_images[start_idx:end_idx]
                batch_size_actual = end_idx - start_idx

                print(f"\nProcessing batch {batch_idx + 1}/{total_batches} ({batch_size_actual} images)")
                print(f"  Batch shape: {batch.shape}")

                try:
                    if device.type == 'cuda':
                        with torch.cuda.amp.autocast(dtype=dtype):
                            batch_pred = model(batch)
                    else:
                        # CPU上不使用混合精度
                        batch_pred = model(batch)

                    print(f"  Model inference completed for batch {batch_idx + 1}")
                except Exception as e:
                    print(f"\nError during inference on batch {batch_idx + 1}:")
                    print(e)
                    print(f"Batch shape: {batch.shape}")
                    # 尝试减小批量大小重试
                    if batch_size > 1:
                        print("Trying with smaller batch size...")
                        args.batch_size = max(1, batch_size // 2)
                        print(f"New batch size: {args.batch_size}")
                        # 重新运行main函数
                        return main()
                    else:
                        raise RuntimeError("Inference failed even with batch size 1")

                # 处理结果
                process_start_time = time.time()
                for key in predictions_dict.keys():
                    if key in batch_pred:
                        # 确保我们处理的是张量
                        if isinstance(batch_pred[key], torch.Tensor):
                            tensor = batch_pred[key].cpu().numpy()
                        else:
                            # 如果已经是numpy数组，直接使用
                            tensor = batch_pred[key]

                        # 移除多余的批次维度
                        if tensor.ndim > 1 and tensor.shape[0] == 1:
                            tensor = tensor.squeeze(0)

                        print(f"  {key}: shape {tensor.shape}")

                        predictions_dict[key].append(tensor)

                # 添加时间统计
                batch_time = time.time() - batch_start_time
                process_time = time.time() - process_start_time

                print(
                    f"  Batch processed in {batch_time:.2f} seconds (inference: {batch_time - process_time:.2f}s, processing: {process_time:.2f}s)")

                # 保存调试信息
                if args.save_debug:
                    print("Saving debug arrays...")
                    for key in predictions_dict:
                        if predictions_dict[key]:
                            last_arr = predictions_dict[key][-1]
                            np.save(f"debug_{key}_batch_{batch_idx}.npy", last_arr)

                # 更新进度条
                pbar.update(1)

    inference_time = time.time() - start_time
    print(f"\nInference completed in {inference_time:.2f} seconds")
    print(f"Average batch time: {inference_time / total_batches:.2f} seconds")

    # 合并所有批次的结果
    predictions = {}
    for key in predictions_dict:
        if predictions_dict[key]:
            # 打印所有批次的形状
            shapes = [arr.shape for arr in predictions_dict[key]]
            print(f"\n{key} shapes: {shapes}")

            try:
                # 沿着batch维度拼接
                predictions[key] = np.concatenate(predictions_dict[key], axis=0)
                print(f"Concatenated {key}: shape {predictions[key].shape}")
            except Exception as e:
                print(f"Error concatenating {key}: {e}")
                print(f"Shapes: {[arr.shape for arr in predictions_dict[key]]}")
                # 如果无法拼接，使用第一个数组
                predictions[key] = predictions_dict[key][0]
                print(f"Using first array for {key}")
        else:
            print(f"Warning: No data for {key}")
            predictions[key] = np.array([])

    print("\nFinal prediction shapes:")
    for key in predictions:
        print(f"  {key}: {predictions[key].shape}")

    # 添加图像数据到predictions
    predictions["images"] = all_images.cpu().numpy()

    print("Converting pose encoding to extrinsic and intrinsic matrices...")
    # 确保所有图像有相同的尺寸
    image_shape = all_images.shape[-2:]

    # 检查是否有姿势编码数据
    if "pose_enc" not in predictions or predictions["pose_enc"].size == 0:
        raise RuntimeError("No pose encoding data found in predictions")

    # 将pose_enc转换为张量
    pose_enc_tensor = torch.from_numpy(predictions["pose_enc"]).to(device)

    print(f"Converting {pose_enc_tensor.shape[0]} poses...")

    # 使用修复后的位姿编码转换函数
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        pose_enc_tensor,
        image_shape
    )

    # 添加形状检查
    print(f"Extrinsic shape: {extrinsic.shape}")
    print(f"Intrinsic shape: {intrinsic.shape}")

    if extrinsic.shape[0] != S or intrinsic.shape[0] != S:
        print(
            f"Shape mismatch! Expected {S} cameras, got {extrinsic.shape[0]} extrinsics and {intrinsic.shape[0]} intrinsics")
        # 如果形状不匹配，截取以匹配
        extrinsic = extrinsic[:S]
        intrinsic = intrinsic[:S]

    # 转换回numpy
    predictions["extrinsic"] = extrinsic.cpu().numpy()
    predictions["intrinsic"] = intrinsic.cpu().numpy()

    if args.use_point_map:
        print("Visualizing 3D points from point map")
    else:
        print("Visualizing 3D points by unprojecting depth map by cameras")

    if args.mask_sky:
        print("Sky segmentation enabled - will filter out sky points")

    print("Starting viser visualization...")

    viser_wrapper(
        predictions,
        port=args.port,
        init_conf_threshold=args.conf_threshold,
        use_point_map=args.use_point_map,
        background_mode=args.background_mode,
        mask_sky=args.mask_sky,
        image_folder=args.image_folder,
    )
    print("Visualization complete")


if __name__ == "__main__":
    main()