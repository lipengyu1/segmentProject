from flask import Blueprint, request, jsonify, session
import os
import logging
import threading
import numpy as np
import shutil
import glob

# 配置日志
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

from utils.reconstruct_images import reconstruct_images
from utils.reconstruct_images import cleanup_vggt

bp_reconstruct = Blueprint('reconstruct', __name__)
viser_data = {}
data_lock = threading.Lock()


def validate_and_sync_data(points, colors, conf, frame_indices):
    """验证数据一致性并同步到相同长度"""
    # 确保所有数组都是NumPy数组
    points = np.array(points)
    colors = np.array(colors)
    conf = np.array(conf) if conf is not None and len(conf) > 0 else None
    frame_indices = np.array(frame_indices) if frame_indices is not None and len(frame_indices) > 0 else np.zeros(
        len(points))

    # 获取长度
    lengths = {
        "points": len(points),
        "colors": len(colors),
        "conf": len(conf) if conf is not None else 0,
        "frame_indices": len(frame_indices)
    }

    # 如果长度一致，直接返回
    if len(set(lengths.values())) == 1:
        return points, colors, conf, frame_indices

    # 记录不一致的警告
    logger.warning(f"数据长度不一致: {lengths}")

    # 找到最小公共长度
    min_length = min(lengths.values())
    logger.info(f"将数据截断到公共长度: {min_length}")

    # 截断所有数组到最小长度（如果最小长度大于0）
    if min_length > 0:
        points = points[:min_length] if min_length > 0 else np.array([])
        colors = colors[:min_length] if min_length > 0 else np.array([])
        if conf is not None and len(conf) > 0:
            conf = conf[:min_length] if min_length > 0 else np.array([])
        frame_indices = frame_indices[:min_length] if min_length > 0 else np.array([])
    else:
        # 如果最小长度为0，则返回空数组
        points = np.array([])
        colors = np.array([])
        conf = np.array([]) if conf is not None else None
        frame_indices = np.array([])

    return points, colors, conf, frame_indices


@bp_reconstruct.route('/project', methods=['POST'])
def create_project():
    # 检查请求内容类型
    if not request.is_json:
        logger.error("请求内容类型不是 application/json")
        return jsonify({'error': '请求内容类型必须为 application/json'}), 415

    data = request.json
    project_name = data.get('project_name')
    if not project_name:
        logger.error("项目名称为空")
        return jsonify({'error': '项目名称不能为空'}), 400

    project_dir = os.path.join('datasets', project_name)
    os.makedirs(project_dir, exist_ok=True)
    os.makedirs(os.path.join(project_dir, 'original_images'), exist_ok=True)
    os.makedirs(os.path.join(project_dir, 'segmented_images'), exist_ok=True)
    session['project_name'] = project_name
    logger.debug(f"项目创建成功: {project_name}")
    return jsonify({'message': f'项目 "{project_name}" 创建成功'})


@bp_reconstruct.route('/reconstruct', methods=['POST'])
def reconstruct():
    logger.debug("重建端点被调用")

    # 添加请求内容类型检查
    if not request.is_json:
        logger.error("请求内容类型不是 application/json")
        return jsonify({'error': '请求内容类型必须为 application/json'}), 415

    # 获取项目名
    project_name = session.get('project_name')
    if not project_name:
        logger.error("会话中没有项目名称")
        return jsonify({'error': '请先设置项目名'}), 400

    # 获取JSON数据
    try:
        data = request.get_json()
        logger.debug(f"请求JSON数据: {data}")
    except Exception as e:
        logger.error(f"解析JSON失败: {str(e)}")
        return jsonify({'error': '无法解析JSON数据'}), 400

    # 检查必需字段
    if not data:
        logger.error("未收到JSON数据")
        return jsonify({'error': '未收到JSON数据'}), 400

    # 使用请求中的项目名（如果提供）
    project_name = data.get('project_name', project_name)

    # 关键修改：根据请求参数确定图像类型
    # 默认为 'original'（场景生成）
    image_type = data.get('image_type', 'original')

    # 验证图像类型
    if image_type not in ['original', 'segmented']:
        logger.error(f"无效的图像类型: {image_type}")
        return jsonify({'error': '无效的图像类型'}), 400

    # 确定图像目录
    image_folder = os.path.join(
        'datasets',
        project_name,
        'original_images' if image_type == 'original' else 'segmented_images'
    )

    # 检查目录是否存在
    if not os.path.exists(image_folder):
        logger.error(f"图像文件夹未找到: {image_folder}")
        return jsonify({'error': f'{image_type}图像文件夹不存在'}), 404

    # 检查目录是否为空
    if not os.listdir(image_folder):
        logger.error(f"图像文件夹为空: {image_folder}")
        return jsonify({'error': f'{image_type}图像文件夹为空'}), 400

    logger.debug(f"处理 {image_type} 图像来自: {image_folder}")
    result = reconstruct_images(image_folder)

    if isinstance(result, tuple) and "error" in result[0]:
        logger.error(f"重建错误: {result[0]['error']}")
        return jsonify(result[0]), result[1]

    # 重建后立即验证数据一致性
    points = np.array(result["points_centered"])
    colors = np.array(result["colors_flat"])
    conf = np.array(result["conf_flat"]) if "conf_flat" in result else None
    frame_indices = np.array(result["frame_indices"])

    # 同步数据长度
    synced_points, synced_colors, synced_conf, synced_frame_indices = validate_and_sync_data(
        points, colors, conf, frame_indices
    )

    # 更新结果
    result["points_centered"] = synced_points.tolist()
    result["colors_flat"] = synced_colors.tolist()
    if synced_conf is not None:
        result["conf_flat"] = synced_conf.tolist()
    result["frame_indices"] = synced_frame_indices.tolist()

    # 记录同步后的数据维度
    logger.debug(f"数据同步完成 - 点云: {len(synced_points)}, "
                 f"颜色: {len(synced_colors)}, "
                 f"帧索引: {len(synced_frame_indices)}")

    with data_lock:
        # 保存重构使用的图像类型
        result["image_type"] = image_type
        viser_data[project_name] = result

    # 关键修改：根据图像类型设置不同的初始置信度
    if image_type == 'segmented':
        init_conf_threshold = 92.0  # 实物生成默认值
    else:
        init_conf_threshold = 50.0  # 场景生成默认值

    logger.debug(f"使用 {image_type} 图像重建成功")
    return jsonify({
        "message": f"使用{image_type}图像重建成功",
        "point_count": len(result["points_centered"]),
        "image_type": image_type,
        "scene_size": result.get("scene_size", "0×0×0m"),
        "init_conf_threshold": init_conf_threshold  # 返回初始置信度
    })


@bp_reconstruct.route('/api/pointcloud', methods=['GET'])
def get_pointcloud():
    """获取点云数据"""
    project_name = session.get('project_name')
    if not project_name:
        logger.error("会话中没有项目名称")
        return jsonify({'error': '请先设置项目名'}), 400

    with data_lock:
        if project_name not in viser_data:
            logger.error("点云数据未生成")
            return jsonify({'error': '点云数据未生成'}), 404

        data = viser_data[project_name]
        points = np.array(data.get("points_centered", []))
        colors = np.array(data.get("colors_flat", []))

        # 处理置信度数据
        if "conf_flat" in data:
            try:
                conf = np.array(data["conf_flat"], dtype=np.float32)
            except (TypeError, ValueError):
                logger.warning("置信度数据格式错误，使用默认值1.0")
                conf = np.ones(len(points), dtype=np.float32)
        else:
            conf = np.ones(len(points), dtype=np.float32)

        # 处理帧索引数据
        if "frame_indices" in data:
            try:
                frame_indices = np.array(data["frame_indices"], dtype=np.int32)
            except (TypeError, ValueError):
                logger.warning("帧索引数据格式错误，使用默认值0")
                frame_indices = np.zeros(len(points), dtype=np.int32)
        else:
            frame_indices = np.zeros(len(points), dtype=np.int32)

        image_type = data.get("image_type", "original")  # 获取图像类型

        # 验证并同步数据
        points, colors, conf, frame_indices = validate_and_sync_data(
            points, colors, conf, frame_indices
        )

        # 如果点云为空，则返回空数组
        if len(points) == 0:
            return jsonify({
                "points": [],
                "colors": [],
                "cameras": [],
                "scene_center": [0, 0, 0],
                "point_count": 0,
                "image_type": image_type,
                "init_conf_threshold": 50.0
            })

        # 根据图像类型设置初始置信度
        if image_type == 'segmented':
            init_conf_threshold = 92.0  # 实物生成
        else:
            init_conf_threshold = 50.0  # 场景生成

        # 应用初始置信度过滤
        if len(conf) > 0:
            threshold_val = np.percentile(conf, init_conf_threshold)
            conf_mask = (conf >= threshold_val) & (conf > 0.1)
        else:
            conf_mask = np.ones(len(points), dtype=bool)

        filtered_points = points[conf_mask]
        filtered_colors = colors[conf_mask]

        return jsonify({
            "points": filtered_points.tolist(),
            "colors": filtered_colors.tolist(),
            "cameras": data.get("cameras", []),
            "scene_center": data.get("scene_center", [0.0, 0.0, 0.0]),
            "point_count": len(filtered_points),
            "image_type": image_type,
            "init_conf_threshold": init_conf_threshold  # 返回初始置信度
        })


@bp_reconstruct.route('/api/filter-points', methods=['POST'])
def filter_points():
    """动态过滤点云"""
    project_name = session.get('project_name')
    if not project_name:
        logger.error("会话中没有项目名称")
        return jsonify({'error': '请先设置项目名'}), 400

    # 检查请求内容类型
    if not request.is_json:
        logger.error("请求内容类型不是 application/json")
        return jsonify({'error': '请求内容类型必须为 application/json'}), 415

    data = request.json

    # 关键修复1: 确保conf_percent是浮点数
    try:
        conf_percent = float(data.get('conf_percent', 50))
    except (TypeError, ValueError) as e:
        logger.warning(f"置信度参数转换失败: {e}, 使用默认值50.0")
        conf_percent = 50.0

    # 关键修复2: 确保frame_filter是整数或'all'
    frame_filter = data.get('frame', 'all')
    if frame_filter != 'all' and frame_filter is not None:
        try:
            # 转换为整数
            frame_filter = int(frame_filter)
        except (TypeError, ValueError) as e:
            logger.warning(f"帧索引参数转换失败: {e}, 使用全部帧")
            frame_filter = 'all'

    image_type = data.get('image_type', 'original')

    with data_lock:
        if project_name not in viser_data:
            return jsonify({'error': '点云数据未生成'}), 404

        full_data = viser_data[project_name]

        # 关键修复3: 确保数据存在
        points = np.array(full_data.get("points_centered", []))
        colors = np.array(full_data.get("colors_flat", []))

        # 处理置信度数据
        if "conf_flat" in full_data:
            try:
                conf = np.array(full_data["conf_flat"], dtype=np.float32)
            except (TypeError, ValueError):
                logger.warning("置信度数据格式错误，使用默认值1.0")
                conf = np.ones(len(points), dtype=np.float32)
        else:
            conf = np.ones(len(points), dtype=np.float32)

        # 处理帧索引数据
        if "frame_indices" in full_data:
            try:
                frame_indices = np.array(full_data["frame_indices"], dtype=np.int32)
            except (TypeError, ValueError):
                logger.warning("帧索引数据格式错误，使用默认值0")
                frame_indices = np.zeros(len(points), dtype=np.int32)
        else:
            frame_indices = np.zeros(len(points), dtype=np.int32)

        # 验证并同步数据
        points, colors, conf, frame_indices = validate_and_sync_data(
            points, colors, conf, frame_indices
        )

        # 确保数据长度一致
        if len(points) != len(frame_indices):
            logger.error(f"数据同步后仍存在不一致! 点云: {len(points)}, 索引: {len(frame_indices)}")
            return jsonify({"error": "数据同步后仍存在不一致"}), 500

        # 如果点云为空，则直接返回空结果
        if len(points) == 0:
            return jsonify({
                "points": [],
                "colors": [],
                "point_count": 0,
                "conf_percent": conf_percent,
                "scene_center": full_data.get("scene_center", [0.0, 0.0, 0.0]),
                "image_type": image_type
            })

        # 计算置信度阈值 - 添加空数组检查
        if len(conf) > 0:
            threshold_val = np.percentile(conf, conf_percent)
            conf_mask = (conf >= threshold_val) & (conf > 0.1)
        else:
            conf_mask = np.ones(len(points), dtype=bool)

        if frame_filter != 'all' and frame_filter is not None:
            try:
                # 确保frame_filter是整数
                frame_filter = int(frame_filter)
                frame_mask = frame_indices == frame_filter

                # 最终确认掩码形状一致
                if conf_mask.shape != frame_mask.shape:
                    logger.error(f"掩码形状不一致: 置信度掩码 {conf_mask.shape}, 帧掩码 {frame_mask.shape}")
                    return jsonify({"error": "掩码形状不一致"}), 500

                combined_mask = conf_mask & frame_mask
            except Exception as e:
                logger.error(f"帧过滤错误: {str(e)}")
                combined_mask = conf_mask
        else:
            combined_mask = conf_mask

        filtered_points = points[combined_mask]
        filtered_colors = colors[combined_mask]

        # 获取场景中心点
        scene_center = full_data.get("scene_center", [0.0, 0.0, 0.0])

        return jsonify({
            "points": filtered_points.tolist(),
            "colors": filtered_colors.tolist(),
            "point_count": len(filtered_points),
            "conf_percent": conf_percent,  # 返回当前应用的置信度
            "scene_center": scene_center,
            "image_type": image_type  # 返回图像类型
        })


@bp_reconstruct.route('/api/frames', methods=['GET'])
def get_frames():
    """获取可用帧数"""
    project_name = session.get('project_name')
    if not project_name:
        logger.error("会话中没有项目名称")
        return jsonify({'error': '请先设置项目名'}), 400

    with data_lock:
        if project_name not in viser_data:
            logger.error("点云数据未生成")
            return jsonify({'error': '点云数据未生成'}), 404

        data = viser_data[project_name]

        # 确保frame_indices存在
        if "frame_indices" not in data:
            logger.warning("frame_indices 未找到, 返回空帧列表")
            return jsonify({
                "frames": [],
                "total_frames": 0
            })

        frame_indices = np.array(data["frame_indices"])

        # 确保我们有有效的帧索引
        if len(frame_indices) == 0:
            return jsonify({
                "frames": [],
                "total_frames": 0
            })

        # 获取唯一帧索引并排序
        unique_frames = np.unique(frame_indices).tolist()
        unique_frames.sort()  # 确保帧按顺序排列

        # 修复：返回整数数组而不是字符串
        return jsonify({
            "frames": unique_frames,  # 直接返回整数数组
            "total_frames": len(unique_frames),
            "image_type": data.get("image_type", "original")
        })


@bp_reconstruct.route('/shutdown_vggt', methods=['POST'])
def shutdown_vggt():
    """关闭 VGGT 相关内容，仅保留 Flask"""
    global viser_data
    project_name = session.get('project_name')
    if project_name and project_name in viser_data:
        with data_lock:
            del viser_data[project_name]  # 清除项目数据
    cleanup_vggt()  # 清理 VGGT 资源
    logger.debug("VGGT 关闭完成，Flask 保持活动状态")
    return jsonify({"message": "VGGT 资源已关闭"})


# 添加全局错误处理
@bp_reconstruct.errorhandler(500)
def handle_internal_error(e):
    logger.error(f"内部服务器错误: {str(e)}")
    return jsonify(error="内部服务器错误"), 500