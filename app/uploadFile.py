
from flask import Blueprint, request, jsonify, session, render_template, send_file
import os
import logging
from PIL import Image
import io
import base64
import cv2

import os
import logging
from pathlib import Path
from flask import Blueprint, request, jsonify, session, render_template, send_file
from PIL import Image
import cv2
import base64

# 配置日志
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

bp = Blueprint('main', __name__)

# 获取项目根目录绝对路径
BASE_DIR = Path(__file__).resolve().parent.parent

# 上传和处理文件夹配置 - 使用绝对路径
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'datasets')
logger.info(f"数据集根目录: {UPLOAD_FOLDER}")

# 确保基础目录存在
os.makedirs(os.path.join(UPLOAD_FOLDER, 'original_images'), exist_ok=True)
os.makedirs(os.path.join(UPLOAD_FOLDER, 'segmented_images'), exist_ok=True)
os.makedirs(os.path.join(UPLOAD_FOLDER, 'videos'), exist_ok=True)


@bp.route('/', methods=['GET', 'POST'])
def setProjectName():
    if request.method == 'GET':
        return render_template('index.html')

    if request.method == 'POST':
        project_name = request.form.get('project_name')
        if not project_name:
            logger.error("Project name is empty")
            return jsonify({'error': '项目名不能为空'}), 400

        project_name = ''.join(c for c in project_name if c.isalnum() or c in ['_', '-'])
        if not project_name:
            logger.error("Project name contains invalid characters")
            return jsonify({'error': '项目名包含非法字符'}), 400

        # 创建项目子目录
        project_paths = {
            'original': os.path.join(UPLOAD_FOLDER, project_name, 'original_images'),
            'segmented': os.path.join(UPLOAD_FOLDER, project_name, 'segmented_images'),
            'videos': os.path.join(UPLOAD_FOLDER, project_name, 'videos')
        }

        try:
            for path in project_paths.values():
                os.makedirs(path, exist_ok=True)
            logger.debug(f"创建项目目录: {project_paths}")
        except Exception as e:
            logger.error(f"创建项目目录失败: {str(e)}")
            return jsonify({'error': f'创建项目文件夹失败: {str(e)}'}), 500

        session['project_name'] = project_name
        return jsonify({'message': f'项目 {project_name} 创建成功', 'project_name': project_name})


@bp.route('/upload', methods=['POST'])
def upload_image():
    project_name = session.get('project_name')
    if not project_name:
        logger.error("未找到项目名")
        return jsonify({'error': '请先设置项目名'}), 400

    # 获取上传类型（原始或分割图像）
    image_type = request.form.get('image_type', 'original')
    if image_type not in ['original', 'segmented']:
        logger.error(f"无效的图像类型: {image_type}")
        return jsonify({'error': '无效的图像类型'}), 400

    # 确定保存路径
    project_path = os.path.join(
        UPLOAD_FOLDER,
        project_name,
        'original_images' if image_type == 'original' else 'segmented_images'
    )

    if not os.path.exists(project_path):
        logger.error(f"项目目录不存在: {project_path}")
        return jsonify({'error': '项目文件夹不存在'}), 400

    files = request.files.getlist('images')
    if not files or all(file.filename == '' for file in files):
        logger.error("没有有效文件上传")
        return jsonify({'error': '没有文件上传'}), 400

    successful_uploads = []
    errors = []

    for file in files:
        if file.filename == '':
            errors.append({'filename': '', 'error': '未选择文件'})
            continue

        if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            filename = file.filename
            image_path = os.path.join(project_path, filename)
            try:
                file.save(image_path)
                successful_uploads.append({
                    'filename': filename,
                    'path': image_path,
                    'type': image_type
                })
                logger.debug(f"保存{image_type}图像: {image_path} | 存在: {os.path.exists(image_path)}")
            except Exception as e:
                errors.append({'filename': filename, 'error': str(e)})
                logger.error(f"保存{image_type}图像失败 {filename}: {str(e)}")
        else:
            errors.append({'filename': file.filename, 'error': '不支持的文件格式'})
            logger.warning(f"不支持的文件格式: {file.filename}")

    response = {
        'message': f'成功上传 {len(successful_uploads)} 张{image_type}图像',
        'uploads': successful_uploads
    }

    if errors:
        response['errors'] = errors
        response['message'] = f'部分{image_type}图像上传成功'

    return jsonify(response)


@bp.route('/uploadVideo', methods=['POST'])
def upload_video():
    project_name = session.get('project_name')
    if not project_name:
        logger.error("未找到项目名")
        return jsonify({'error': '请先设置项目名'}), 400

    project_path = os.path.join(UPLOAD_FOLDER, project_name, 'videos')
    try:
        os.makedirs(project_path, exist_ok=True)
        logger.debug(f"创建视频目录: {project_path}")
    except Exception as e:
        logger.error(f"创建视频目录失败: {str(e)}")
        return jsonify({'error': f'创建视频文件夹失败: {str(e)}'}), 500

    files = request.files.getlist('videos')
    if not files or all(file.filename == '' for file in files):
        logger.error("没有有效文件上传")
        return jsonify({'error': '没有视频文件上传'}), 400

    successful_uploads = []
    errors = []

    for file in files:
        if file.filename == '':
            errors.append({'filename': '', 'error': '未选择视频文件'})
            continue

        if file and file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            filename = file.filename
            video_path = os.path.join(project_path, filename)
            try:
                file.save(video_path)
                successful_uploads.append({'filename': filename, 'path': video_path})
                logger.debug(f"保存视频: {video_path} | 存在: {os.path.exists(video_path)}")
            except Exception as e:
                errors.append({'filename': filename, 'error': str(e)})
                logger.error(f"保存视频失败 {filename}: {str(e)}")
        else:
            errors.append({'filename': file.filename, 'error': '不支持的视频格式'})
            logger.warning(f"不支持的视频格式: {file.filename}")

    if successful_uploads and not errors:
        logger.info(f"成功上传 {len(successful_uploads)} 个视频到 {project_path}")
        return jsonify({'message': f'成功上传 {len(successful_uploads)} 个视频', 'uploads': successful_uploads})
    elif successful_uploads:
        logger.info(f"部分上传成功: {len(successful_uploads)} 个视频, {len(errors)} 个错误")
        return jsonify({'message': '部分视频上传成功', 'uploads': successful_uploads, 'errors': errors})
    else:
        logger.error(f"所有视频上传失败: {errors}")
        return jsonify({'error': '所有视频上传失败', 'errors': errors}), 400


@bp.route('/frameExtraction', methods=['POST'])
def extract_frames():
    project_name = session.get('project_name')
    if not project_name:
        logger.error("未找到项目名")
        return jsonify({'error': '请先设置项目名'}), 400

    data = request.get_json()
    frame_count = data.get('frame')
    if not frame_count or frame_count <= 0:
        logger.error("无效的帧数")
        return jsonify({'error': '无效的帧数'}), 400

    video_dir = os.path.join(UPLOAD_FOLDER, project_name, 'videos')
    output_dir = os.path.join(UPLOAD_FOLDER, project_name, 'original_images')

    try:
        os.makedirs(output_dir, exist_ok=True)
        logger.debug(f"创建图像目录: {output_dir}")
    except Exception as e:
        logger.error(f"创建图像目录失败: {str(e)}")
        return jsonify({'error': f'创建图像文件夹失败: {str(e)}'}), 500

    if not os.path.exists(video_dir) or not os.listdir(video_dir):
        logger.error(f"视频目录中无文件: {video_dir}")
        return jsonify({'error': '项目文件夹中没有视频文件'}), 400

    logger.debug(f"视频目录内容: {os.listdir(video_dir)}")
    logger.debug(f"输出目录内容: {os.listdir(output_dir)}")

    extracted_frames = []
    for video_file in os.listdir(video_dir):
        if video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            video_path = os.path.join(video_dir, video_file)
            base_name = os.path.splitext(video_file)[0]

            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_interval = max(1, total_frames // frame_count)

            frame_saved = 0
            frame_index = 0
            while frame_saved < frame_count and frame_index < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_index % frame_interval == 0:
                    frame_filename = f"{base_name}_frame_{frame_saved + 1}.jpg"
                    frame_path = os.path.join(output_dir, frame_filename)

                    # 保存帧
                    success = cv2.imwrite(frame_path, frame)
                    if success:
                        extracted_frames.append(frame_filename)
                        logger.debug(f"保存帧: {frame_path} | 存在: {os.path.exists(frame_path)}")
                        frame_saved += 1
                    else:
                        logger.error(f"保存帧失败: {frame_path}")

                frame_index += 1

            cap.release()
            logger.info(f"成功从 {video_file} 抽取 {frame_saved} 帧")

    if not extracted_frames:
        logger.error(f"未从视频中抽取到帧: {video_dir}")
        return jsonify({'error': '未能从视频中抽取任何帧'}), 400

    logger.info(f"成功抽取 {len(extracted_frames)} 帧")
    return jsonify({
        'message': f'成功从 {len(os.listdir(video_dir))} 个视频中抽取了 {len(extracted_frames)} 帧',
        'extracted_frames': extracted_frames
    })


@bp.route('/api/projects/<project_name>/images/<image_name>', endpoint='serve_image')
def get_image(project_name, image_name):
    # 构建图像路径 - 使用绝对路径
    image_path = os.path.join(
        UPLOAD_FOLDER,
        project_name,
        'original_images',
        image_name
    )

    logger.debug(f"请求图像: {image_name}")
    logger.debug(f"完整图像路径: {image_path}")
    logger.debug(f"路径是否存在: {os.path.exists(image_path)}")

    # 检查文件是否存在
    if os.path.exists(image_path):
        return send_file(image_path, mimetype='image/jpeg')
    else:
        # 调试信息：列出项目目录内容
        project_dir = os.path.join(UPLOAD_FOLDER, project_name)
        if os.path.exists(project_dir):
            files = os.listdir(project_dir)
            logger.warning(f"项目目录内容: {files}")
            if 'original_images' in files:
                img_files = os.listdir(os.path.join(project_dir, 'original_images'))
                logger.warning(f"图像目录内容: {img_files}")

        logger.error(f"图像未找到: {image_path}")
        return jsonify({'error': f'图像未找到: {image_name}'}), 404


@bp.route('/get_images', methods=['GET'], endpoint='list_images')
def get_images():
    project_name = session.get('project_name')
    if not project_name:
        logger.error("未找到项目名")
        return jsonify({'error': '请先设置项目名'}), 400

    # 获取图像类型参数
    image_type = request.args.get('type', 'original')
    if image_type not in ['original', 'segmented']:
        logger.error(f"无效的图像类型: {image_type}")
        return jsonify({'error': '无效的图像类型'}), 400

    project_root = os.path.join(UPLOAD_FOLDER, project_name)
    project_path = os.path.join(
        UPLOAD_FOLDER,
        project_name,
        'original_images' if image_type == 'original' else 'segmented_images'
    )

    if not os.path.exists(project_path):
        logger.error(f"项目目录不存在: {project_path}")
        return jsonify({'error': '项目文件夹不存在'}), 400

    logger.debug(f"扫描图像目录: {project_path}")
    logger.debug(f"目录内容: {os.listdir(project_path)}")

    images = []
    thumbnail_dir = os.path.join(project_root, 'thumbnails', image_type)
    os.makedirs(thumbnail_dir, exist_ok=True)

    for filename in os.listdir(project_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(project_path, filename)
            thumbnail_path = os.path.join(thumbnail_dir, f"thumb_{filename}")

            try:
                # 生成缩略图
                with Image.open(image_path) as img:
                    img.thumbnail((100, 100))
                    img.save(thumbnail_path, 'JPEG')
                    logger.debug(f"生成缩略图: {thumbnail_path}")

                # 读取缩略图数据
                with open(thumbnail_path, 'rb') as thumb_file:
                    thumbnail_data = base64.b64encode(thumb_file.read()).decode('utf-8')
                    images.append({
                        'filename': filename,
                        'path': f'/api/projects/{project_name}/images/{filename}',
                        'thumbnail': f"data:image/jpeg;base64,{thumbnail_data}",
                        'type': image_type
                    })
            except Exception as e:
                logger.error(f"处理图像失败 {filename}: {str(e)}")
                images.append({
                    'filename': filename,
                    'path': f'/api/projects/{project_name}/images/{filename}',
                    'thumbnail': None,
                    'error': str(e),
                    'type': image_type
                })

    if not images:
        logger.warning(f"项目目录中无{image_type}图像: {project_path}")
        return jsonify({
            'message': f'项目文件夹中没有{image_type}图像',
            'images': [],
            'type': image_type
        })

    logger.info(f"找到 {len(images)} 张{image_type}图像")
    return jsonify({
        'message': f'{image_type}图像列表获取成功',
        'images': images,
        'type': image_type
    })