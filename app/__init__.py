# # import os
# # from flask import Flask
# #
# # def create_app():
# #     base_dir = os.path.abspath(os.path.dirname(__file__))  # app/
# #     template_dir = os.path.join(base_dir, '..', 'templates')  # 回到根目录找 templates
# #
# #     app = Flask(__name__, template_folder=template_dir)
# #     app.config.from_object('config.Config')
# #
# #     from . import uploadFile
# #     from . import reconstruct
# #     from . import export
# #     from . import data_process
# #     app.register_blueprint(uploadFile.bp)
# #     app.register_blueprint(reconstruct.bp_reconstruct)
# #     app.register_blueprint(export.bp_export)
# #     app.register_blueprint(data_process.bp_data_process)
# #     return app
#
# import os
# from flask import Flask, render_template, request, send_from_directory, session
# import logging
#
# logging.basicConfig(level=logging.DEBUG)
# logger = logging.getLogger(__name__)
#
# def create_app():
#     base_dir = os.path.abspath(os.path.dirname(__file__))  # app/
#     template_dir = os.path.join(base_dir, '..', 'templates')  # 回到根目录找 templates
#
#     app = Flask(__name__, template_folder=template_dir)
#     app.config.from_object('config.Config')
#
#     # 注册蓝图
#     from . import uploadFile
#     from . import reconstruct
#     from . import export
#     from . import data_process
#     from . import segment_object
#     app.register_blueprint(uploadFile.bp)
#     app.register_blueprint(reconstruct.bp_reconstruct)
#     app.register_blueprint(export.bp_export)
#     app.register_blueprint(data_process.bp_data_process)
#     app.register_blueprint(segment_object.bp_segment_object)
#
#     # 添加新的路由处理 /seg.html
#     @app.route('/seg.html')
#     def segmentation():
#         project_name = request.args.get('project_name')
#         if not project_name:
#             return "项目名称未提供", 400
#         session['project_name'] = project_name
#         logger.debug(f"Setting project_name in session: {project_name}")
#         return render_template('seg.html', project_name=project_name)
#
#     # 配置静态文件路由以提供图像
#     @app.route('/static/images/<path:filename>')
#     def serve_image(filename):
#         project_name = session.get('project_name')
#         logger.debug(f"Requested filename: {filename}, project_name: {project_name}")
#         if not project_name:
#             logger.error("Project name not found in session")
#             return "请先设置项目名", 400
#         upload_folder = os.path.abspath(app.config['UPLOAD_FOLDER'])  # 获取绝对路径
#         logger.debug(f"UPLOAD_FOLDER: {upload_folder}")
#
#         image_dir = os.path.join(upload_folder, project_name, 'images')
#         logger.debug(f"Serving from directory: {image_dir}")
#         try:
#             return send_from_directory(image_dir, filename)
#         except FileNotFoundError:
#             logger.error(f"File not found: {os.path.join(image_dir, filename)}")
#             return "文件未找到", 404
#
#     return app


import os
from flask import Flask, render_template, request, send_from_directory, session
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


def create_app():
    base_dir = os.path.abspath(os.path.dirname(__file__))  # app/
    template_dir = os.path.join(base_dir, '..', 'templates')  # 回到根目录找 templates

    app = Flask(__name__, template_folder=template_dir)
    app.config.from_object('config.Config')

    # 设置密钥用于session
    app.secret_key = 'your_secret_key_here'

    # 注册蓝图
    from . import uploadFile
    from . import reconstruct
    from . import export
    from . import data_process
    from . import segment_object
    app.register_blueprint(uploadFile.bp)
    app.register_blueprint(reconstruct.bp_reconstruct)
    app.register_blueprint(export.bp_export)
    app.register_blueprint(data_process.bp_data_process)
    app.register_blueprint(segment_object.bp_segment_object)

    # 添加新的路由处理 /seg.html
    @app.route('/seg.html')
    def segmentation():
        project_name = request.args.get('project_name')
        if not project_name:
            return "项目名称未提供", 400
        session['project_name'] = project_name
        logger.debug(f"Setting project_name in session: {project_name}")
        return render_template('seg.html', project_name=project_name)

    # 配置静态文件路由以提供图像
    @app.route('/static/images/<path:filename>')
    def serve_image(filename):
        project_name = session.get('project_name')
        logger.debug(f"Requested filename: {filename}, project_name: {project_name}")
        if not project_name:
            logger.error("Project name not found in session")
            return "请先设置项目名", 400

        # 从配置中获取上传文件夹
        upload_folder = os.path.abspath(app.config.get('UPLOAD_FOLDER', 'datasets'))
        logger.debug(f"UPLOAD_FOLDER: {upload_folder}")

        # 构建完整的图像路径
        image_dir = os.path.join(upload_folder, project_name, 'images')
        logger.debug(f"Serving from directory: {image_dir}")

        # 验证路径是否存在
        if not os.path.exists(image_dir):
            logger.error(f"Image directory not found: {image_dir}")
            return "图像目录不存在", 404

        try:
            return send_from_directory(image_dir, filename)
        except FileNotFoundError:
            logger.error(f"File not found: {os.path.join(image_dir, filename)}")
            return "文件未找到", 404

    return app