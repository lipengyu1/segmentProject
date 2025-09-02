

from app import create_app
from flask import request, jsonify, send_from_directory
import os

app = create_app()

# 添加根路由
@app.route('/')
def home():
    return "3D Reconstruction API is running!"

# 处理OPTIONS请求
@app.before_request
def handle_options_request():
    if request.method == 'OPTIONS':
        response = jsonify({'message': 'Preflight request accepted'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', '*')
        response.headers.add('Access-Control-Allow-Methods', '*')
        return response

# 提供静态文件服务（如果需要）
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)