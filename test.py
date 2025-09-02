import os
import pycolmap
import shutil
import sys

# 设置 COLMAP 路径
colmap_bin_path = r"D:\three_demsion\segmentProject\colmap\COLMAP-3.9-windows-no-cuda\bin"
os.environ["PATH"] = colmap_bin_path + os.pathsep + os.environ["PATH"]

# 验证安装
print("pycolmap版本:", pycolmap.__version__)  # 应该为 0.5.0


def run_colmap_cpu_pipeline(image_dir, output_dir):
    """完整的COLMAP处理流程（CPU版本）"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    database_path = os.path.join(output_dir, "database.db")

    # 如果数据库已存在，删除旧数据库
    if os.path.exists(database_path):
        os.remove(database_path)

    # 1. 特征提取 (CPU)
    extract_options = pycolmap.SiftExtractionOptions()
    # 使用字符串形式的索引
    extract_options.gpu_index = "-1"  # 使用 CPU

    print("开始特征提取...")
    try:
        features = pycolmap.extract_features(database_path, image_dir, extract_options)
        print(f"特征提取完成: {len(features)} 张图像")
    except RuntimeError as e:
        print(f"❌ 特征提取失败: {str(e)}")
        print("可能的原因:")
        print("- 图像路径不正确")
        print("- 图像格式不支持")
        print("- 缺少必要的DLL文件")
        return None

    # 2. 特征匹配 (CPU)
    match_options = pycolmap.SiftMatchingOptions()
    match_options.gpu_index = "-1"  # 使用 CPU

    print("开始特征匹配...")
    try:
        matches = pycolmap.match_features(database_path, match_options)
        print(f"特征匹配完成: {len(matches)} 对匹配")
    except RuntimeError as e:
        print(f"❌ 特征匹配失败: {str(e)}")
        return None

    # 3. 稀疏重建
    print("开始稀疏重建...")
    mapper_options = pycolmap.IncrementalMapperOptions()

    try:
        # 自动重建
        reconstructions = pycolmap.automatic_reconstruction(
            database_path,
            image_dir,
            output_dir,
            mapper_options=mapper_options
        )

        # 检查是否有重建结果
        if not reconstructions:
            print("❌ 重建失败: 没有生成任何重建模型")
            print("可能的原因:")
            print("- 图像数量不足 (至少需要10张)")
            print("- 图像之间重叠不足")
            print("- 特征点匹配不足")
            return None

        # 取第一个重建结果
        reconstruction = reconstructions[0]

        # 4. 保存结果
        reconstruction.write(output_dir)
        print(f"重建完成! 结果保存在 {output_dir}")

        # 5. 生成可视化文件
        print("生成可视化文件...")
        ply_path = os.path.join(output_dir, "model.ply")
        pycolmap.export_model(reconstruction, ply_path)

        # 检查文件是否生成
        if os.path.exists(ply_path):
            print(f"✅ PLY文件已生成: {ply_path}")
        else:
            print(f"⚠️ 警告: PLY文件未生成")

        return reconstruction

    except RuntimeError as e:
        print(f"❌ 重建失败: {str(e)}")
        return None


# 使用示例
if __name__ == "__main__":
    # 设置路径
    image_dir = "D:/three_demsion/segmentProject/datasets/lego/images"
    output_dir = "output/reconstruction"

    # 确保图像目录存在且包含图像
    if not os.path.exists(image_dir):
        print(f"❌ 错误: 图像目录 '{image_dir}' 不存在")
        sys.exit(1)

    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"❌ 错误: 图像目录 '{image_dir}' 中没有找到支持的图像文件")
        print("支持的格式: .png, .jpg, .jpeg")
        sys.exit(1)

    print(f"使用图像目录: {image_dir}")
    print(f"找到 {len(image_files)} 张图像")

    # 运行重建流程
    reconstruction = run_colmap_cpu_pipeline(image_dir, output_dir)

    if reconstruction:
        # 打印重建统计信息
        print("\n重建统计:")
        print(f"相机数量: {len(reconstruction.cameras)}")
        print(f"图像数量: {len(reconstruction.images)}")
        print(f"3D点数量: {len(reconstruction.points3D)}")

        # 检查重建质量
        if len(reconstruction.images) < len(image_files):
            print(f"⚠️ 警告: 只有 {len(reconstruction.images)}/{len(image_files)} 张图像被成功重建")
            print("可能的原因:")
            print("- 部分图像质量不佳")
            print("- 图像之间重叠不足")
            print("- 尝试使用更多图像或不同角度")
    else:
        print("❌ 重建失败")
        print("建议:")
        print("1. 尝试使用更多图像 (至少10张)")
        print("2. 确保图像之间有足够的重叠")
        print("3. 检查图像质量 (避免模糊或低对比度)")
        print("4. 尝试使用不同的图像序列")