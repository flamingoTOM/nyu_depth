import os
import csv
import numpy as np
from tqdm import tqdm
from PIL import Image  # 改用PIL读取，兼容中文路径

def create_ground_truth_from_depth(test_depth_dir, output_csv,
                                   image_width=480, image_height=640):
    """
    改用PIL库读取图像，解决中文路径导致的OpenCV读取失败问题
    """
    print("="*50)
    print("开始生成私有真实标签文件（兼容中文路径版）")
    print("="*50)

    # 路径信息
    print(f"\n1. 路径配置：")
    print(f"   - Depth 文件夹路径: {os.path.abspath(test_depth_dir)}")
    print(f"   - 输出 CSV 路径: {os.path.abspath(output_csv)}")

    # 检查文件夹是否存在
    if not os.path.isdir(test_depth_dir):
        print(f"\n❌ 错误：Depth 文件夹 '{test_depth_dir}' 不存在！")
        return

    # 获取所有.png文件
    png_files = [f for f in os.listdir(test_depth_dir) 
                 if os.path.isfile(os.path.join(test_depth_dir, f)) 
                 and f.lower().endswith('.png')]
    
    print(f"\n2. 文件扫描结果：")
    print(f"   - 找到 .png 文件数: {len(png_files)}")
    if len(png_files) == 0:
        print(f"\n❌ 错误：没有找到 .png 文件！")
        return
    print(f"   - 示例文件名: {png_files[:3]}")  # 显示前3个文件名

    # 写入CSV
    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['id', 'depth'])
        writer.writeheader()

        total_pixels = 0
        processed_files = 0
        failed_files = 0

        # 遍历所有.png文件
        for filename in tqdm(png_files, desc="处理文件"):
            # 提取核心文件名（不含扩展名）
            core_name = os.path.splitext(filename)[0]
            file_path = os.path.join(test_depth_dir, filename)

            # 用PIL读取图像（兼容中文路径）
            try:
                # 以灰度模式打开（深度图是单通道）
                with Image.open(file_path) as img:
                    # 转换为numpy数组（灰度图会自动转为二维数组）
                    depth_map = np.array(img, dtype=np.float32)
            except Exception as e:
                print(f"\n⚠️  跳过：文件 '{filename}' 读取失败，错误：{e}")
                failed_files += 1
                continue

            # 检查是否为二维数组（深度图必须是单通道）
            if depth_map.ndim != 2:
                print(f"\n⚠️  跳过：文件 '{filename}' 不是单通道图像，维度为 {depth_map.ndim}")
                failed_files += 1
                continue

            # 调整尺寸（如果不匹配）
            if depth_map.shape != (image_height, image_width):
                print(f"\n⚠️  调整尺寸：文件 '{filename}' 原始尺寸 {depth_map.shape}，预期 {image_height}×{image_width}")
                # 用PIL调整尺寸（比OpenCV更稳定）
                pil_img = Image.fromarray(depth_map)
                resized_img = pil_img.resize((image_width, image_height), Image.NEAREST)
                depth_map = np.array(resized_img, dtype=np.float32)

            # 写入每个像素的深度值
            for y in range(image_height):
                for x in range(image_width):
                    pixel_id = f"{core_name}_{x}_{y}"
                    depth_val = depth_map[y, x]
                    # 处理无效深度（0或负值）
                    if depth_val <= 0:
                        depth_val = 0.0
                    writer.writerow({'id': pixel_id, 'depth': round(depth_val, 6)})
                    total_pixels += 1

            processed_files += 1

        # 最终统计
        print(f"\n" + "="*50)
        print("处理完成！")
        print(f"✅ 成功处理文件数：{processed_files}")
        print(f"❌ 跳过文件数：{failed_files}")
        print(f"📊 总共处理像素数：{total_pixels}")
        print(f"📁 生成的标签文件：{os.path.abspath(output_csv)}")

        if total_pixels > 0:
            print(f"\n✅ 标签文件生成成功！可以打开CSV查看数据了。")
        else:
            print(f"\n⚠️  警告：未生成任何像素数据，请检查文件是否可正常打开。")

if __name__ == '__main__':
    # --- 请根据实际情况修改 ---
    TEST_DEPTH_DIR = 'E:/大作业/单目深度估计/nyu_depth_v2_dataset/test/Depth'  # 你的Depth文件夹路径（即使含中文也能处理）
    OUTPUT_CSV = 'E:/大作业/单目深度估计/nyu_depth_v2_dataset/test_label.csv'  # 输出的CSV文件名
    IMAGE_WIDTH = 480              # 图像宽度（根据你的数据修改）
    IMAGE_HEIGHT = 640             # 图像高度（根据你的数据修改）

    create_ground_truth_from_depth(
        test_depth_dir=TEST_DEPTH_DIR,
        output_csv=OUTPUT_CSV,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT
    )
