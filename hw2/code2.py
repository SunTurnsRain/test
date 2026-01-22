import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os

def load_faces_data(file_path):
    """加载人脸数据，正确处理2580×700格式（每列代表一张人脸）"""
    # 读取CSV文件，跳过第一行（标题）
    data = np.loadtxt(file_path, delimiter=',', skiprows=0)
    
    print(f"Loaded data shape: {data.shape}")
    
    # 转置数据：使每行代表一张人脸 (700, 2580)
    data = data.T
    
    # 每张图片大小：60×43 = 2580
    image_size = (60, 43)
    
    # 重塑为(700, 60, 43)
    images = data.reshape(700, *image_size)
    
    # 转换为PyTorch张量
    images_tensor = torch.tensor(images, dtype=torch.float32)
    
    return images_tensor

def compute_pca(data, subtract_mean=True):
    """计算PCA，返回特征值、特征向量和均值"""
    num_images, height, width = data.shape
    num_pixels = height * width
    
    # 将数据转换为二维张量 (num_images, num_pixels)
    data_2d = data.view(num_images, num_pixels)
    
    if subtract_mean:
        # 减去均值
        mean = data_2d.mean(dim=0)
        data_centered = data_2d - mean
    else:
        data_centered = data_2d
        mean = None
    
    # 计算协方差矩阵
    cov_matrix = torch.mm(data_centered.t(), data_centered) / (num_images - 1)
    
    # 计算特征值和特征向量
    eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
    
    # 排序特征值和特征向量（从大到小）
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    return eigenvalues, eigenvectors, mean

def visualize_eigenvectors(eigenvectors, num_components=10, image_size=(60, 43)):
    """可视化前num_components个特征脸，使用正确的归一化方法"""
    plt.figure(figsize=(15, 10))
    for i in range(num_components):
        # 提取第i个特征向量
        eigenvector = eigenvectors[:, i].detach().numpy()
        
        # 重要修正：使用特征脸的绝对值最大值进行归一化
        max_abs = np.max(np.abs(eigenvector))
        if max_abs > 0:
            eigenvector = eigenvector / max_abs * 255
        else:
            eigenvector = np.zeros_like(eigenvector)
        
        # 重塑为图像
        eigenvector_image = eigenvector.reshape(image_size).astype(np.uint8)
        
        # 可视化
        plt.subplot(2, 5, i+1)
        plt.imshow(eigenvector_image, cmap='gray', vmin=0, vmax=255)
        plt.title(f'PC {i+1}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def reconstruct_image(data, eigenvectors, mean, num_components):
    """在num_components维空间下重建人脸图像"""
    num_images, height, width = data.shape
    num_pixels = height * width
    data_2d = data.view(num_images, num_pixels)
    
    # 中心化数据（如果需要）
    if mean is not None:
        data_centered = data_2d - mean
    else:
        data_centered = data_2d
    
    # 投影到主成分空间
    projections = torch.mm(data_centered, eigenvectors)
    
    # 重建图像
    reconstructed = torch.mm(projections[:, :num_components], eigenvectors[:, :num_components].t())
    
    # 添加均值（如果需要）
    if mean is not None:
        reconstructed += mean
    
    # 重塑为图像
    reconstructed = reconstructed.view(num_images, height, width)
    
    return reconstructed

if __name__ == "__main__":
    # 加载数据
    print("Loading face data from faces.csv...")
    images = load_faces_data('faces.csv')
    
    # 1. 数据减去均值的情况
    print("\nComputing PCA with mean subtraction...")
    eigenvalues_mean, eigenvectors_mean, mean_mean = compute_pca(images, subtract_mean=True)
    
    # 可视化前10个特征脸（减去均值）
    print("Visualizing first 10 eigenvectors (with mean subtraction)...")
    visualize_eigenvectors(eigenvectors_mean, num_components=10)
    
    # 2. 数据不减去均值的情况
    print("\nComputing PCA without mean subtraction...")
    eigenvalues_no_mean, eigenvectors_no_mean, mean_no_mean = compute_pca(images, subtract_mean=False)
    
    # 可视化前10个特征脸（不减去均值）
    print("Visualizing first 10 eigenvectors (without mean subtraction)...")
    visualize_eigenvectors(eigenvectors_no_mean, num_components=10)
    
    # 3. 重建第一张人脸图像
    print("\nReconstructing first image with 7 components...")
    reconstructed_7d = reconstruct_image(images[:1], eigenvectors_mean, mean_mean, 7)
    
    print("Reconstructing first image with 54 components...")
    reconstructed_54d = reconstruct_image(images[:1], eigenvectors_mean, mean_mean, 54)
    
    # 可视化重建结果（修正显示范围）
    plt.figure(figsize=(15, 5))
    
    # 原始图像
    plt.subplot(1, 3, 1)
    plt.imshow(images[0].numpy().astype(np.uint8), cmap='gray', vmin=0, vmax=255)
    plt.title('Original Image')
    plt.axis('off')
    
    # 7维重建
    plt.subplot(1, 3, 2)
    recon_7d = reconstructed_7d[0].detach().numpy()
    # 确保数值在0-255范围内
    recon_7d = np.clip(recon_7d, 0, 255).astype(np.uint8)
    plt.imshow(recon_7d, cmap='gray', vmin=0, vmax=255)
    plt.title('7D Reconstruction')
    plt.axis('off')
    
    # 54维重建
    plt.subplot(1, 3, 3)
    recon_54d = reconstructed_54d[0].detach().numpy()
    recon_54d = np.clip(recon_54d, 0, 255).astype(np.uint8)
    plt.imshow(recon_54d, cmap='gray', vmin=0, vmax=255)
    plt.title('54D Reconstruction')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("\nAnalysis complete. Visualizations have been displayed with proper normalization.")