import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os

def load_faces_data(file_path):
    data = np.loadtxt(file_path, delimiter=',')
    data = data.T
    image_size = (60, 43)
    images = data.reshape(700, *image_size)
    images_tensor = torch.tensor(images, dtype=torch.float32)
    print(images_tensor)

    return images_tensor

def compute_pca(data, subtract_mean=True):

    num_images, height, width = data.shape
    num_pixels = height * width
    data_2d = data.view(num_images, num_pixels)
    if subtract_mean:
        mean = data_2d.mean(dim=0)
        data_centered = data_2d - mean
    else:
        data_centered = data_2d
        mean = None
    
    cov_matrix = torch.mm(data_centered.t(), data_centered) / (num_images - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    return eigenvalues, eigenvectors, mean

def visualize_eigenvectors(eigenvectors, num_components=10, image_size=(60, 43)):

    plt.figure(figsize=(15, 10))
    for i in range(num_components):

        eigenvector = eigenvectors[:, i]
        eigenvector_image = eigenvector.view(image_size).detach().numpy()
        eigenvector_image = (eigenvector_image - eigenvector_image.min()) / (eigenvector_image.max() - eigenvector_image.min()) * 255
        eigenvector_image = eigenvector_image.astype(np.uint8)
        
        plt.subplot(2, 5, i+1)
        plt.imshow(eigenvector_image, cmap='gray')
        plt.title(f'PC {i+1}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def reconstruct_image(data, eigenvectors, mean, num_components):
    num_images, height, width = data.shape
    num_pixels = height * width
    data_2d = data.view(num_images, num_pixels)
    if mean is not None:
        data_centered = data_2d - mean
    else:
        data_centered = data_2d
    
    projections = torch.mm(data_centered, eigenvectors)
    reconstructed = torch.mm(projections[:, :num_components], eigenvectors[:, :num_components].t())
    
    if mean is not None:
        reconstructed += mean
    
    reconstructed = reconstructed.view(num_images, height, width)
    
    return reconstructed

if __name__ == "__main__":

    images = load_faces_data('faces.csv')
    # 1. 数据减去均值的情况
    eigenvalues_mean, eigenvectors_mean, mean_mean = compute_pca(images, subtract_mean=True)
    
    # 可视化前10个特征脸（减去均值）
    visualize_eigenvectors(eigenvectors_mean, num_components=10)
    
    # 2. 数据不减去均值的情况
    eigenvalues_no_mean, eigenvectors_no_mean, mean_no_mean = compute_pca(images, subtract_mean=False)
    
    # 可视化前10个特征脸（不减去均值）
    visualize_eigenvectors(eigenvectors_no_mean, num_components=10)
    
    # 3. 重建第一张人脸图像
    reconstructed_7d = reconstruct_image(images[:1], eigenvectors_mean, mean_mean, 7)
    
    reconstructed_54d = reconstruct_image(images[:1], eigenvectors_mean, mean_mean, 54)
    

    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(images[0].numpy(), cmap='gray')
    plt.title('Original Image')
    plt.axis('off')
    
    # 7维重建
    plt.subplot(1, 3, 2)
    plt.imshow(reconstructed_7d[0].detach().numpy(), cmap='gray')
    plt.title('7D Reconstruction')
    plt.axis('off')
    
    # 54维重建
    plt.subplot(1, 3, 3)
    plt.imshow(reconstructed_54d[0].detach().numpy(), cmap='gray')
    plt.title('54D Reconstruction')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    