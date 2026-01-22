import torch
from torch import nn
from torch.nn import functional as F
from .types_ import *

import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

class MyVAE(BaseVAE):

    def __init__(self,in_channels:int,latent_dim:int,hidden_dims:List=None, **kwargs)->None:
        super(MyVAE,self).__init__()
        self.latent_dim=laten_dim
        
        modules=[]
        if hidden_dims is None:
            hidden_dims=[32,64,128,256,512]
            
        for h_dim in hidden_dims:
            modules.append(nn.Sequential(nn.Conv2d(in_channels,out_channels=h_dim,kernel_size=3,stride=2,padding=1),nn.BatchNorm2d(h_dim),nn.LeakyReLU()))
            
            in_channels=h_dim
            
        self.encoder=nn.Sequential(*modules)
        self.fc_mu=nn.Linear(hidden_dims[-1]*4,latent_dim)
        self.fc_var=nn.Linear(hidden_dims[-1]*4,latent_dim)
        
        modules=[]
        self.decoder_input=nn.Linear(latent_dim,hidden_dims[-1]*4)
        hidden_dims.reverse()
        
        for i in range(len(hidden_dims)-1):
            modules.append(nn.Sequential(nn.ConvTranspose2d(hidden_dims[i],hidden_dims[i+1], kernel_size=3,stride=2,padding=1,output_padding=1),nn.BatchNorm2d(hidden_dims[i+1]),nn.LeakyReLU()))
            
        self.decoder=nn.Sequential(*modules)
        self.final_layer=nn.Sequential(nn.ConvTranspose2d(hidden_dims[-1],hidden_dims[-1], kernel_size=3,stride=2,padding=1,output_padding=1),nn.BatchNorm2d(hidden_dims[-1]),nn.LeakyReLU(),nn.Conv2d(hidden_dims[-1],out_channels=3,kernel_size=3,oadding=1),nn.Tanh())

    def encode(self,input:Tensor)->List[Tensor]:
        result=self.encoder(input)
        result=torch.flatten(result,start_dim=1)
        
        mu=self.fc_mu(result)
        log_var=self.fc_var(result)
        
        return [mu, log_var]
    
    def decode(self, z:Tensor)->Tensor:
        
        result=self.decoder_input(z)
        result=result.view(-1,512,2,2)
        result=self.decoder(result)
        result=self.final_layer(result)
        return result
    
    def reparameterize(self,mu:Tensor,logvar:Tensor)->Tensor:
        std=torch.exp(0.5*logvar)
        eps=torch.randn_like(std)
        return eps*std+mu
    
    def forward(self,input:Tensor,**kwargs)->List[Tensor]:
        mu,log_var=self.encode(input)
        z=self.reparameterize(mu,log_var)
        return [self.decode(z),input,mu,log_var]
    
    def loss_function(self,*args,**kwargs)->dict:
        recons=args[0]
        input=args[1]
        mu=args[2]
        log_var=args[3]
        
        kld_weight=kwargs['M_N']
        recons_loss=F.mse_loss(recons,input)
        
        kld_loss=torch.mean(-0.5*torch.sum(1+log_var-mu ** 2-log_var.exp(),dim=1),dim=0)
        
        loss=recons_loss+kld_weight * kld_loss
        return {'loss':loss,'Reconstruction_loss':recons_loss.detach(),'KLD':-kld_loss.detach()}
    
    def sample(self,num_sample:int,current_device:int,**kwargs)->Tensor:
        z=torch.randn(num_samples,self.latent_dim)
        z=z.to(current_device)
        samples=self.decode(z)
        return samples
    

def main():
    # 超参数
    original_dim = 28 * 28        # MNIST 28x28
    intermediate_dim = 256
    latent_dim = 2                # 2 维便于可视化
    batch_size = 1000             # MNIST 60000 可以被 1000 整除
    num_epochs = 50
    learning_rate = 0.01
    weight_decay = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据集：MNIST
    transform = transforms.ToTensor()  # 输出 [0,1]
    train_dataset = datasets.MNIST(root="./data",
                                   train=True,
                                   transform=transform,
                                   download=True)
    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True)

    # 初始化模型与优化器
    model = VAE(original_dim, intermediate_dim, latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=learning_rate,
                                  weight_decay=weight_decay)

    # 训练
    model.train()
    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        num_samples = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device)

            optimizer.zero_grad()
            loss = model(imgs)
            loss.backward()
            optimizer.step()

            bs = imgs.size(0)
            epoch_loss += loss.item() * bs
            num_samples += bs

        avg_loss = epoch_loss / num_samples
        print(f"Epoch [{epoch:02d}/{num_epochs:02d}]  Loss: {avg_loss:.4f}")

    # 训练结束，做隐空间可视化
    model.eval()
    with torch.no_grad():
        # 在 (0,0) 附近取一个 11x11 的网格点，这里取 [-3,3] 区间
        n = 11
        grid_x = torch.linspace(-3, 3, n)
        grid_y = torch.linspace(-3, 3, n)

        # 大画布：把 11x11 张 28x28 的图粘在一起
        figure = np.zeros((28 * n, 28 * n), dtype=np.float32)

        for i, yi in enumerate(grid_y):
            for j, xi in enumerate(grid_x):
                # 构造当前的 2D 隐向量 (xi, yi)
                z = torch.tensor([[xi.item(), yi.item()]], dtype=torch.float32, device=device)
                x_decoded = model.generate(z)
                digit = x_decoded[0].cpu().numpy().reshape(28, 28)
                # 简单裁剪到 [0,1]，避免数值溢出影响展示
                digit = np.clip(digit, 0.0, 1.0)

                row_start = i * 28
                row_end = row_start + 28
                col_start = j * 28
                col_end = col_start + 28
                figure[row_start:row_end, col_start:col_end] = digit

        plt.figure(figsize=(8, 8))
        plt.imshow(figure, cmap="gray")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
        
if __name__=="main":
    main()