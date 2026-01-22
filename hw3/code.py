import torch
from torch import nn
from torch.nn import functional as F
from typing import List, Tuple, Dict, Any
import numpy as np
import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
Tensor = torch.Tensor

class BaseVAE(nn.Module):
    def __init__(self):
        super(BaseVAE, self).__init__()
    def encode(self, input: Tensor) -> List[Tensor]:
        raise NotImplementedError
    def decode(self, z: Tensor) -> Tensor:
        raise NotImplementedError
    def forward(self, input: Tensor, **kwargs) -> List[Tensor]:
        raise NotImplementedError
    def loss_function(self, *args, **kwargs) -> Dict[str, Tensor]:
        raise NotImplementedError
    def sample(self, num_samples: int, current_device: int, **kwargs) -> Tensor:
        raise NotImplementedError

class MyVAE(BaseVAE):
    def __init__(self, in_channels: int, latent_dim: int, hidden_dims: List[int] = None, input_size: int = 28, **kwargs) -> None:
        super(MyVAE, self).__init__()
        self.latent_dim = latent_dim
        self.input_size = input_size
        
        modules = []
        if hidden_dims is None:
            hidden_dims = [32, 64, 128]
        
        current_size = input_size
        for i, h_dim in enumerate(hidden_dims):
            current_size = (current_size - 3 + 2*1) // 2 + 1
        self.feature_size = current_size
        self.feature_channels = hidden_dims[-1]
        
        in_ch = in_channels
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_channels=h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU(0.2)
                )
            )
            in_ch = h_dim
            
        self.encoder = nn.Sequential(*modules)
        fc_input_dim = hidden_dims[-1] * self.feature_size * self.feature_size
        self.fc_input_dim = fc_input_dim
        self.fc_mu = nn.Linear(fc_input_dim, latent_dim)
        self.fc_var = nn.Linear(fc_input_dim, latent_dim)
        modules = []
        self.decoder_input = nn.Linear(latent_dim, fc_input_dim)
        hidden_dims_rev = hidden_dims[::-1]
        
        modules.append(
            nn.Sequential(
                nn.ConvTranspose2d(
                    hidden_dims_rev[0],
                    hidden_dims_rev[1],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1
                ),
                nn.BatchNorm2d(hidden_dims_rev[1]),
                nn.LeakyReLU(0.2)
            )
        )
        modules.append(
            nn.Sequential(
                nn.ConvTranspose2d(
                    hidden_dims_rev[1],
                    hidden_dims_rev[2],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1
                ),
                nn.BatchNorm2d(hidden_dims_rev[2]),
                nn.LeakyReLU(0.2)
            )
        )
        
        modules.append(
            nn.Sequential(
                nn.ConvTranspose2d(
                    hidden_dims_rev[2],
                    in_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1
                ),
                nn.Tanh()
            )
        )
        
        self.decoder = nn.Sequential(*modules)
    
    def encode(self, input: Tensor) -> List[Tensor]:
        result = self.encoder(input)
        result = torch.flatten(result, start_dim=1)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        return [mu, log_var]
    
    def decode(self, z: Tensor) -> Tensor:
        result = self.decoder_input(z)
        result = result.view(-1, self.feature_channels, self.feature_size, self.feature_size)
        result = self.decoder(result)
        return result
    
    def reparameterize(self, mu: Tensor, log_var: Tensor) -> Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps * std + mu
    
    def forward(self, input: Tensor, **kwargs) -> List[Tensor]:
        mu, log_var = self.encode(input)
        z = self.reparameterize(mu, log_var)
        return [self.decode(z), input, mu, log_var]
    
    def loss_function(self, *args, **kwargs) -> dict:
        recons = args[0]
        input = args[1]
        mu = args[2]
        log_var = args[3]
        
        kld_weight = kwargs.get('M_N', 0.00025)
        
        if recons.shape[-2:] != input.shape[-2:]:
            diff_h = recons.shape[2] - input.shape[2]
            diff_w = recons.shape[3] - input.shape[3]
            recons = recons[:, :, diff_h//2:diff_h//2+input.shape[2], diff_w//2:diff_w//2+input.shape[3]]
        recons_loss = F.mse_loss(recons, input, reduction='sum') / input.size(0)
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1), dim=0)
        loss = recons_loss + kld_weight * kld_loss
        return {
            'loss': loss,
            'Reconstruction_Loss': recons_loss.detach(),
            'KLD': kld_loss.detach()
        }
    
    def sample(self, num_samples: int, current_device: int, **kwargs) -> Tensor:
        z = torch.randn(num_samples, self.latent_dim).to(current_device)
        return self.decode(z)
    def generate(self, z: Tensor) -> Tensor:
        return self.decode(z)
    
def main():
    latent_dim = 2 
    batch_size = 128
    num_epochs = 5
    learning_rate = 1e-3
    input_size = 28
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        transform=transform,
        download=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    model = MyVAE(
        in_channels=1,
        latent_dim=latent_dim,
        hidden_dims=[32, 64, 128],
        input_size=input_size
    ).to(device)
    
    sample_input = torch.randn(1, 1, 28, 28).to(device)
    with torch.no_grad():
        model.eval()
        output = model(sample_input)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )
    
    model.train()
    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        epoch_recons_loss = 0.0
        epoch_kld_loss = 0.0
        num_batches = 0
        for batch_idx, (imgs, _) in enumerate(train_loader):
            imgs = imgs.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            recons, input, mu, log_var = outputs
            loss_dict = model.loss_function(recons, input, mu, log_var, M_N=0.00025) 
            loss = loss_dict['loss']
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_recons_loss += loss_dict['Reconstruction_Loss'].item()
            epoch_kld_loss += loss_dict['KLD'].item()
            num_batches += 1
            
            if batch_idx % 100 == 0:
                print(f'Epoch [{epoch}/{num_epochs}] Batch [{batch_idx}/{len(train_loader)}] '
                      f'Loss: {loss.item():.4f} Recon: {loss_dict["Reconstruction_Loss"].item():.4f} '
                      f'KLD: {loss_dict["KLD"].item():.4f}')
        
        avg_loss = epoch_loss / num_batches
        avg_recons = epoch_recons_loss / num_batches
        avg_kld = epoch_kld_loss / num_batches
        print(f"Epoch [{epoch:02d}/{num_epochs:02d}] "
              f"Loss: {avg_loss:.4f} Recon: {avg_recons:.4f} KLD: {avg_kld:.4f}")
    
    model.eval()  
    with torch.no_grad():
        n = 11
        grid_x = torch.linspace(-3, 3, n)
        grid_y = torch.linspace(-3, 3, n)
        figure = np.zeros((28 * n, 28 * n), dtype=np.float32)
        for i, yi in enumerate(grid_y):
            for j, xi in enumerate(grid_x):
                z = torch.tensor([[xi.item(), yi.item()]], dtype=torch.float32, device=device)
                x_decoded = model.generate(z)
                if x_decoded.shape[-2:] != (28, 28):
                    diff_h = x_decoded.shape[2] - 28
                    diff_w = x_decoded.shape[3] - 28
                    x_decoded = x_decoded[:, :, diff_h//2:diff_h//2+28, diff_w//2:diff_w//2+28]
                
                digit = x_decoded[0].cpu().numpy().reshape(28, 28)
                digit = (digit + 1) / 2
                digit = np.clip(digit, 0.0, 1.0)
                figure[i * 28: (i + 1) * 28, j * 28: (j + 1) * 28] = digit
        
        plt.figure(figsize=(10, 10))
        plt.imshow(figure, cmap="gray")
        plt.axis("off")
        plt.title("VAE Latent Space Visualization")
        plt.tight_layout()
        plt.savefig("vae_latent_space.png", dpi=150, bbox_inches='tight')
        print("Visualization saved as 'vae_latent_space.png'")
        plt.show()

if __name__ == "__main__":
    main()