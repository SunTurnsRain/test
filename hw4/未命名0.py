import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T
import torch.nn as nn

class RGBPairDataset(Dataset):
    def __init__(self, input_path, output_path):
        self.input_img = Image.open(input_path).convert("RGB")
        self.output_img = Image.open(output_path).convert("RGB")
        assert self.input_img.size == self.output_img.size
        self.transform = T.ToTensor()
        x = self.transform(self.input_img)
        y = self.transform(self.output_img)
        self.x = x.permute(1,2,0).reshape(-1,3)
        self.y = y.permute(1,2,0).reshape(-1,3)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class FlowNet(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 + 3 + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3)
        )

    def forward(self, x, t, cond):
        t = t.expand(x.shape[0], 1)
        inp = torch.cat([x, cond, t], dim=1)
        return self.net(inp)

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = RGBPairDataset(
    "input.png",
    "output.png"
)
loader = DataLoader(dataset, batch_size=8192, shuffle=True)
model = FlowNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(20):
    pbar = tqdm(loader)
    for x0, x1 in pbar:
        x0 = x0.to(device)
        x1 = x1.to(device)
        t = torch.rand(x0.size(0), 1, device=device)
        xt = (1 - t) * x0 + t * x1
        target = x1 - x0
        pred = model(xt, t, x0)
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        pbar.set_description(f"epoch {epoch} loss {loss.item():.6f}")

torch.save(model.state_dict(), "flow_rgb.pth")


def euler_integrate(model, x, cond, reverse=False, steps=50):
    dt = 1.0 / steps
    t = 0.0 if not reverse else 1.0
    for _ in range(steps):
        tt = torch.full((x.size(0),1), t, device=x.device)
        v = model(x, tt, cond)
        x = x + (-dt if reverse else dt) * v
        t += (-dt if reverse else dt)

    return x.clamp(0,1)

model = FlowNet().to(device)
model.load_state_dict(torch.load("flow_rgb.pth"))
model.eval()

transform = T.ToTensor()

img = Image.open("test_input.png").convert("RGB")
tensor = transform(img)
C, H, W = tensor.shape
x = tensor.permute(1,2,0).reshape(-1,3).to(device)
with torch.no_grad():
    y = euler_integrate(model, x, cond=x, reverse=False)

out = y.reshape(H, W, 3).permute(2,0,1)
T.ToPILImage()(out.cpu()).save("pred_output.png")

img = Image.open("test_output.jpg").convert("RGB")
tensor = transform(img)
C, H, W = tensor.shape
y = tensor.permute(1,2,0).reshape(-1,3).to(device)

with torch.no_grad():
    x_rec = euler_integrate(model, y, cond=y, reverse=True)

out = x_rec.reshape(H, W, 3).permute(2,0,1)
T.ToPILImage()(out.cpu()).save("recovered_input.png")
