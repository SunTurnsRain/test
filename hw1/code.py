import torch
import torchvision.transforms as T
from PIL import Image

def poly11(rgb):
    """
    rgb: (H, W, 3)
    return: (H, W, 11)
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    return torch.stack([
        r, g, b,           
        r*g, r*b, g*b,     
        r*r, g*g, b*b,     
        r*g*b,             
        torch.ones_like(r) 
    ], dim=-1)


def load_img(path):
    img = Image.open(path).convert("RGB")
    t = T.ToTensor()(img)
    return t.permute(1, 2, 0) 


def train_lstsq(train_in, train_out):
    """
    train_in:  (H,W,3)  输入图
    train_out: (H,W,3)  输出图
    """
    H, W, _ = train_in.shape

    X = poly11(train_in).reshape(-1, 11)  
    Y = train_out.reshape(-1, 3)          

    XtX = X.T @ X
    XtY = X.T @ Y      

    W = torch.linalg.solve(XtX, XtY)

    return W


def apply_model(img, W):
    X = poly11(img).reshape(-1, 11)
    Y = X @ W
    out = Y.reshape(img.shape)
    return torch.clamp(out, 0, 1)


if __name__ == "__main__":

    train_in_path = "input.png"
    train_out_path = "output.png"
    test_path = "test.png"


    train_in = load_img(train_in_path)
    train_out = load_img(train_out_path)

    W = train_lstsq(train_in, train_out)

    test_img = load_img(test_path)

    out = apply_model(test_img, W)

    out_img = T.ToPILImage()(out.permute(2, 0, 1))
    out_img.save("test_output.png")
