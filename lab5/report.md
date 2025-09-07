# 实验五：生成网络图像编辑

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> 韩律元，2022111817 </div> </center>

## 实验任务

使用一个 gan 网络对一张你自己的图像（推荐人脸照片）进行编辑

## 实验内容

1. 复现一个 GAN（推荐 stylegan，这个比较好用一点），确保可以用 stylegan 的生成 1024x1024 图像的功能。
2. 选择一种合适的编码器（Encoder），提示：可以用上个实验的预训练 CLIP 作为 Encoder，用这个编码器将图像变为 Embedding
3. 将图像 Embedding 送入 stylegan 中，通过控制空间编码的参数，进行一些有趣的修改

## 实验环境

软件环境：

- Windows 11;
- WSL Debian;
- Python 3.9.19;
- VSCode

硬件：

- CPU: AMD Ryzen 5 7500F;
- GPU: NVIDIA GeForce RTX 4060Ti 16GB;
- RAM: 32GB

## 实验原理

生成对抗网络（GAN）是一种强大的深度学习架构，它通过两个神经网络的对抗性训练来生成逼真的新数据。这个架构的核心思想是让两个网络相互竞争，从而在彼此博弈中不断改进，最终达到生成高质量数据的目的。GAN 的魅力在于它能够从现有的训练数据中学习其分布特性，并生成与之高度相似的全新数据。比如，从现有的图像数据库中生成逼真的新图像，或者从一组音乐片段中生成全新的旋律。

在 GAN 的架构中，有两个主要的组成部分：生成器（Generator）和判别器（Discriminator）。生成器的任务是接收一个随机噪声向量作为输入，通过神经网络的变换逐步将这些噪声映射成尽可能逼真的数据样本。它的目标是从无序的随机信号中创作出 **它认为** 能够以假乱真的新数据。

另一方面，判别器则扮演一个“鉴定专家”的角色。它的任务是接收输入数据，并判断这些数据是来自真实的数据集，还是生成器伪造的。判别器会不断调整自身，以提高其辨别真伪的能力。这样，判别器的目标是让自己尽可能地准确区分出真实数据和生成数据。

GAN 的训练过程可以被看作是一场零和博弈。生成器试图欺骗判别器，让其相信伪造的数据是真实的；而判别器则竭尽全力去揭穿生成器的“骗局”。这一对抗过程的目标是找到一种平衡状态，即当生成器能够生成足够真实的数据时，判别器无法轻易辨别真伪，也就是说，判别器的判断接近随机猜测（比如 50% 概率认为是真的，50% 概率认为是假的）。

训练 GAN 的过程中，两者的学习是交替进行的。首先，固定生成器的参数，让判别器学习如何更好地区分真实数据和伪造数据；接着，固定判别器的参数，让生成器通过判别器的反馈来改进自己生成数据的能力。这个过程反复进行，每一步都让两个网络变得更强，最终生成器能够以假乱真，判别器的区分能力则被逼近其极限。

GAN 的成功背后是其能够逼近训练数据的真实分布。在理论上，GAN 的目标是最小化生成器生成数据分布与真实数据分布之间的差异，这通常通过对抗性损失函数（如交叉熵或 JS 散度）来实现。这种损失函数在生成器和判别器之间形成了一种动态平衡的机制，使得两者都在不断提升自己的能力。

### 风格化原理

风格化的实现基于生成对抗网络（GAN）和潜在空间操作技术，主要使用了 StyleGAN3 生成器和 e4e（encoder4editing）编码器。e4e 编码器通过将输入图像映射到 W+ 潜在空间，使得该空间中的点可以通过加权调整来控制生成图像的风格和特征。StyleGAN3 是一种先进的生成对抗网络，专注于高质量图像生成，其核心在于将潜在空间向量 w 转换为图像，并支持逐维调整潜在空间向量以精确控制生成图像的风格和细节。通过操作潜在空间向量的不同维度，可以实现局部或全局的风格变化，这是风格化效果得以实现的关键机制。

### 图像编辑原理

在实验中，通过分段调整潜在向量的不同维度来观察图像的变化。具体方法是对潜在向量的某一维度区间（如前 20 维）进行修改，并引入一个强度值（intensity）来控制调整的幅度。这种分段调整的方式能够实现对图像局部特征的精确控制，例如面部表情、背景风格等。由于每个维度区间对应的潜在空间编码的特征不同，修改某一区间会聚焦于特定特征的变化。例如，低维度的调整往往影响图像的整体结构，而高维度的调整则更关注细节和风格。通过这种方式，可以系统地探索潜在空间对生成图像的影响，并实现针对性的风格化效果。

## 代码实现

本段代码 512 维以 20 为一个区间，分别进行处理，每个区间都修改同样的 intensity，旨在探索不同维度在人脸图像上的体现，通过调整强度来使这种变化更明显，便于观察。

```python
import sys
import os
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
import importlib.util
import torch.nn.functional as F

# 设置随机
def set_seed(seed=56):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(3)

# 添加 StyleGAN3 和 encoder4editing 的路径
stylegan3_path = r"~/stylegan/stylegan3-main/stylegan3-main"
encoder4editing_path = r"~/stylegan/encoder4editing-main/encoder4editing-main"

if os.path.exists(stylegan3_path):
    sys.path.append(stylegan3_path)
if os.path.exists(encoder4editing_path):
    sys.path.append(encoder4editing_path)

# 导入 dnnlib 和 legacy
try:
    import dnnlib
    import legacy
except ImportError as e:
    print("Failed to import modules:", e)

# 手动加载 psp.py 文件
psp_path = os.path.join(encoder4editing_path, "models", "psp.py")
spec = importlib.util.spec_from_file_location("psp", psp_path)
psp_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psp_module)
pSp = psp_module.pSp

# 创建 Options 配置类
class Options:
    def __init__(self):
        self.checkpoint_path = r'~/stylegan/e4e_ffhq_encode.pt'
        self.stylegan_size = 1024
        self.encoder_type = 'Encoder4Editing'
        self.start_from_latent_avg = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.stylegan_weights = r'~/stylegan/stylegan3-main/stylegan3-main/weight_files/stylegan3-t-ffhq-1024x1024.pkl'

# 实例化 Options 和 e4e 编码器
opts = Options()
e4e_encoder = pSp(opts).to(opts.device)
checkpoint = torch.load(opts.checkpoint_path, map_location=opts.device)
e4e_encoder.load_state_dict(checkpoint['state_dict'], strict=False)
e4e_encoder.eval()  # 设置为评估模式

# 图像预处理函数
def preprocess_image(image_path):
    preprocess = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    image = Image.open(image_path).convert('RGB')
    return preprocess(image).unsqueeze(0).to(opts.device)

# 加载并预处理图像
image_path = r'~/stylegan/p2.png'
input_image = preprocess_image(image_path)

# 将图像传入 e4e 编码器获取 embedding
with torch.no_grad():
    embedding = e4e_encoder(input_image)

# 加载 StyleGAN3 生成器
with open(opts.stylegan_weights, 'rb') as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(opts.device)

# 创建一个卷积层来调整潜在空间维度
conv_layer = nn.Conv2d(embedding.shape[1], 512, kernel_size=1).to(opts.device)

# 生成不同维度区间的图像
def generate_images_by_dimension_intervals(embedding, G, intensity=1.0, interval_size=20, output_dir=r"~/stylegan/output2"):
    os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在

    embedding_resized = conv_layer(embedding)
    embedding_resized = F.adaptive_avg_pool2d(embedding_resized, (1, 1)).view(1, 512)
    w = embedding_resized.unsqueeze(1).repeat(1, G.mapping.num_ws, 1)

    # 逐区间生成图像
    for start_dim in range(0, 512, interval_size):
        end_dim = min(start_dim + interval_size, 512)
        w_test = w.clone()
        w_test[:, :, start_dim:end_dim] += intensity

        # 生成图像
        img = G.synthesis(w_test, noise_mode='const')
        img = (img + 1) * 127.5
        img = img.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)
        generated_image_pil = Image.fromarray(img[0].cpu().numpy(), 'RGB')

        # 保存图像，文件名中包含维度区间和 intensity 值
        save_path = os.path.join(output_dir, f"generated_image_dim_{start_dim}_{end_dim}_intensity_{intensity}.png")
        generated_image_pil.save(save_path)
        print(f"Image saved at {save_path}")

# 设置不同的 intensity，生成不同维度区间的图像
generate_images_by_dimension_intervals(embedding, G, intensity=2.0, interval_size=20)
```

本段代码基于找到的特征控制强度生成对比图：

```python
import sys
import os
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
import importlib.util
import torch.nn.functional as F

# 设置随机种子
def set_seed(seed=56):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(3)

stylegan3_path = r"~/stylegan/stylegan3-main/stylegan3-main"
encoder4editing_path = r"~/stylegan/encoder4editing-main/encoder4editing-main"

if os.path.exists(stylegan3_path):
    sys.path.append(stylegan3_path)
if os.path.exists(encoder4editing_path):
    sys.path.append(encoder4editing_path)

# 导入 dnnlib 和 legacy
try:
    import dnnlib
    import legacy
except ImportError as e:
    print("Failed to import modules:", e)

# 手动加载 psp.py 文件
psp_path = os.path.join(encoder4editing_path, "models", "psp.py")
spec = importlib.util.spec_from_file_location("psp", psp_path)
psp_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(psp_module)
pSp = psp_module.pSp

# 创建 Options 配置类
class Options:
    def __init__(self):
        self.checkpoint_path = r'~/stylegan/e4e_ffhq_encode.pt'
        self.stylegan_size = 1024
        self.encoder_type = 'Encoder4Editing'
        self.start_from_latent_avg = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.stylegan_weights = r'~/stylegan/stylegan3-main/stylegan3-main/weight_files/stylegan3-t-ffhq-1024x1024.pkl'

# 实例化 Options 和 e4e 编码器
opts = Options()
e4e_encoder = pSp(opts).to(opts.device)
checkpoint = torch.load(opts.checkpoint_path, map_location=opts.device)
e4e_encoder.load_state_dict(checkpoint['state_dict'], strict=False)
e4e_encoder.eval()

# 图像预处理函数
def preprocess_image(image_path):
    preprocess = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    image = Image.open(image_path).convert('RGB')
    return preprocess(image).unsqueeze(0).to(opts.device)

# 加载并预处理图像
image_path = r'~/stylegan/p2.png'
input_image = preprocess_image(image_path)

# 将图像传入 e4e 编码器获取 embedding
with torch.no_grad():
    embedding = e4e_encoder(input_image)

# 加载 StyleGAN3 生成器
with open(opts.stylegan_weights, 'rb') as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(opts.device)

# 创建一个卷积层来调整潜在空间维度
conv_layer = nn.Conv2d(embedding.shape[1], 512, kernel_size=1).to(opts.device)

# 将 embedding 调整为适配 StyleGAN3 潜在空间的函数
def map_embedding_to_latent_space(embedding, G, hair_intensity=0.5, smile_intensity=0.0, age_intensity=0.0):
    # 调整 embedding 的维度为 (1, 512)
    embedding_resized = conv_layer(embedding)
    embedding_resized = F.adaptive_avg_pool2d(embedding_resized, (1, 1)).view(1, 512)

    # 将其扩展到 StyleGAN3 所需的 W+ 空间形状 (1, 16, 512)
    w = embedding_resized.unsqueeze(1).repeat(1, G.mapping.num_ws, 1)

    # 控制头发特征的层
    w[:, 4:12] += hair_intensity

    w[:, :, 200:220] += smile_intensity

    w[:, :, 250:270] += age_intensity

    # 生成图像
    img = G.synthesis(w, noise_mode='const')
    img = (img + 1) * 127.5
    img = img.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)
    return img

# 生成并保存图像
def generate_and_edit_image(G, embedding, save_path="generated_image.png", hair_intensity=0.5, smile_intensity=0.0, age_intensity=0.0):
    generated_image = map_embedding_to_latent_space(embedding, G, hair_intensity, smile_intensity, age_intensity)
    generated_image_pil = Image.fromarray(generated_image[0].cpu().numpy(), 'RGB')
    generated_image_pil.save(save_path)
    print(f"Image saved at {save_path}")

# 生成图像并设置不同的特征强度
generate_and_edit_image(G, embedding, save_path=r"~/stylegan/generated_image_hair.png", hair_intensity=9.0)
generate_and_edit_image(G, embedding, save_path=r"~/stylegan/generated_image_smile.png", smile_intensity=9.0)
generate_and_edit_image(G, embedding, save_path=r"~/stylegan/generated_image_age.png", age_intensity=1.5)
```
