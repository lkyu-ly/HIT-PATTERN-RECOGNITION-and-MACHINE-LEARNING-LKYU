# 模式识别与机器学习实验六：LoRA 微调

<center> <div style='height:2mm;'> </div> <div style="font-family:华文楷体;font-size:14pt;"> 韩律元，2022111817 </div> </center>

## 实验内容

1. 用 LoRA 对 stable-diffusion 模型进行微调，可以自行选择特定领域的数据集。例如：https://huggingface.co/datasets/reach-vb/pokemon-blip-captions
2. 预训练的 stable-diffusion 权重可以在 huggingface 上自行下载。例如https://huggingface.co/benjamin-paine/stable-diffusion-v1-5/tree/main
3. 比较 LoRA 微调前后模型在微调数据 prompt 上和其他 prompt 上的效果，以及重新训练整个模型和只 LoRA 微调的模型参数量和训练时间（可以少量数据训练即可）。
4. 尝试其他微调方法，与 LoRA 进行比较，例如 DreamBooth。
5. 报告描述实现过程。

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

LoRA（Low-Rank Adaptation）微调的原理是在原版模型的某一层（通常为最后几层）添加一个额外的参数矩阵 $\Delta W$，并利用矩阵分解技术将其分解为两个秩较低的矩阵 $A$ 和 $B$，即 $\Delta W = A B$。在微调过程中，仅对这两个低秩矩阵 $A$ 和 $B$ 进行更新，而保持原版模型的参数不变。这种方法通过减少训练参数和计算成本，显著提高了微调效率，同时仍然能够捕捉足够的信息来适应新任务，保持模型性能。LoRA 特别适用于大规模预训练模型的适配任务，能够在保持模型原有能力的同时，快速高效地适应新任务或领域。

<img src="images/image.png" alt="alt text" style="zoom: 50%;" />

## 实验步骤

1. 使用[Using LoRA for Efficient Stable Diffusion Fine-Tuning (huggingface.co)](https://huggingface.co/blog/lora)的微调代码

2. 下载并装载基础模型 stable-diffusion-v1.4

```python
odel_base = "benjamin-paine/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(model_base, torch_dtype=torch.float16)
```

| 原图                                                         | 修改后                                                       |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| <img src="images/image-2.png" alt="alt text" style="zoom: 50%;" /><br>在微调 prompt 上 | <img src="images/image-1.png" alt="alt text" style="zoom: 25%;" /> |
| <img src="images/image-3.png" alt="alt text" style="zoom:50%;" /><br>不在微调 prompt 上 | <img src="images/image-4.png" alt="alt text" style="zoom:25%;" /> |

## 效果对比

相比于重新训练整个模型，LoRA 在占用内存和训练时间方面具有显著优势。由于 LoRA 仅对模型中的低秩矩阵 $A$ 和 $B$ 进行更新，而不是调整整个模型的参数，因此它大大减少了训练过程中需要存储和计算的参数量。这种高效的设计使得 LoRA 在资源有限的环境中也能轻松应用，尤其是在处理大规模预训练模型时，能够显著降低硬件需求和训练成本。此外，LoRA 通过保留原版模型的大部分参数权重，避免了重新训练可能导致的资源浪费，同时确保了模型在微调后仍能保持其原有的性能和泛化能力。这种灵活性使得 LoRA 成为适配新任务或领域的理想选择，既高效又经济。
