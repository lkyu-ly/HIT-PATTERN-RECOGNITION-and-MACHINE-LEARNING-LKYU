import torch

model = torch.load("models/AlexNet.pth")
torch.save(model.state_dict(), "models/AlexNet_state_dict.pth")

model = torch.load("models/ResNet18.pth")
torch.save(model.state_dict(), "models/ResNet18_state_dict.pth")
