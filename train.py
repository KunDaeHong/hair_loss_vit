import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from encoder import Encoder

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

#Model
from vit import VisionTransformer
#Custom Scalp DataLoader
from dataset_loader import BasicDataset

# **Note** If you training the model with nvidia gpu, Please set on cuda(mps -> cuda).
# device = torch.device('cuda' if torch.backends.cuda.is_available() else 'cpu') # For cuda
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu') # For Apple silicon

num_epochs = 50
num_classes = 4
num_encoder = 6
batch_size = 100 # Adjust the batch size according to your VRAM.
lr = 1e-4

train_data = BasicDataset(opt_data="Training")
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=5, pin_memory=True)

test_data = BasicDataset(opt_data="Validation")
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=True, num_workers=5, pin_memory=True)

model = VisionTransformer(num_classes=num_classes, num_encoders=num_encoder, in_channels=3)

def train_model(num_epoch: int, model: VisionTransformer):
    torch.autograd.set_detect_anomaly(True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3, 
        epochs=num_epochs,
        steps_per_epoch=len(train_loader), 
        pct_start=0.3, 
        anneal_strategy="cos",
    )

    model = model.to(device)

    for epoch in range(num_epoch):
        for i, (images, labels) in enumerate(train_loader):
            images: torch.Tensor
            labels: torch.Tensor

            images = images.to(device)
            labels = labels.to(device)
            
            outputs: tuple[torch.Tensor] = model(images)
            loss: torch.Tensor = 0

            for j in range(num_encoder):
                loss += criterion(outputs[j], labels[:, j])

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if(i+1) % 100 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print("Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}, LR: {}".format(
                    epoch+1, num_epochs, i+1, len(train_loader), loss.item(), current_lr
                ))

        if (epoch + 1) % 5 == 0:
            test_model(model)
    script_model = torch.jit.script(model)
    script_model.save("vit_model_2.pt")
    # torch.save(model.state_dict(), './vit_model_2.pt') 용량을 줄이기 위해서 사용했음.(가중치만 들어있음)

def test_model(model: nn.Module):
    model = model.to(device)
    model.eval()

    acc = 0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in test_loader:
            images: torch.Tensor
            labels: torch.Tensor

            images = images.to(device)
            labels = labels.to(device)

            outputs: tuple[torch.Tensor] = model(images)

            for j in range(6):
                preds = outputs[j].argmax(dim=1) # batch size, class

                total_correct += (preds == labels[:, j]).sum().item()
                total_samples += labels.size(0)
            
        acc = total_correct / total_samples
        print("Validation Acc:{:.4f}, correct: {} ".format(acc, total_correct))

def show_test_model(model: nn.Module):
    model.eval()
    model = model.to(device)

    illness_names = {0: "미세각질", 1: "피지과다", 2: "모낭홍반", 3: "모낭농포", 4: "비듬", 5: "탈모"}
    illness_level = {0: "양호", 1: "경증", 2: "중증도", 3: "중증"}

    with torch.no_grad():
        for images, labels in test_loader:
            images: torch.Tensor = images[:48]
            labels: torch.Tensor = labels[:48]

            images = images.to(device)
            labels = labels.to(device)

            images_np = images.cpu().numpy()
            labels_np = labels.cpu().numpy()

            #각각의 증상에 같은 48개의 이미지를 넣고 중중도 확인 Tensor
            outputs: tuple[torch.Tensor] = model(images)
            all_preds = np.empty((0, 48))

            plt.rc('font', family='AppleGothic')
            plt.rcParams['axes.unicode_minus'] = False
            fig, axes = plt.subplots(3, 16, figsize=(10, 10))
            axes: np.ndarray = axes
            
            #증상순서 -> 각질, 피지, 홍반, 농포, 비듬, 탈모
            for i in range(6): #증상별
                preds = [outputs[i].argmax(dim=1).cpu().numpy()]
                all_preds = np.append(all_preds, preds, axis=0)

            for i in range(3):
                for j in range(16): #이미지 번호
                    imgIdx = i * 16 + j
                    ax: Axes = axes[i][j]
                    img = images_np[imgIdx]

                    if img.shape[0] == 3 :
                        img = np.transpose(img, (1, 2, 0)) #CHW를 HWC 형식으로 바꿈 (OpenCV 형식).

                    current_pred_levels = [all_preds[k][imgIdx] for k in range(6)]
                    pred_result_texts = [f"{name}: {int(level)}" for name, level in zip(illness_names.values(), current_pred_levels)]
                    pred_real = [f"{name}: {int(level)}" for name, level in zip(illness_names.values(), labels_np[imgIdx])]
                    
                    ax.imshow(img)
                    ax.set_title(
                        f"[Predict Result]\n{"\n".join(pred_result_texts)}\n[Real]\n{"\n".join(pred_real)}",
                        fontdict={
                            'fontsize': 8,
                        }
                    )
                    ax.axis('off')
            plt.tight_layout()
            plt.show()


if __name__ == '__main__':
    train_model(num_epochs, model) # Only For train
    #model.load_state_dict(torch.load("./vit_model_2.pt")) #Load model
    #show_test_model(model) #Test model

