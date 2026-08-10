# 🙌 ViT model for Study! 
😉I made this ViT model to practice, based on books and internet! 
  
## 1. 🗂️ Requirements before using this project 
Follow the instructions from the below. Ask me if you get an error. 
 
### 1.1 Download the training data (Required)
Given that the training data size is 50-60GB, there is no training data in the root path. So you should follow these instructions and set the training data in this project. 
1. Download the training data from the link below. 
[Training Data Download](https://1drv.ms/u/c/7807c6017f41661f/IQCnAqfwMWq3To5ckugY0LrUASJglOTdSMuEGNceHTHaWew?e=lsZ2WB) 
1. After downloading the zip file, Unzip it to the root folder. Then, make sure the **train_data** folder is located in the root project directory. 
2. Before training model, make sure the training data path is changed to train the model. Follow the below. 
3. Open **dataset_loader.py** and change the base_Path to the directory where the **train_data** folder is located. 
 
### 1.2 Create a python virtual environment with Venv (Required)
Create a virtual environment using **venv** to install the required libraries. 
There's a **dependencies.txt** to install all required libraries. Use the terminal(bash or powershell) and install them. 
1. First, active a venv. 
    ```
    >> bash
    python -m venv .venv
    ```
2. Activate the virtual environment 
    ```
    >> bash
    source .venv/bin/activate
    ```
    it would be changed when it started
    ```
    ((.venv) ) ➜  pytorch_vit_transformer git:(master) ✗ 
    ```
3. Install the libraries using pip
    ```
    >> bash
    pip install -r dependencies.txt
    ```
### 1.3 현재 레포지토리 사용 설명

*기능 추가* 시 아래와 같이 입력합니다.
```
features/{Jira_task_id}
```
*버그로 인한* 브랜치 추가 시 아래와 같이 입력합니다.
```
bug/버그가 발생한 기능브랜치 이름 사용
```
**기타 사항**
dev: 개발 후 머징될 브랜치입니다.
release: 릴리즈 버전 배포 시 사용될 브랜치입니다.
beta: 베타 테스트 시 사용될 브랜치입니다.

**dev**는 머징만을 위해 사용합니다.
**beta**는 머징 후 테스트 할 때 태그로 버전을 붙여 빌드합니다.
**release**는 실제 라이브러리 배포시 태그로 버전을 붙여 빌드 후 각 플랫폼에 배포합니다.

### 1.2 Commit를 합니다. (Not yet)
*기능추가*
```
feat: 원하는 문구 입력
```
*기능수정*
```
chore: 원하는 문구 입력
```
*버그수정*
```
fix: 원하는 문구입력
```

## 2. 💻 Languages
- Python (3.13) 

### 2.1 IDE
VSCode with Python Extension 

### 2.2 Core dependencies
1. OpenCV For Python (CV2)
2. Pytorch
3. Numpy

## 3. 💾 How to Debug or Train the model? (Based on Mac with VSC)
- I trained my ViT model on Macbook M2 Max mps. Use **cuda** if you want to train the model on an NVIDIA GPU.
- Start to train (VSC -> execute and debug -> Open **train.py** -> Select Python Current file)
- Adjust the batch_size(**train.py**) according to your VRAM size if you get an "Out of memory" error. (Default batch_size = 100)

## 10. Developer
- Daehyeon Hong