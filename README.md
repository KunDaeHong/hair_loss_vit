# 🙌 공부를 위한 VIT모델입니다.
😉공부를 위해 책과 인터넷에서 Transformer모델과 VIT모델을 공부하면서 만들었습니다.
  
## 1. 🗂️ 프로젝트 사용 전 필수 요소
레포지토리가 아직 존재하지 않습니다. 제 Github에 올릴 예정이나 아래 형식을 지켜 올릴 예정입니다.

### 1.1 학습데이터를 미리 다운로드 (필수)
학습데이터가 50~60GB가 되는 관계로 폴더엔 **train_data_url.rtf** 파일만 존재합니다. 이 파일안에 데이터 다운로드 링크가 있습니다.
1. 아래 링크를 통해 다운로드 해주십시오.
[학습데이터 다운로드](https://aihub.or.kr/aihubdata/data/view.do?pageIndex=1&currMenu=115&topMenu=100&srchOptnCnd=OPTNCND001&searchKeyword=%EB%91%90%ED%94%BC&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&srchDataRealmCode=REALM006&srchDataRealmCode=REALM006&aihubDataSe=data&dataSetSn=216)
2. 다운로드 후 1번째 data 폴더만 폴더 그래로 **korean_scalp_data**폴더에 넣어주십시오.
3. 그 후 포함된 **datahub_extractor.sh**를 터미널(Mac입니다.)에서 실행 시키면 자동으로 모든 학습파일들의 압축을 해제합니다.
4. **dataset_loader.py**을 열고 base_Path의 경로를 **train_data**폴더가 존재하는 경로로 수정해주십시오.
5. **3번 디버깅 방법**을 읽어보시고 디버깅을 진행해주십시오.

### 1.2 Python 가상환경을 Venv로 구축합니다.
**venv**를 이용하여 가상 환경을 구축하고 프로젝트에만 라이브러리가 설치되도록 합니다.
현재 이 프로젝트엔 **dependencies.txt**가 존재합니다. 터미널을 이용해 라이브러리를 설치하도록 합니다.
1. 우선 venv를 아래 명령어를 이용해 추가합니다.
    ```
    >> bash
    python -m venv .venv
    ```
2. 이제 추가된 venv를 통해 가상환경을 추가합니다.
    ```
    >> bash
    source .venv/bin/activate
    ```
    추가가 완료되었다면 아래와 같이 터미널이 바뀌게 됩니다. (zsh에 oh-my-zsh 설치 환경)
    ```
    ((.venv) ) ➜  pytorch_vit_transformer git:(master) ✗ 
    ```
3. pip를 통해 필요한 라이브러리를 설치합니다.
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

## 2. 💻 프로젝트 언어
- 언어는 Python (3.13)
- 빌드는 train.py를 참고해주십시오.

### 2.1 사용 IDE
VSCode에 Python 확장팩을 설치하여 사용합니다.

### 2.2 주요 라이브러리
1. OpenCV For Python (프로젝트 내에 이미 포함됨)
2. Pytorch
3. Numpy

## 3. 💾 디버깅 방법 (VSC, Mac 기준)
현재 OpenCV는 이 프로젝트에 포함되어 있습니다.
train_data는 50~60GB인 이유로 이 프로젝트에 포함되어 있지 않습니다. 1번의 **프로젝트 사용 전 필수 요소**를 참고해주십시오.

- Macbook Pro M2 Max Vscode 환경에서 디버깅 하였으며 Cuda사용 시 device 형식을 MPS(Apple Silicon)에서 CUDA로 변경해야 합니다.
- 디버깅은 VScode에서 원하는 파일을 창으로 열고 왼쪽 네비바의 실행 및 디버그에서 **"Python Current File Debugger"**를 선택합니다.

## 10. 👩‍💻개발 인원
- 홍대현