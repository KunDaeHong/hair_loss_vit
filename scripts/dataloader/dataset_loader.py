#Data Loader Libraries
import os
import json
from os import listdir
from typing import Sequence
import multiprocessing as mp
from multiprocessing import Pool as pl
from scripts.dataloader.file_path_loader import FilePathLoader

#Neural Engine Libraries
import torch
import numpy as np
import torch.utils.data as data

#Image
import cv2 as cv

class BasicDataset(data.Dataset):
    def __init__(self, opt_data: str):
        super(BasicDataset, self).__init__()

        """
            opt_data: 'Training', 'Validation'

        """
        basePath = f"/Volumes/Daeheyons/ProgramProjects/Study/Python/pytorch_cv_yolo/train_data/korean_scalp_data/data/{opt_data}"

        labelBase = os.path.join(basePath, "label_data")
        originBase = os.path.join(basePath, "origin_data")
        self.csvList = []
        self.fileList = []
        
        #y (train_data: label)
        self.csvList = FilePathLoader.file_load_pool(filePath=labelBase)

        #x (train_data: feature)
        fileList: list[str] = [] #For Debug
        notExistFileList: list[str] = []        

        for filePath in self.csvList:
            path = filePath.replace(labelBase, originBase).replace(".json", ".jpg")

            if(os.path.isfile(path)): fileList.append(path)
            else: notExistFileList.append(path)

        self.fileList = fileList

    def __getitem__(self, index):
        img: cv.Mat = cv.imread(self.fileList[index])
        #img = cv.cvtColor(img, cv.COLOR_BGR2GRAY) // GrayScale 전용
        #CLAHE 적용 부분
        clahe: cv.CLAHE = cv.createCLAHE(2.0, (5, 5))
        img = cv.cvtColor(img, cv.COLOR_BGR2YUV)

        img_yuv_chs: list[cv.Mat] = list(cv.split(img))
        img_y_ch = clahe.apply(img_yuv_chs[0])
        img_yuv_chs[0] = img_y_ch

        cv.merge(img_yuv_chs, img)
        after_clahe_img: cv.Mat = cv.cvtColor(img,  cv.COLOR_YUV2BGR)
        resizeImg = cv.resize(after_clahe_img, (128, 128))

        self.xData = torch.from_numpy(resizeImg).float()
        self.xData = self.xData.permute(2, 0, 1) / 255 # RGB용 OpenCV는 기본적으로 HWC순 이나 pytorch는 CHW로 읽음(차원 순서 변경)
        #self.xData = self.xData.unsqueeze(0) / 255
        with open(self.csvList[index], 'r') as f:
            labelJson = json.load(f)
        
        values = [
            int(labelJson["value_1"]),
            int(labelJson["value_2"]),
            int(labelJson["value_3"]),
            int(labelJson["value_4"]),
            int(labelJson["value_5"]),
            int(labelJson["value_6"]),
        ]
        self.yData = torch.tensor(values).long()

        return self.xData, self.yData
    
    def __len__(self):
        return len(self.csvList)
