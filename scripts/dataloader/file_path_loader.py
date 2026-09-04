import os
import glob
from os import listdir
# from multiprocessing import Pool as pl
from concurrent.futures import ThreadPoolExecutor as tpl

def file_load(mainPath: str) -> list[str]:
    data_path_type = os.path.join(mainPath, "*", "*", "*.json")
    data_path = glob.glob(data_path_type)
    return data_path

class FilePathLoader:
    def file_load_pool(filePath: str) -> list[str]: 
        dirList = [os.path.join(filePath, fileName) for fileName in listdir(filePath) if os.path.isdir(os.path.join(filePath, fileName))] #list comprehension
        
        with tpl(len(dirList)) as p:
            results = list(p.map(file_load, dirList))
        # with pl(len(dir_list)) as p:
        #     results = p.map(file_load, dir_list)
        dataPath = [path for subPath in results for path in subPath] #flatten
        return dataPath