"""Read PTB-XL on demand and generate the original masks."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=8)
def _statements(root):
    import pandas as pd

    frame = pd.read_csv(Path(root) / "scp_statements.csv", index_col=0)
    return frame[frame.diagnostic == 1]


def load_raw_data(df, sampling_rate, path):
    import wfdb

    if sampling_rate == 100:
        data = [wfdb.rdsamp(path+f) for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(path+f) for f in df.filename_hr]
    data = np.array([signal for signal, meta in data])
    return data


def aggregate_diagnostic(y_dic, ptbxl_dir=None):
    root = ptbxl_dir or os.environ.get("PATCHECG_PTBXL")
    if root is None:
        raise ValueError("Pass ptbxl_dir or set PATCHECG_PTBXL")
    agg_df = _statements(str(root))
    tmp = []
    for key in y_dic.keys():
        if key in agg_df.index:
            tmp.append(agg_df.loc[key].diagnostic_subclass)
    return list(set(tmp))


def add_mask(data):
    """
        input : 12,1000
        return : 12,1000
    """
    
    length = 1000
    random_integers = np.random.randint(0, 9, size=12) # ex1 :11,ex4 :9
    rato_raw = random_integers*length/10 # 12个长度，有可能出现0的情况
    rato = rato_raw.astype(int)
    # print(rato)
    # [0,200,300,....,1000]
    start = [] # 随机起点这个是
    for i in range(12):
        if rato[i]==1000: # 全部缺失，从头开始，没问题
            start.append(0)
            continue
        start.append(np.random.randint(0, length-rato[i]))
    # print(start) # [0,....900任意]的start
    
    
    # 添加噪声
    for i in range(12):
        if rato[i]==0:# 表示不添加缺失直接跳过
            continue
        # 进行缺失
        data[i,start[i]:start[i]+rato[i]] = np.nan
    
    return data


def gen_true_ecg_layout(row_data,length = 1000,layout = 5):
    """
        row_data : 输入维度为[length,12]
        len : 输入的长度
        layout : 表示排布的方式
            0 : 3 x 4
            1 : 3 x 4 + Ⅱ
            2 : 3 x 4 + Ⅱ + V1
            3 : 6 x 2 
            4 : 6 x 2+Ⅱ
            5 : 12 
        return :
            [length,12] ndarray
    """
    
    
    data = np.array(row_data)
    
    if layout == 0:
        # 处理 3 x 4 的情况
        temp = length//4
        data[temp:length,0] = np.nan
        data[temp:length,1] = np.nan
        data[temp:length,2] = np.nan
        
        data[0:temp,3] = np.nan
        data[2*temp:length,3] = np.nan
        data[0:temp,4] = np.nan
        data[2*temp:length,4] = np.nan
        data[0:temp,5] = np.nan
        data[2*temp:length,5] = np.nan

        data[0:2*temp,6] = np.nan
        data[3*temp:length,6] = np.nan
        data[0:2*temp,7] = np.nan
        data[3*temp:length,7] = np.nan
        data[0:2*temp,8] = np.nan
        data[3*temp:length,8] = np.nan        

        data[0:3*temp,9] = np.nan
        data[0:3*temp,10] = np.nan
        data[0:3*temp,11] = np.nan
        return data
    
    elif layout == 1:
        # 处理 3 x 4 + Ⅱ 的情况
        temp = length//4
        data[temp:length,0] = np.nan
        # data[temp:length,1] = np.nan
        data[temp:length,2] = np.nan
        
        data[0:temp,3] = np.nan
        data[2*temp:length,3] = np.nan
        data[0:temp,4] = np.nan
        data[2*temp:length,4] = np.nan
        data[0:temp,5] = np.nan
        data[2*temp:length,5] = np.nan

        data[0:2*temp,6] = np.nan
        data[3*temp:length,6] = np.nan
        data[0:2*temp,7] = np.nan
        data[3*temp:length,7] = np.nan
        data[0:2*temp,8] = np.nan
        data[3*temp:length,8] = np.nan        

        data[0:3*temp,9] = np.nan
        data[0:3*temp,10] = np.nan
        data[0:3*temp,11] = np.nan
        return data
    elif layout == 2:
        # 处理 3 x 4 + Ⅱ + V1 的情况
        temp = length//4
        data[temp:length,0] = np.nan
        # data[temp:length,1] = np.nan
        data[temp:length,2] = np.nan
        
        data[0:temp,3] = np.nan
        data[2*temp:length,3] = np.nan
        data[0:temp,4] = np.nan
        data[2*temp:length,4] = np.nan
        data[0:temp,5] = np.nan
        data[2*temp:length,5] = np.nan

        # data[0:2*temp,6] = np.nan
        # data[3*temp:length,6] = np.nan
        data[0:2*temp,7] = np.nan
        data[3*temp:length,7] = np.nan
        data[0:2*temp,8] = np.nan
        data[3*temp:length,8] = np.nan        

        data[0:3*temp,9] = np.nan
        data[0:3*temp,10] = np.nan
        data[0:3*temp,11] = np.nan
        return data
    
    elif layout == 3:
        # 处理 6 x 2 的情况
        temp = length//2 # 
        data[temp:length,0] = np.nan
        data[temp:length,1] = np.nan
        data[temp:length,2] = np.nan
        data[temp:length,3] = np.nan
        data[temp:length,4] = np.nan
        data[temp:length,5] = np.nan
        
        data[0:temp,6] = np.nan
        data[0:temp,7] = np.nan
        data[0:temp,8] = np.nan
        data[0:temp,9] = np.nan
        data[0:temp,10] = np.nan
        data[0:temp,11] = np.nan
        return data
    
    elif layout == 4:
        # 处理 6 x 2 + Ⅱ 的情况
        temp = length//2 # 
        data[temp:length,0] = np.nan
        # data[temp:length,1] = np.nan
        data[temp:length,2] = np.nan
        data[temp:length,3] = np.nan
        data[temp:length,4] = np.nan
        data[temp:length,5] = np.nan
        
        data[0:temp,6] = np.nan
        data[0:temp,7] = np.nan
        data[0:temp,8] = np.nan
        data[0:temp,9] = np.nan
        data[0:temp,10] = np.nan
        data[0:temp,11] = np.nan
        return data
    elif layout == 5:
        return data
    else:
        raise ValueError("Invalid layout value")
