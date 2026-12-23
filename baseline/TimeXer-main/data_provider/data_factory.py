from data_provider.data_loader import my_dataLoader
from data_provider.uea import collate_fn
from torch.utils.data import DataLoader
import torch
import numpy as np
from new_utils import *
import h5py
from new_utils import _ARCHIVE, _PTBXL, _paths
data_dict = {"ptb": my_dataLoader}

def encode_labels(data, label_to_index):
# 初始化零矩阵，形状为[数据长度, 标签数量]
    target = torch.zeros((len(data), len(label_to_index)), dtype=torch.float32)
    
    # 填充矩阵
    for i, items in enumerate(data):
        for item in items:
            if item in label_to_index:
                target[i, label_to_index[item]] = 1
    
    return target

def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    if args.task_name == 'my_classificaion': # add ours dataset
        drop_last = False
        print(flag)
        database_path = str(_PTBXL) + "/"
        # df = pd.read_csv(database_path)
        sampling_rate = 100
        # load and convert annotation data
        Y = pd.read_csv(database_path+'ptbxl_database.csv', index_col='ecg_id')
        Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))
        
        # Load raw signal data
        X = load_raw_data(Y, sampling_rate, database_path)
        
        # Load scp_statements.csv for diagnostic aggregation
        agg_df = pd.read_csv(database_path+'scp_statements.csv', index_col=0)
        agg_df = agg_df[agg_df.diagnostic == 1]
        
        Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic)

        labels_dic = ['NORM','LAFB/LPFB','IRBBB','ILBBB','CLBBB','CRBBB','_AVB','IVCD','WPW','LVH','RVH',
                    'LAO/LAE','RAO/RAE','SEHYP','AMI','IMI','LMI','PMI','ISCA','ISCI','ISC_','STTC',
                    'NST_']
        label_to_index = {label: idx for idx, label in enumerate(labels_dic)}
        print("Label to index mapping:")
        print(label_to_index)
        
        
        layout = 5
        fold = 5
        
        
        # 5折交叉验证
        test_fold = (2*fold)
        vaild_fold = (2*fold)-1
        
        
        if flag == "TRAIN":

            # Train
            X_train = X[np.where((Y.strat_fold != test_fold) & (Y.strat_fold != vaild_fold))]
            y_train = Y[((Y.strat_fold != test_fold)& (Y.strat_fold != vaild_fold))].diagnostic_superclass
            
            train_delete_data = list()
            train_delete_label = list()
            
            # 删除train没有label的样本
            num_train = 0 
            for i ,j in zip(y_train,X_train):
                temp_data = j
                temp_label = i
                if not temp_label:
                    num_train=num_train+1
                    continue
                train_delete_data.append(temp_data)
                train_delete_label.append(temp_label)
            print("删除train中缺失label的数量:"+str(num_train))
            
            # my data augmentation
            xtrain = np.array(train_delete_data) # 使用删除后的数据
            xtrain = np.moveaxis(xtrain, 1, 2)
            print("xtrain shape:"+str(xtrain.shape))
            
            input_label = encode_labels(train_delete_label, label_to_index)
            # 输入是一个numpy
            input_data =  np.array(train_delete_data)
            
            
        elif flag == "VAL":
            X_vaild = X[np.where(Y.strat_fold == vaild_fold)]
            y_vaild = Y[Y.strat_fold == vaild_fold].diagnostic_superclass
            val_delete_data = list()
            val_delete_label = list()
            num_val = 0
            for i ,j in zip(X_vaild,y_vaild):
                temp_data = i
                temp_label = j
                if not temp_label:
                    num_val=num_val+1
                    continue
                val_delete_data.append(temp_data)
                val_delete_label.append(temp_label)
            print("删除val中缺失label的数量:"+str(num_val))
            vaild_label = encode_labels(val_delete_label, label_to_index)
            
            # ==== 添加random 排布
            val_list = np.random.choice([0, 1, 2, 3, 4, 5], size=len(val_delete_data))
            temp_val_data = list()
            for i in range(len(val_delete_data)):
                temp_layout_data = gen_true_ecg_layout(val_delete_data[i],length = 1000,layout = val_list[i])
                temp_val_data.append(temp_layout_data)
            # =====

            
            
            input_data = np.array(temp_val_data) # val_delete_data
            input_label = vaild_label
    
        elif flag == "TEST":    
            # X_test = X[np.where(Y.strat_fold == test_fold)]
            # y_test = Y[Y.strat_fold == test_fold].diagnostic_superclass
            # test_delete_data = list()
            # test_delete_label = list()
            
            # num_test = 0
            # for i,j in zip(X_test,y_test):
            #     temp_data = i
            #     temp_label = j

            #     if not temp_label:
            #         num_test = num_test+1
            #         continue
            #     test_delete_data.append(temp_data)
            #     test_delete_label.append(temp_label)
            # print("删除test中缺失label的数量:"+str(num_test))
            # test_label = encode_labels(test_delete_label, label_to_index)
            # 0 : 3 x 4
            # 1 : 3 x 4 + Ⅱ
            # 2 : 3 x 4 + Ⅱ + V1
            # 3 : 2 x 6 
            # 4 : 2 x 6+Ⅱ
            # 5 : 12 
            
            # ==== 1、add random layout

            # test_list = np.random.choice([0, 1, 2, 3, 4, 5], size=len(test_delete_data))
            # temp_test_data = list()
            # for i in range(len(test_delete_data)):
            #     temp_layout_data = gen_true_ecg_layout(test_delete_data[i],length=1000,layout = test_list[i])
            #     temp_test_data.append(temp_layout_data)
                
            # temp_test_data = list()
            # if layout != 6:
            #     for i in range(len(test_delete_data)):
            #         temp_layout_data = gen_true_ecg_layout(test_delete_data[i],length=1000,layout = layout)
            #         temp_test_data.append(temp_layout_data)
            
            # if layout == 6:
            #     test_list = np.random.choice([0, 1, 2, 3, 4, 5], size=len(test_delete_data))
            #     for i in range(len(test_delete_data)):
            #         temp_layout_data = gen_true_ecg_layout(test_delete_data[i],length=1000,layout = test_list[i])
            #         temp_test_data.append(temp_layout_data)
            # xtest = np.array(temp_test_data)
            # ==== 1、add random layout
            
            
            # ======================================
            # 2、====add signal from pic
            #     bbbb = f['signals'][:]
            #     aaaa = f['labels'][:]
                
            # 2、====add signal from pic    
            # ======================================
            
            
            # ======================================
            # 3、ours old gen data and ours digitization
            #     temp_test_data = f['signals'][:]
            #     test_label = f['labels'][:]
                
            # xtest = np.array(temp_test_data)
            # xtest = np.moveaxis(xtest, 1, 2)
            # 3、ours old gen data and ours digitization
            # ======================================



            # =======================================
            with h5py.File(_ARCHIVE / "ours/data/10fold_c4_f0.h5", 'r') as f:
                temp_test_data = f['signals'][:]
                test_label_aa = f['labels'][:]
            knn_xtest = np.array(temp_test_data)
            
            # 标准化
            for i in range(len(knn_xtest)):
                tmp_data = knn_xtest[i]
                tmp_std = np.nanstd(tmp_data)
                tmp_mean = np.nanmean(tmp_data)
                knn_xtest[i] = (tmp_data - tmp_mean) / tmp_std
                
            knn_xtest = np.nan_to_num(knn_xtest, nan=0.0)
            knn_xtest = np.moveaxis(knn_xtest, 1, 2)
            test_label = torch.from_numpy(test_label_aa) 
            # =======================================



            
            # ======================================
            # 4、ours new gen data and ours digitization
            
            
            # 4、ours new gen data and ours digitization
            # ======================================
            




            # ======================================
            # 5、朝阳 AF 400

            with h5py.File(_paths.CHAOYANG / "chaoyan_AF_6x2.h5", 'r') as f:
                data1 = f['data'][:]
                label1 = f['labels'][:]
                numbers1 = f['numbers'][:]
            # read 12x1 AF 100 张
            with h5py.File(_paths.CHAOYANG / "chaoyan_AF_12x1.h5", 'r') as f:
                data2 = f['data'][:]
                label2 = f['labels'][:]
                numbers2 = f['numbers'][:]
            # read NAF 200 张
            with h5py.File(_paths.CHAOYANG / "chaoyan_NAF.h5", 'r') as f:
                data3 = f['data'][:]
                label3 = f['labels'][:]
                numbers3 = f['numbers'][:]

            test_label1 = torch.from_numpy(label1)
            test_label2 = torch.from_numpy(label2)
            test_label3 = torch.from_numpy(label3)

            print(test_label1.shape) # [100,23]
            print(test_label2.shape) # [100,23]
            print(test_label3.shape) # [200,23]

            data1 = np.moveaxis(data1, 1, 2)
            data2 = np.moveaxis(data2, 1, 2)
            data3 = np.moveaxis(data3, 1, 2)

            knn_xtest = np.concatenate((data1, data2, data3), axis=0) # [400,1000,12]
            test_label = torch.cat([test_label1, test_label2, test_label3], axis=0) # [400,23]

            # print(all_data.shape) # [400,1000,12]
            # print(all_label.shape) # [400,23]
            for i in range(len(knn_xtest)): # 标准化
                tmp_data = knn_xtest[i]
                tmp_std = np.nanstd(tmp_data)
                tmp_mean = np.nanmean(tmp_data)
                knn_xtest[i] = (tmp_data - tmp_mean) / tmp_std
                
            # knn_xtest = np.nan_to_num(knn_xtest, nan=0.0)
            knn_xtest = np.moveaxis(knn_xtest, 1, 2)

            # 5、朝阳 AF 400
            # ======================================



            # xtest = np.moveaxis(xtest, 1, 2)
            input_data = knn_xtest # test_delete_data
            input_label = test_label # test_label 
            
                
        data_set = Data(
            data = input_data,
            label = input_label,
            root_path=args.root_path,
            args=args,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(
                x, max_len=args.seq_len
            ),  
        )
        return data_set, data_loader
