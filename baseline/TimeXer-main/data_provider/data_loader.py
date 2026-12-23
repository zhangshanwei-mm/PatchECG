import torch
from torch.utils.data import Dataset


class my_dataLoader(Dataset):
    def __init__(self, data,label,args, root_path, flag=None):
        self.data = data
        self.label = label
        print("my_dataloader shape :",data.shape)
        
    def __getitem__(self, index):
        
        return (torch.tensor(self.data[index], dtype=torch.float), torch.tensor(self.label[index], dtype=torch.float))

    def __len__(self):
        return len(self.data)
