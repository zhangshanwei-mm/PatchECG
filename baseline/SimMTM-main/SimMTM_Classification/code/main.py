import numpy as np
from datetime import datetime
import argparse
from utils.utils import _logger
from dataloader import data_generator,my_data
from trainer import Trainer
from tester import Tester
import os
import torch
from model import TFC, target_classifier
# add score 计算分数

import torch
import time
import numpy as np

# cal run speed
def eval_model_speed(model, classifier, device, configs, warmup=10, repeat=100):
    """
    评估 TFC + classifier 流水线的参数量和推理速度
    放在 main() 中模型加载之后调用
    
    :param model: TFC 模型
    :param classifier: target_classifier
    :param device: torch.device
    :param configs: 配置文件（用于获取输入维度）
    """
    model.eval()
    classifier.eval()

    # ========== 1. 参数量 ==========
    p_model = sum(p.numel() for p in model.parameters())
    p_model_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    p_cls = sum(p.numel() for p in classifier.parameters())
    p_cls_train = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    total = p_model + p_cls
    trainable = p_model_train + p_cls_train

    print("=" * 60)
    print("  参数量统计")
    print("=" * 60)
    print(f"  TFC (backbone):     {p_model:>12,} ({p_model/1e6:.2f}M) | 可训练: {p_model_train:,}")
    print(f"  Classifier (head):  {p_cls:>12,} ({p_cls/1e6:.2f}M) | 可训练: {p_cls_train:,}")
    print(f"  总计:               {total:>12,} ({total/1e6:.2f}M) | 可训练: {trainable:,}")

    # ========== 2. 构造输入 ==========
    # 数据维度: (batch, channels, length) 对应 dataloader 输出
    batch_size = 32
    input_channels = configs.input_channels      # e.g. 1 or 12
    input_length = configs.input_length if hasattr(configs, 'input_length') else configs.TSlength_aligned

    dummy_x = torch.randn(batch_size, input_channels, input_length).float().to(device)

    def forward_pass(x):
        h, z = model(x)
        pred = classifier(h)
        pred = torch.sigmoid(pred)
        return pred

    # ========== 3. 推理速度 ==========
    with torch.no_grad():
        # 预热
        for _ in range(warmup):
            _ = forward_pass(dummy_x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(repeat):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            _ = forward_pass(dummy_x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)

    times = np.array(times) * 1000  # ms

    print("\n" + "=" * 60)
    print(f"  推理速度 ({device}, batch={batch_size}, {repeat}次)")
    print(f"  输入维度: ({batch_size}, {input_channels}, {input_length})")
    print("=" * 60)
    print(f"  平均:   {times.mean():.2f} ms / batch")
    print(f"  中位:   {np.median(times):.2f} ms / batch")
    print(f"  最快:   {times.min():.2f} ms / batch")
    print(f"  最慢:   {times.max():.2f} ms / batch")
    print(f"  单样本: {times.mean() / batch_size:.3f} ms")
    print(f"  吞吐量: {batch_size * 1000 / times.mean():.1f} samples/s")

    if device.type == "cuda":
        mem = torch.cuda.max_memory_allocated() / 1024**2
        print(f"\n  GPU峰值显存: {mem:.1f} MB")
    print("=" * 60)

    model.train()
    classifier.train()


# Args selections
start_time = datetime.now()
parser = argparse.ArgumentParser()

home_dir = os.getcwd()
parser.add_argument('--run_description', default='run1', type=str, help='Experiment Description')
parser.add_argument('--seed', default=40, type=int, help='seed value')

parser.add_argument('--training_mode', default='pre_train', type=str, help='pre_train, fine_tune')
parser.add_argument('--pretrain_dataset', default='SleepEEG', type=str,
                    help='Dataset of choice: SleepEEG, FD_A, HAR, ECG')
parser.add_argument('--target_dataset', default='Epilepsy', type=str,
                    help='Dataset of choice: Epilepsy, FD_B, Gesture, EMG')

parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
parser.add_argument('--device', default='cuda', type=str, help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str, help='Project home directory')
parser.add_argument('--subset', action='store_true', default=False, help='use the subset of datasets')
parser.add_argument('--log_epoch', default=5, type=int, help='print loss and metrix')
parser.add_argument('--draw_similar_matrix', default=10, type=int, help='draw similarity matrix')
parser.add_argument('--pretrain_lr', default=0.0001, type=float, help='pretrain learning rate')
parser.add_argument('--lr', default=0.0001, type=float, help='learning rate')
parser.add_argument('--use_pretrain_epoch_dir', default=None, type=str,
                    help='choose the pretrain checkpoint to finetune')
parser.add_argument('--pretrain_epoch', default=10, type=int, help='pretrain epochs')
parser.add_argument('--finetune_epoch', default=300, type=int, help='finetune epochs')

parser.add_argument('--masking_ratio', default=0.5, type=float, help='masking ratio')
parser.add_argument('--positive_nums', default=3, type=int, help='positive series numbers')
parser.add_argument('--lm', default=3, type=int, help='average masked lenght')

parser.add_argument('--finetune_result_file_name', default="finetune_result.json", type=str,
                    help='finetune result json name')
parser.add_argument('--temperature', type=float, default=0.2, help='temperature')


def set_seed(seed):
    SEED = seed
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    np.random.seed(SEED)

    return seed


def main(args, configs, seed=None):
    method = 'SimMTM'
    sourcedata = args.pretrain_dataset
    targetdata = args.target_dataset
    training_mode = args.training_mode
    run_description = args.run_description

    logs_save_dir = args.logs_save_dir
    masking_ratio = args.masking_ratio
    pretrain_lr = args.pretrain_lr
    pretrain_epoch = args.pretrain_epoch
    lr = args.lr
    finetune_epoch = args.finetune_epoch
    temperature = args.temperature
    experiment_description = f"{sourcedata}_2_{targetdata}"

    os.makedirs(logs_save_dir, exist_ok=True)

    # Load datasets
    sourcedata_path = f"./dataset/{sourcedata}"  # './data/EpSilepsy'
    targetdata_path = f"./dataset/{targetdata}"



    # add ours datasets 

    subset = args.subset  # if subset= true, use a subset for debugging.
    train_dl, valid_dl, test_dl = data_generator(sourcedata_path, targetdata_path, configs, training_mode,
                                                 subset=subset)

    
    # set seed
    if seed is not None:
        seed = set_seed(seed)
    else:
        seed = set_seed(args.seed)

    # experiments_logs/SleepEEG/run1/pre_train_2023_pt_0.5_0.0001_50_ft_0.0003_100
    experiment_log_dir = os.path.join(logs_save_dir, experiment_description, run_description,
                                      training_mode + f"_{seed}_pt_{masking_ratio}_{pretrain_lr}_{pretrain_epoch}_ft_{lr}_{finetune_epoch}")
    os.makedirs(experiment_log_dir, exist_ok=True)

    # Logging
    log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log")
    logger = _logger(log_file_name)
    logger.debug("=" * 45)
    logger.debug(f'Pre-training Dataset: {sourcedata}')
    logger.debug(f'Target (fine-tuning) Dataset: {targetdata}')
    logger.debug(f'Seed: {seed}')
    logger.debug(f'Method:  {method}')
    logger.debug(f'Mode:    {training_mode}')
    logger.debug(f'Pretrain Learning rate:    {pretrain_lr}')
    logger.debug(f'Masking ratio:    {masking_ratio}')
    logger.debug(f'Pretrain Epochs:    {pretrain_epoch}')
    logger.debug(f'Finetune Learning rate:    {lr}')
    logger.debug(f'Finetune Epochs:    {finetune_epoch}')
    logger.debug(f'Temperature: {temperature}')
    logger.debug("=" * 45)

    
    
    
    # Load Model
    model = TFC(configs, args).to(device)



    params_group = [{'params': model.parameters()}]
    model_optimizer = torch.optim.Adam(params_group, lr=pretrain_lr, betas=(configs.beta1, configs.beta2),
                                       weight_decay=0)
    model_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=model_optimizer, T_max=pretrain_epoch)

    # ours test our data
    
    # our_test_0_layout = Tester(model, model_optimizer, model_scheduler, train_dl, valid_dl, test_dl, device, logger,
    #                            args, configs, experiment_log_dir, seed)
    
    
    # exit()
        # loda our test data
    # layout test data
    # 0 : 3 x 4
    # 1 : 3 x 4 + Ⅱ
    # 2 : 3 x 4 + Ⅱ + V1
    # 3 : 6 x 2 
    # 4 : 6 x 2+Ⅱ
    # 5 : 12 
    # 6 : 各种排布随机出现 -l --layout 
    # test_0_layout = my_data(configs, training_mode,subset=subset,layout=0)
    # test_1_layout = my_data(configs, training_mode,subset=subset,layout=1)
    # test_2_layout = my_data(configs, training_mode,subset=subset,layout=2)
    # test_3_layout = my_data(configs, training_mode,subset=subset,layout=3)
    # test_4_layout = my_data(configs, training_mode,subset=subset,layout=4)
    # test_random = my_data(configs, training_mode,subset=subset,layout=6)
    
    # 新增: 构建 classifier 用于评估
    classifier = target_classifier(configs).to(device)

    # 新增: 评估参数量和速度
    eval_model_speed(model, classifier, device, configs)


    # Trainer
    best_performance = Trainer(model, model_optimizer, model_scheduler, train_dl, valid_dl, test_dl, device, logger,
                               args, configs, experiment_log_dir, seed)

    print(best_performance) # 最后打印最好的测试的性能。
    
    
    # 评估我们的模型
    # print(test_dl.shape)
    
    
    
    
    return best_performance


if __name__ == '__main__':
    args, unknown = parser.parse_known_args()
    device = torch.device(args.device)
    from importlib import import_module
    from dataloader import _OUTPUT
    if args.pretrain_dataset not in {"SleepEEG", "Epilepsy"}:
        parser.error("Available configurations: SleepEEG, Epilepsy")
    Configs = import_module(f"config_files.{args.pretrain_dataset}_Configs").Config
    working_dir = _OUTPUT / "SimMTM-main/legacy"
    (working_dir / "code/chaoyang").mkdir(parents=True, exist_ok=True)
    os.chdir(working_dir)
    
    configs = Configs() # 默认的是SleepEEG_config
    
    main(args, configs)
    
    
    

