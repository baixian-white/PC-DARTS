import os
import sys
import time
import glob
import numpy as np
import torch
import utils
import logging
import argparse
import torch.nn as nn
import torch.utils
import torch.nn.functional as F
import torchvision.datasets as dset
import torch.backends.cudnn as cudnn

from torch.autograd import Variable
from model_search import Network  # 搜索空间的网络定义（包含架构参数 alpha）
from architect import Architect   # 架构更新的包装类（负责计算 alpha 的梯度）

# ================= 配置参数定义 =================
parser = argparse.ArgumentParser("cifar")
parser.add_argument('--data', type=str, default='../data', help='数据集存放路径')
parser.add_argument('--set', type=str, default='cifar10', help='数据集名称 (cifar10 或 cifar100)')
parser.add_argument('--batch_size', type=int, default=256, help='批大小')
parser.add_argument('--learning_rate', type=float, default=0.1, help='初始学习率 (用于网络权重)')
parser.add_argument('--learning_rate_min', type=float, default=0.001, help='最小学习率 (余弦退火终点)')
parser.add_argument('--momentum', type=float, default=0.9, help='动量')
parser.add_argument('--weight_decay', type=float, default=3e-4, help='权重衰减')
parser.add_argument('--report_freq', type=float, default=50, help='日志打印频率')
parser.add_argument('--gpu', type=int, default=0, help='使用的 GPU ID')
parser.add_argument('--epochs', type=int, default=50, help='总训练轮数')
parser.add_argument('--init_channels', type=int, default=16, help='初始通道数')
parser.add_argument('--layers', type=int, default=8, help='网络总层数')
parser.add_argument('--model_path', type=str, default='saved_models', help='模型保存路径')
parser.add_argument('--cutout', action='store_true', default=False, help='是否使用 Cutout 数据增强')
parser.add_argument('--cutout_length', type=int, default=16, help='Cutout 的长度')
parser.add_argument('--drop_path_prob', type=float, default=0.3, help='Drop path 正则化概率')
parser.add_argument('--save', type=str, default='EXP', help='实验名称')
parser.add_argument('--seed', type=int, default=2, help='随机种子')
parser.add_argument('--grad_clip', type=float, default=5, help='梯度裁剪阈值')
parser.add_argument('--train_portion', type=float, default=0.5, help='训练集用于更新权重的比例 (剩余部分用于更新架构)')
parser.add_argument('--unrolled', action='store_true', default=False, help='是否使用一步展开 (二阶近似) 来更新架构')
parser.add_argument('--arch_learning_rate', type=float, default=6e-4, help='架构参数的学习率')
parser.add_argument('--arch_weight_decay', type=float, default=1e-3, help='架构参数的权重衰减')
args = parser.parse_args()

# 创建实验目录，格式为 search-实验名-时间戳
args.save = 'search-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
utils.create_exp_dir(args.save, scripts_to_save=glob.glob('*.py')) # 备份当前目录下的 py 文件

# ================= 日志系统配置 =================
log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
    format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
fh.setFormatter(logging.Formatter(log_format))
logging.getLogger().addHandler(fh)

# 确定类别数量
CIFAR_CLASSES = 10
if args.set=='cifar100':
    CIFAR_CLASSES = 100

def main():
  # 检查 GPU
  if not torch.cuda.is_available():
    logging.info('no gpu device available')
    sys.exit(1)

  # ================= 随机种子与设备设置 =================
  np.random.seed(args.seed)
  torch.cuda.set_device(args.gpu)
  cudnn.benchmark = True # 开启 cudnn 自动寻找最优算法，加速训练
  torch.manual_seed(args.seed)
  cudnn.enabled=True
  torch.cuda.manual_seed(args.seed)
  logging.info('gpu device = %d' % args.gpu)
  logging.info("args = %s", args)

  # ================= 模型初始化 =================
  criterion = nn.CrossEntropyLoss()
  criterion = criterion.cuda()
  # 初始化搜索网络 (包含架构参数 alphas 和网络权重 weights)
  model = Network(args.init_channels, CIFAR_CLASSES, args.layers, criterion)
  model = model.cuda()
  logging.info("param size = %fMB", utils.count_parameters_in_MB(model))

  # 优化器：这里只用于更新网络权重 (weights)，不包含架构参数
  optimizer = torch.optim.SGD(
      model.parameters(),
      args.learning_rate,
      momentum=args.momentum,
      weight_decay=args.weight_decay)

  # ================= 数据加载与切分 =================
  train_transform, valid_transform = utils._data_transforms_cifar10(args)
  if args.set=='cifar100':
      train_data = dset.CIFAR100(root=args.data, train=True, download=True, transform=train_transform)
  else:
      train_data = dset.CIFAR10(root=args.data, train=True, download=True, transform=train_transform)

  num_train = len(train_data)
  indices = list(range(num_train))
  # 根据 train_portion 切分数据集
  split = int(np.floor(args.train_portion * num_train))

  # train_queue: 用于更新网络权重 (weights)
  train_queue = torch.utils.data.DataLoader(
      train_data, batch_size=args.batch_size,
      sampler=torch.utils.data.sampler.SubsetRandomSampler(indices[:split]),
      pin_memory=True, num_workers=2)

  # valid_queue: 用于更新架构参数 (alphas)，即 NAS 中的验证集
  valid_queue = torch.utils.data.DataLoader(
      train_data, batch_size=args.batch_size,
      sampler=torch.utils.data.sampler.SubsetRandomSampler(indices[split:num_train]),#数据划分
      pin_memory=True, num_workers=2) #是一个“加速开关”，专门用来提升数据从 CPU（内存）传输到 GPU（显存）的速度。num_workers=2 表示使用两个子进程来加载数据，从而加快数据读取速度。

  # 学习率调度器 (Cosine Annealing)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, float(args.epochs), eta_min=args.learning_rate_min)

  # 初始化 Architect，用于处理架构参数的更新逻辑
  architect = Architect(model, args)

  # ================= 主循环 =================
  for epoch in range(args.epochs):
    scheduler.step()
    lr = scheduler.get_lr()[0]
    logging.info('epoch %d lr %e', epoch, lr)

    # 获取当前最优的架构基因型 (Genotype) 并记录
    genotype = model.genotype()
    logging.info('genotype = %s', genotype)

    # 打印架构参数的 Softmax 值 (观察操作算子的概率分布)
    print(F.softmax(model.alphas_normal, dim=-1))
    print(F.softmax(model.alphas_reduce, dim=-1))
    # 打印部分 Beta 参数 (如果存在，通常用于 edge normalization)
    print(F.softmax(model.betas_normal[2:9], dim=-1))
    
    # 注意：Drop path 概率随 epoch 增加通常在评估阶段使用，此处被注释掉了
    # model.drop_path_prob = args.drop_path_prob * epoch / args.epochs

    # 训练阶段
    train_acc, train_obj = train(train_queue, valid_queue, model, architect, criterion, optimizer, lr, epoch)
    logging.info('train_acc %f', train_acc)

    # 验证阶段 (仅在最后 2 个 epoch 进行验证，节省时间)
    if args.epochs-epoch<=1:
      valid_acc, valid_obj = infer(valid_queue, model, criterion)
      logging.info('valid_acc %f', valid_acc)

    # 保存模型权重
    utils.save(model, os.path.join(args.save, 'weights.pt'))


def train(train_queue, valid_queue, model, architect, criterion, optimizer, lr, epoch):
  objs = utils.AvgrageMeter() # 记录 Loss
  top1 = utils.AvgrageMeter() # 记录 Top-1 准确率
  top5 = utils.AvgrageMeter() # 记录 Top-5 准确率

  # 手动创建 valid_queue 的迭代器，用于在训练循环中取架构更新的数据
  # 注意：train_queue 会自动迭代，但 valid_queue 需要手动控制
  valid_queue_iter = iter(valid_queue)

  for step, (input, target) in enumerate(train_queue):
    model.train()
    n = input.size(0)
    input = input.cuda()
    target = target.cuda(non_blocking=True)

    # ================= 准备架构搜索数据 =================
    # 尝试从 valid_queue 获取一个 batch 的数据
    try:
      input_search, target_search = next(valid_queue_iter)
    except:
      # 如果 valid_queue 遍历完了，重新创建一个迭代器
      valid_queue_iter = iter(valid_queue)
      input_search, target_search = next(valid_queue_iter)
    
    input_search = input_search.cuda()
    target_search = target_search.cuda(non_blocking=True)

    # ================= 1. 更新架构参数 (Alphas) =================
    # 关键逻辑：只有在 epoch >= 15 后才开始更新架构参数
    # 这是一种 "Warm-up" 策略，先让网络权重训练一会儿，稳定后再搜索架构
    if epoch >= 15:
      # architect.step 会计算架构参数的梯度并更新 alphas
      # input/target: 训练权重用的数据 (用于二阶展开近似，如果 unrolled=True)
      # input_search/target_search: 验证数据，直接用于计算架构参数的 loss
      architect.step(input, target, input_search, target_search, lr, optimizer, unrolled=args.unrolled)

    # ================= 2. 更新网络权重 (Weights) =================
    optimizer.zero_grad()
    logits = model(input)
    loss = criterion(logits, target)

    loss.backward()
    # 梯度裁剪，防止梯度爆炸
    nn.utils.clip_grad_norm(model.parameters(), args.grad_clip)
    optimizer.step()

    # ================= 记录日志 =================
    prec1, prec5 = utils.accuracy(logits, target, topk=(1, 5))
    objs.update(loss.data.item(), n)
    top1.update(prec1.data.item(), n)
    top5.update(prec5.data.item(), n)

    if step % args.report_freq == 0:
      logging.info('train %03d %e %f %f', step, objs.avg, top1.avg, top5.avg)

  return top1.avg, objs.avg



def infer(valid_queue, model, criterion):
  objs = utils.AvgrageMeter()
  top1 = utils.AvgrageMeter()
  top5 = utils.AvgrageMeter()
  model.eval() # 切换到评估模式

  with torch.no_grad(): # 推理阶段不计算梯度，节省显存
    for step, (input, target) in enumerate(valid_queue):
      input = input.cuda()
      target = target.cuda(non_blocking=True)
      logits = model(input)
      loss = criterion(logits, target)

      prec1, prec5 = utils.accuracy(logits, target, topk=(1, 5))
      n = input.size(0)
      objs.update(loss.data.item(), n)
      top1.update(prec1.data.item(), n)
      top5.update(prec5.data.item(), n)

      if step % args.report_freq == 0:
        logging.info('valid %03d %e %f %f', step, objs.avg, top1.avg, top5.avg)

  return top1.avg, objs.avg


if __name__ == '__main__':
  main()