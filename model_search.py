import torch
import torch.nn as nn
import torch.nn.functional as F
from operations import * # 导入各种候选操作（如 sep_conv_3x3, dil_conv 等）
from torch.autograd import Variable
from genotypes import PRIMITIVES # 导入定义好的操作列表字符串
from genotypes import Genotype

# ==========================================
# 辅助函数：通道混洗
# ==========================================
def channel_shuffle(x, groups):
    """
    用于在 Partial Channel 操作后进行信息交流。
    因为 MixedOp 只处理了一部分通道，如果不 Shuffle，未处理的通道将永远不会被处理。
    """
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups
    
    # 1. Reshape 为 (Batch, Groups, Channels_per_group, H, W)
    x = x.view(batchsize, groups, 
        channels_per_group, height, width)

    # 2. 转置 Groups 和 Channels_per_group 维度
    x = torch.transpose(x, 1, 2).contiguous()

    # 3. 展平回 (Batch, Channels, H, W)
    x = x.view(batchsize, -1, height, width)

    return x

# ==========================================
# 混合操作 (PC-DARTS 的核心)
# ==========================================
class MixedOp(nn.Module):

  def __init__(self, C, stride):
    super(MixedOp, self).__init__()
    self._ops = nn.ModuleList()
    self.mp = nn.MaxPool2d(2,2)
    # PC-DARTS 关键参数 K=4，表示只对 1/4 的通道进行卷积操作
    self.k = 4 
    
    # 遍历搜索空间中的所有原语 (Primitive)
    for primitive in PRIMITIVES:
      # 创建操作，注意输入通道只有 C // self.k
      op = OPS[primitive](C //self.k, stride, False)
      # 如果是池化层，后面加一个 BatchNorm (这也是 DARTS 的常规操作)
      if 'pool' in primitive:
        op = nn.Sequential(op, nn.BatchNorm2d(C //self.k, affine=False))
      self._ops.append(op)


  def forward(self, x, weights):
    # x 的维度: [N, C, H, W]
    dim_2 = x.shape[1]
    
    # --- PC-DARTS 核心逻辑 Start ---
    # 将输入通道切分为两部分：
    # xtemp: 前 1/4 通道，用于送入混合操作进行计算
    # xtemp2: 后 3/4 通道，直接 Bypass (不做任何操作，保留原样)
    xtemp = x[ : , :  dim_2//self.k, :, :]
    xtemp2 = x[ : ,  dim_2//self.k:, :, :]
    
    # 对 xtemp 进行加权求和： sum( alpha_i * op_i(xtemp) )
    temp1 = sum(w * op(xtemp) for w, op in zip(weights, self._ops))
    
    # 处理空间分辨率不一致的情况：
    # 如果 MixedOp 有 stride=2 (Reduction Cell)，temp1 的 H,W 会变小。
    # 此时未参与计算的 xtemp2 也需要通过最大池化下采样，以便能和 temp1 拼接。
    if temp1.shape[2] == x.shape[2]:
      ans = torch.cat([temp1,xtemp2],dim=1)
    else:
      ans = torch.cat([temp1,self.mp(xtemp2)], dim=1)
      
    # 通道混洗，确保通道间的信息流通
    ans = channel_shuffle(ans,self.k)
    # --- PC-DARTS 核心逻辑 End ---
    
    return ans


# ==========================================
# 搜索单元 (Cell)
# ==========================================
class Cell(nn.Module):

  def __init__(self, steps, multiplier, C_prev_prev, C_prev, C, reduction, reduction_prev):
    super(Cell, self).__init__()
    self.reduction = reduction

    # 预处理层：将前前一个 Cell 的输出 (C_prev_prev) 映射到当前通道数 C
    if reduction_prev:
      self.preprocess0 = FactorizedReduce(C_prev_prev, C, affine=False)
    else:
      self.preprocess0 = ReLUConvBN(C_prev_prev, C, 1, 1, 0, affine=False)
      
    # 预处理层：将前一个 Cell 的输出 (C_prev) 映射到当前通道数 C
    self.preprocess1 = ReLUConvBN(C_prev, C, 1, 1, 0, affine=False)
    
    self._steps = steps # 默认为 4，表示 Cell 内部有 4 个中间节点
    self._multiplier = multiplier

    self._ops = nn.ModuleList()
    self._bns = nn.ModuleList()
    
    # 构建 DAG (有向无环图) 的边
    # 节点 0, 1 是输入节点 (s0, s1)。
    # 节点 2 是第一个中间节点，它与 0, 1 相连 (j in 0..1)
    # 节点 3 是第二个中间节点，它与 0, 1, 2 相连 (j in 0..2)
    # ... 以此类推
    for i in range(self._steps):
      for j in range(2+i):
        # Reduction Cell 的输入边 stride=2，其他边 stride=1
        stride = 2 if reduction and j < 2 else 1
        op = MixedOp(C, stride)
        self._ops.append(op)

  # weights: alphas (操作级别的权重)
  # weights2: betas (边级别的权重，Edge Normalization)
  def forward(self, s0, s1, weights, weights2):
    s0 = self.preprocess0(s0)
    s1 = self.preprocess1(s1)

    states = [s0, s1]
    offset = 0
    
    # 依次计算每个中间节点的状态
    for i in range(self._steps):
      # 公式：New_Node = sum( Beta_edge * MixedOp(Input_Node, Alphas) )
      s = sum(weights2[offset+j]*self._ops[offset+j](h, weights[offset+j]) for j, h in enumerate(states))
      offset += len(states)
      states.append(s)

    # 将最后 multiplier 个中间节点拼接作为 Cell 的输出
    return torch.cat(states[-self._multiplier:], dim=1)


# ==========================================
# 超级网络 (Search Space)

# ==========================================
class Network(nn.Module):
  # C 基础通道数， stem_multiplier 初始卷积层通道数倍增因子

  def __init__(self, C, num_classes, layers, criterion, steps=4, multiplier=4, stem_multiplier=3):
    super(Network, self).__init__()
    self._C = C
    self._num_classes = num_classes
    self._layers = layers
    self._criterion = criterion
    self._steps = steps
    self._multiplier = multiplier


    C_curr = stem_multiplier*C  #第一层卷积（Stem）输出的特征图通道数
    # Stem: 初始卷积层
    self.stem = nn.Sequential(
      # 卷积层：将 3 通道的原始图像转换为 C_curr 通道的特征图
      nn.Conv2d(3, C_curr, 3, padding=1, bias=False),
      # 归一化层：对数据进行标准化
      nn.BatchNorm2d(C_curr)
    )
 
    C_prev_prev, C_prev, C_curr = C_curr, C_curr, C
    self.cells = nn.ModuleList()
    reduction_prev = False
    
    # 构建整个网络，堆叠 Cell
    for i in range(layers):
      # 在 1/3 和 2/3 处放置 Reduction Cell
      #Reduction Cell 的作用:
# 空间尺寸减半: 特征图的长宽 (H, W) 变为原来的一半（通过 stride=2 实现）。
# 通道数翻倍: C_curr *= 2。为了弥补空间分辨率损失带来的信息量下降，必须增加特征通道的数量（例如从 16 变 32，再变 64）。这符合经典 CNN（如 VGG, ResNet）的设计原则。
      if i in [layers//3, 2*layers//3]:
        C_curr *= 2
        reduction = True
      else:
        reduction = False
      cell = Cell(steps, multiplier, C_prev_prev, C_prev, C_curr, reduction, reduction_prev)
      reduction_prev = reduction
      self.cells += [cell]
      C_prev_prev, C_prev = C_prev, multiplier*C_curr

    self.global_pooling = nn.AdaptiveAvgPool2d(1)
    self.classifier = nn.Linear(C_prev, num_classes)

    # 初始化架构参数 (Alphas 和 Betas)
    self._initialize_alphas()

  def new(self):
    # 创建一个新模型并复制当前架构参数 (用于二阶近似计算时的辅助)
    model_new = Network(self._C, self._num_classes, self._layers, self._criterion).cuda()
    for x, y in zip(model_new.arch_parameters(), self.arch_parameters()):
        x.data.copy_(y.data)
    return model_new

  def forward(self, input):
    s0 = s1 = self.stem(input)
    for i, cell in enumerate(self.cells):
      if cell.reduction:
        # 如果是 Reduction Cell，使用 alphas_reduce 和 betas_reduce
        weights = F.softmax(self.alphas_reduce, dim=-1)
        
        # --- 获取 Betas 并处理切片逻辑 ---
        # Betas 的存储是扁平的一维数组，这里需要按节点切分并 Softmax
        n = 3
        start = 2
        # 前两个输入节点 (s0, s1) 连接到第一个中间节点的边的权重
        weights2 = F.softmax(self.betas_reduce[0:2], dim=-1)
        for i in range(self._steps-1):
          end = start + n
          tw2 = F.softmax(self.betas_reduce[start:end], dim=-1)
          start = end
          n += 1
          # 将所有边的归一化权重拼在一起
          weights2 = torch.cat([weights2,tw2],dim=0)
      else:
        # Normal Cell 同理
        weights = F.softmax(self.alphas_normal, dim=-1)
        n = 3
        start = 2
        weights2 = F.softmax(self.betas_normal[0:2], dim=-1)
        for i in range(self._steps-1):
          end = start + n
          tw2 = F.softmax(self.betas_normal[start:end], dim=-1)
          start = end
          n += 1
          weights2 = torch.cat([weights2,tw2],dim=0)
          
      s0, s1 = s1, cell(s0, s1, weights,weights2)
      
    out = self.global_pooling(s1)
    logits = self.classifier(out.view(out.size(0),-1))
    return logits

  def _loss(self, input, target):
    logits = self(input)
    return self._criterion(logits, target) 

  def _initialize_alphas(self):
    # k 是所有边的总数。对于 steps=4:
    # Node 2 有 2 个输入 (0,1)
    # Node 3 有 3 个输入 (0,1,2)
    # Node 4 有 4 个输入 (0,1,2,3)
    # Node 5 有 5 个输入 (0,1,2,3,4)
    # Total = 2+3+4+5 = 14 条边
    k = sum(1 for i in range(self._steps) for n in range(2+i))
    num_ops = len(PRIMITIVES)

    # Alphas: 决定每条边上选什么操作 (Conv, Skip, MaxPool...)
    self.alphas_normal = Variable(1e-3*torch.randn(k, num_ops).cuda(), requires_grad=True)
    self.alphas_reduce = Variable(1e-3*torch.randn(k, num_ops).cuda(), requires_grad=True)
    
    # Betas: 决定每条边及其输入节点的重要性 (PC-DARTS 特有)
    self.betas_normal = Variable(1e-3*torch.randn(k).cuda(), requires_grad=True)
    self.betas_reduce = Variable(1e-3*torch.randn(k).cuda(), requires_grad=True)
    
    self._arch_parameters = [
      self.alphas_normal,
      self.alphas_reduce,
      self.betas_normal,
      self.betas_reduce,
    ]

  def arch_parameters(self):
    return self._arch_parameters

  # ==========================================
  # 基因型解析 (将连续参数转为离散结构)
  # ==========================================
  def genotype(self):

    def _parse(weights, weights2):
      gene = []
      n = 2
      start = 0
      # 对每个中间节点进行解析
      for i in range(self._steps):
        end = start + n
        W = weights[start:end].copy()   # 当前节点的 Alphas
        W2 = weights2[start:end].copy() # 当前节点的 Betas
        
        # 1. 混合权重：将操作权重(Alpha)乘以边权重(Beta)
        # 这一步体现了 Edge Normalization 的作用，权重大的边更容易被选中
        for j in range(n):
          W[j,:] = W[j,:] * W2[j]
          
        # 2. 选取策略
        # 对每条边，找到概率最大的操作（排除 'none' 操作）
        # 然后在所有连接到当前节点的边中，选出得分最高的 2 条边
        edges = sorted(range(i + 2), key=lambda x: -max(W[x][k] for k in range(len(W[x])) if k != PRIMITIVES.index('none')))[:2]
        
        # 3. 记录结果 (操作名, 输入节点索引)
        for j in edges:
          k_best = None
          for k in range(len(W[j])):
            if k != PRIMITIVES.index('none'):
              if k_best is None or W[j][k] > W[j][k_best]:
                k_best = k
          gene.append((PRIMITIVES[k_best], j))
        start = end
        n += 1
      return gene
    
    # 准备用于解析的 Beta 权重 (Softmax 处理)
    n = 3
    start = 2
    weightsr2 = F.softmax(self.betas_reduce[0:2], dim=-1)
    weightsn2 = F.softmax(self.betas_normal[0:2], dim=-1)
    for i in range(self._steps-1):
      end = start + n
      tw2 = F.softmax(self.betas_reduce[start:end], dim=-1)
      tn2 = F.softmax(self.betas_normal[start:end], dim=-1)
      start = end
      n += 1
      weightsr2 = torch.cat([weightsr2,tw2],dim=0)
      weightsn2 = torch.cat([weightsn2,tn2],dim=0)
      
    # 解析 Normal 和 Reduce Cell
    gene_normal = _parse(F.softmax(self.alphas_normal, dim=-1).data.cpu().numpy(), weightsn2.data.cpu().numpy())
    gene_reduce = _parse(F.softmax(self.alphas_reduce, dim=-1).data.cpu().numpy(), weightsr2.data.cpu().numpy())

    concat = range(2+self._steps-self._multiplier, self._steps+2)
    genotype = Genotype(
      normal=gene_normal, normal_concat=concat,
      reduce=gene_reduce, reduce_concat=concat
    )
    return genotype