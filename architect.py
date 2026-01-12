import torch
import numpy as np
import torch.nn as nn
from torch.autograd import Variable


def _concat(xs):
    """
    辅助函数：将一组 tensor 展平并拼接成一个长的一维向量。
    用于把网络的所有权重拉成一条线，方便进行数学运算（如加减梯度）。
    """
    return torch.cat([x.view(-1) for x in xs])


class Architect(object):

    def __init__(self, model, args):
        """
        初始化架构更新器
        :param model: 包含权重 w 和架构参数 alpha 的网络模型
        :param args: 命令行参数
        """
        self.network_momentum = args.momentum
        self.network_weight_decay = args.weight_decay
        self.model = model
        
        # 定义架构参数 alpha 的优化器 (通常使用 Adam)
        # 注意：这里只优化 model.arch_parameters()，不优化网络权重
        self.optimizer = torch.optim.Adam(self.model.arch_parameters(),
            lr=args.arch_learning_rate, betas=(0.5, 0.999), weight_decay=args.arch_weight_decay)

    def _compute_unrolled_model(self, input, target, eta, network_optimizer):
        """
        【二阶近似核心步骤 1】
        模拟一次权重更新：计算 w' = w - eta * (gradients + weight_decay)
        
        :param eta: 网络权重的学习率 (curr_lr)
        :return: 一个拥有更新后权重 w' 的新模型副本 (unrolled_model)
        """
        loss = self.model._loss(input, target) # 在训练集上计算 Loss
        theta = _concat(self.model.parameters()).data # 获取当前所有权重 w，拉成向量
        
        # 尝试获取优化器中的动量缓存 (Momentum Buffer)
        try:
            moment = _concat(network_optimizer.state[v]['momentum_buffer'] for v in self.model.parameters()).mul_(self.network_momentum)
        except:
            moment = torch.zeros_like(theta) # 如果没有动量，则为 0
        
        # 计算 w 的梯度：dtheta = dw + weight_decay * w
        dtheta = _concat(torch.autograd.grad(loss, self.model.parameters())).data + self.network_weight_decay*theta
        
        # 计算虚拟更新后的权重：w' = w - eta * (moment + dtheta)
        # 这里的 eta 是学习率，moment+dtheta 是考虑了动量的梯度方向
        unrolled_model = self._construct_model_from_theta(theta.sub(eta, moment+dtheta))
        return unrolled_model

    def step(self, input_train, target_train, input_valid, target_valid, eta, network_optimizer, unrolled):
        """
        架构参数更新的主入口
        :param unrolled: 布尔值，True 使用二阶近似，False 使用一阶近似
        """
        self.optimizer.zero_grad() # 清空 alpha 的梯度
        if unrolled:
            # 二阶近似：计算复杂的梯度，考虑 w 的变化
            self._backward_step_unrolled(input_train, target_train, input_valid, target_valid, eta, network_optimizer)
        else:
            # 一阶近似：简单地在验证集上反向传播
            self._backward_step(input_valid, target_valid)
        self.optimizer.step() # 更新架构参数 alpha

    def _backward_step(self, input_valid, target_valid):
        """
        【一阶近似】
        直接计算验证集 Loss 对 alpha 的梯度：grad = d(L_val) / d(alpha)
        """
        loss = self.model._loss(input_valid, target_valid)
        loss.backward()

    def _backward_step_unrolled(self, input_train, target_train, input_valid, target_valid, eta, network_optimizer):
        """
        【二阶近似核心步骤 2】
        计算梯度： d(L_val(w', alpha)) / d(alpha)
        这包含两部分：
        1. 直接求导部分：d(L_val) / d(alpha)
        2. 间接部分(Implicit)：(d(L_val)/d(w')) * (d(w')/d(alpha))
           这部分很难算，因为 d(w')/d(alpha) 包含二阶导数。
        """
        # 1. 得到虚拟更新后的模型 w' (在训练集上走了一步)
        unrolled_model = self._compute_unrolled_model(input_train, target_train, eta, network_optimizer)
        
        # 2. 在验证集上计算 w' 状态下的 Loss
        unrolled_loss = unrolled_model._loss(input_valid, target_valid)

        # 3. 反向传播，得到 unrolled_model 中架构参数的梯度
        # 此时 dalpha 仅仅是公式中的前半部分 (直接求导部分)
        unrolled_loss.backward()
        dalpha = [v.grad for v in unrolled_model.arch_parameters()]
        
        # vector 对应公式中的 d(L_val) / d(w')
        vector = [v.grad.data for v in unrolled_model.parameters()]
        
        # 4. 计算间接梯度项 (Implicit Gradients)
        # 这一步计算 Hessian 矩阵与向量的乘积，用于近似 d(L_train)/d(alpha) * vector
        implicit_grads = self._hessian_vector_product(vector, input_train, target_train)

        # 5. 将两部分梯度合并
        # 最终梯度 = dalpha - eta * implicit_grads
        for g, ig in zip(dalpha, implicit_grads):
            g.data.sub_(eta, ig.data)

        # 6. 将计算好的梯度赋值给原始模型 (self.model) 的架构参数，以便 optimizer.step() 使用
        for v, g in zip(self.model.arch_parameters(), dalpha):
            if v.grad is None:
                v.grad = Variable(g.data)
            else:
                v.grad.data.copy_(g.data)

    def _construct_model_from_theta(self, theta):
        """
        辅助函数：创建一个新模型，并将扁平化的权重向量 theta 加载进去
        """
        model_new = self.model.new() # 创建新模型结构
        model_dict = self.model.state_dict() # 获取原模型状态字典

        params, offset = {}, 0
        for k, v in self.model.named_parameters():
            v_length = np.prod(v.size())
            # 从 theta 中切片取出对应的权重，并 reshape 成原形状
            params[k] = theta[offset: offset+v_length].view(v.size())
            offset += v_length

        assert offset == len(theta)
        model_dict.update(params)
        model_new.load_state_dict(model_dict) # 加载参数
        return model_new.cuda()

    def _hessian_vector_product(self, vector, input, target, r=1e-2):
        """
        【二阶近似核心步骤 3】有限差分法近似 Hessian-Vector Product
        
        目标：计算 Hessian * vector，即 d(grad_w_L_train) / d(alpha) * vector
        直接计算 Hessian 矩阵太大了，所以使用有限差分近似：
        H * v ≈ [grad_alpha(L(w + r*v)) - grad_alpha(L(w - r*v))] / (2*r)
        
        :param vector: 这里的 vector 是验证集 Loss 对权重 w 的梯度
        """
        # 计算微扰步长 R = epsilon / ||vector||
        R = r / _concat(vector).norm()
        
        # --- 步骤 A: 计算 w + R*v 处的梯度 ---
        for p, v in zip(self.model.parameters(), vector):
            p.data.add_(R, v) # w = w + R*v
        loss = self.model._loss(input, target)
        # 求 loss 对 alpha 的梯度 (grads_p)
        grads_p = torch.autograd.grad(loss, self.model.arch_parameters())

        # --- 步骤 B: 计算 w - R*v 处的梯度 ---
        for p, v in zip(self.model.parameters(), vector):
            p.data.sub_(2*R, v) # w = (w + R*v) - 2*R*v = w - R*v
        loss = self.model._loss(input, target)
        # 求 loss 对 alpha 的梯度 (grads_n)
        grads_n = torch.autograd.grad(loss, self.model.arch_parameters())

        # --- 步骤 C: 还原权重 w ---
        for p, v in zip(self.model.parameters(), vector):
            p.data.add_(R, v) # w = (w - R*v) + R*v = w (还原)

        # --- 步骤 D: 计算差分 ---
        # 结果 = (grads_p - grads_n) / (2 * R)
        return [(x-y).div_(2*R) for x, y in zip(grads_p, grads_n)]