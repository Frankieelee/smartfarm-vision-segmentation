import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=torch.tensor([0.5, 0.3, 0.1]), device=torch.device('cpu')):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha.to(device)

    def forward(self, input, target):
        # input 3 channels, target 1 channel
        logpt = nn.functional.log_softmax(input, dim=1)  # 计算softmax后在计算log
        pt = torch.exp(logpt)  # 对log_softmax去exp，把log取消就是概率
        alpha = self.alpha[target].unsqueeze(dim=1)  # 去取真实索引类别对应的alpha
        logpt = alpha * (1 - pt) ** self.gamma * logpt  # focal loss计算公式
        loss = nn.functional.nll_loss(logpt, target, reduction='mean')  # 最后选择对应位置的元素
        return loss
