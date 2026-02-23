import torch
import torch.nn as nn
import torch.nn.functional as F

class OrthogonalLoss(nn.Module):
    def __init__(self):
        super(OrthogonalLoss, self).__init__()

    def forward(self, feature1, feature2):
        # 对特征向量进行归一化
        feature1 = F.normalize(feature1, p=2, dim=-1)
        feature2 = F.normalize(feature2, p=2, dim=-1)
        # 计算归一化后的点积
        dot_product = torch.sum(feature1 * feature2, dim=-1)
        # 计算正交损失
        orthogonal_loss = torch.mean(dot_product ** 2)
        return orthogonal_loss




def euclidean_metric(a, b):
    n = a.shape[0]
    m = b.shape[0]
    a = a.unsqueeze(1).expand(n, m, -1)
    b = b.unsqueeze(0).expand(n, m, -1)
    logits = -((a - b)**2).sum(dim=2)
    return logits

class ContrastiveLoss(nn.Module):
    def __init__(self, batch_size, device='cuda', temperature = 0.1):
        super().__init__()
        self.batch_size = batch_size
        self.register_buffer("temperature", torch.tensor(temperature).to(device))  # 超参数 温度
        self.register_buffer("negatives_mask", (~torch.eye(batch_size * 2, batch_size * 2, dtype=bool).to(device)).float())

    def forward(self, emb_i, emb_j):
        z_i = F.normalize(emb_i, dim=1)
        z_j = F.normalize(emb_j, dim=1)

        representations = torch.cat([z_i, z_j], dim=0)
        similarity_matrix = euclidean_metric(representations, representations)

        sim_ij = torch.diag(similarity_matrix, self.batch_size)
        sim_ji = torch.diag(similarity_matrix, -self.batch_size)
        positives = torch.cat([sim_ij, sim_ji], dim=0)

        nominator = torch.exp(positives / self.temperature)
        denominator = self.negatives_mask * torch.exp(similarity_matrix / self.temperature)

        loss_partial = -torch.log(nominator / torch.sum(denominator, dim=1))
        loss = torch.sum(loss_partial) / (2 * self.batch_size)
        return loss


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode

        self.base_temperature = temperature

    def forward(self, features, labels=None, mask=None, device=0):
        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    def __init__(self, temperature=4.0, alpha=0.5):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()
        
    def forward(self, student_logits, teacher_logits, labels):
        # 温度缩放处理[1,6](@ref)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
        log_soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
        
        # KL散度计算（需对齐设备）[7,8](@ref)
        kl_div = F.kl_div(
            log_soft_student, 
            soft_teacher.detach(),  # 阻断教师梯度反传
            reduction='batchmean', 
            log_target=False
        ) * (self.temperature**2)  # 温度缩放补偿[6](@ref)
        
        # 交叉熵损失（原始温度）[1,9](@ref)
        ce_loss = self.ce_loss(student_logits, labels)
        
        # 加权融合损失[4,10](@ref)
        total_loss = (1 - self.alpha) * kl_div + self.alpha * ce_loss
        return total_loss

    @property
    def device(self):
        return next(self.parameters()).device if self.parameters() else torch.device('cpu')

# class DistillationLoss(nn.Module):
#     def __init__(self, temperature=4.0, alpha=0.7):
#         super().__init__()
#         self.temperature = nn.Parameter(torch.tensor(temperature))  # 可学习温度
#         self.alpha = alpha
#         self.ce_loss = nn.CrossEntropyLoss()
        
#     def forward(self, student_logits, teacher_logits, labels):
#         # 设备同步
#         teacher_logits = teacher_logits.to(student_logits.device)
#         labels = labels.to(student_logits.device)
        
#         # 温度处理
#         safe_temp = self.temperature.clamp(min=1e-8)
        
#         # KL散度计算
#         with torch.no_grad():  # 完全阻断教师梯度
#             soft_teacher = F.softmax(teacher_logits / safe_temp, dim=-1)
            
#         log_soft_student = F.log_softmax(
#             student_logits / safe_temp, 
#             dim=-1
#         )
        
#         kl_div = F.kl_div(
#             log_soft_student,
#             soft_teacher,
#             reduction='batchmean',
#             log_target=False
#         ) * (safe_temp ** 2)
        
#         # 交叉熵损失（原始logits）
#         ce_loss = self.ce_loss(student_logits, labels)
        
#         # 权重分配
#         total_loss = self.alpha * kl_div + (1 - self.alpha) * ce_loss
        
#         return total_loss