from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import torch
import torch.nn as nn
import torch.nn.functional as F

from siamban.core.xcorr import xcorr_depthwise


class AdjustLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(AdjustLayer, self).__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        x = self.downsample(x)
        if x.size(3) < 20:
            l = 4
            r = l + 7
            x = x[:, :, l:r, l:r]
        return x


class AdjustAllLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(AdjustAllLayer, self).__init__()
        self.num = len(out_channels)
        if self.num == 1:
            self.downsample = AdjustLayer(in_channels[0], out_channels[0])
        else:
            for i in range(self.num):
                self.add_module('downsample'+str(i+2),
                                AdjustLayer(in_channels[i], out_channels[i]))

    def forward(self, features):
        if self.num == 1:
            return self.downsample(features)
        else:
            out = []
            for i in range(self.num):
                adj_layer = getattr(self, 'downsample'+str(i+2))
                out.append(adj_layer(features[i]))
            return out


class AttentionFPN(nn.Module):
    """注意力FPN模块
    1. 统一通道到 out_channels
    2. Template分支进行裁剪, DW-Corr生成注意力热图
    3. 自顶向下FPN + 逐元素注意力调制
    4. 输出两条路径: C3_f(高效) / 多尺度加权融合(高精度)
    """
    def __init__(self, in_channels, out_channels, crop_sizes=[7, 5, 3]):
        super(AttentionFPN, self).__init__()
        self.num = len(in_channels)
        self.out_channels = out_channels
        self.crop_sizes = crop_sizes

        # 1x1 conv + BN for each level (shared between Z and X)
        self.conv1x1 = nn.ModuleList()
        self.bns = nn.ModuleList()
        for in_c in in_channels:
            self.conv1x1.append(
                nn.Conv2d(in_c, out_channels, kernel_size=1, bias=False)
            )
            self.bns.append(nn.BatchNorm2d(out_channels))

        # 可学习融合权重（Path B）
        self.fusion_weight = nn.Parameter(torch.ones(3))

    def _crop_center(self, x, crop_size):
        """裁剪特征图中心区域"""
        if crop_size is None or x.size(-1) <= crop_size:
            return x
        l = (x.size(-1) - crop_size) // 2
        r = l + crop_size
        return x[:, :, l:r, l:r]

    def forward_template(self, z_features):
        """处理template特征，存储裁剪后的kernel"""
        z_kernels = []
        for i in range(self.num):
            feat = self.bns[i](self.conv1x1[i](z_features[i]))
            feat = self._crop_center(feat, self.crop_sizes[i])
            z_kernels.append(feat)
        self.z_kernels = z_kernels
        return z_kernels

    def forward_search(self, x_features):
        """处理search特征，生成注意力热图并做FPN融合"""
        # 1x1 conv
        x_proc = []
        for i in range(self.num):
            feat = self.bns[i](self.conv1x1[i](x_features[i]))
            x_proc.append(feat)

        X3, X4, X5 = x_proc

        # DW-Corr (VALID) + 插值对齐到X空间尺寸
        def _attn_heatmap(x_feat, z_kernel):
            h = xcorr_depthwise(x_feat, z_kernel)
            h = F.interpolate(h, size=x_feat.shape[-2:],
                              mode='bilinear', align_corners=False)
            return h

        H5 = _attn_heatmap(X5, self.z_kernels[2])
        H4 = _attn_heatmap(X4, self.z_kernels[1])
        H3 = _attn_heatmap(X3, self.z_kernels[0])

        # 自顶向下FPN + 注意力调制
        C5_f = X5 + X5 * H5

        C4_f = (C5_f + X4) + (C5_f + X4) * H4

        C3_f = (C4_f + X3) + (C4_f + X3) * H3

        # Path B: 多尺度加权融合（三特征同尺寸31x31，直接加权）
        w = F.softmax(self.fusion_weight, dim=0)
        fusion = w[0] * C3_f + w[1] * C4_f + w[2] * C5_f

        return C3_f, fusion

    def forward(self, features):
        """兼容模式：直接调用forward_search（需要先调用forward_template）"""
        return self.forward_search(features)
