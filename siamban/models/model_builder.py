from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import torch.nn as nn
import torch.nn.functional as F

from siamban.core.config import cfg
from siamban.models.loss import select_cross_entropy_loss, select_iou_loss
from siamban.models.backbone import get_backbone
from siamban.models.head import get_ban_head
from siamban.models.neck import get_neck


class ModelBuilder(nn.Module):
    def __init__(self):
        super(ModelBuilder, self).__init__()

        # build backbone
        self.backbone = get_backbone(cfg.BACKBONE.TYPE,
                                     **cfg.BACKBONE.KWARGS)

        # build neck (AttentionFPN for the new architecture)
        if cfg.ADJUST.ADJUST:
            self.neck = get_neck(cfg.ADJUST.TYPE,
                                 **cfg.ADJUST.KWARGS)

        # build ban head (SimpleConvHead for the new architecture)
        if cfg.BAN.BAN:
            self.head = get_ban_head(cfg.BAN.TYPE,
                                     **cfg.BAN.KWARGS)

        # Path B flag: use multi-scale weighted fusion for higher precision
        self.use_path_b = getattr(cfg.MODEL, 'USE_PATH_B', True)

    def template(self, z):
        zf = self.backbone(z)
        if cfg.ADJUST.ADJUST:
            if hasattr(self.neck, 'forward_template'):
                self.neck.forward_template(zf)
            else:
                self.zf = self.neck(zf)
        else:
            self.zf = zf

    def track(self, x):
        xf = self.backbone(x)
        if cfg.ADJUST.ADJUST:
            if hasattr(self.neck, 'forward_search'):
                C3_f, fusion = self.neck.forward_search(xf)
                if self.use_path_b:
                    cls, loc = self.head(fusion)
                else:
                    cls, loc = self.head(C3_f)
            else:
                xf = self.neck(xf)
                cls, loc = self.head(self.zf, xf)
        else:
            cls, loc = self.head(self.zf, xf)
        return {
                'cls': cls,
                'loc': loc
               }

    def log_softmax(self, cls):
        cls = cls.permute(0, 2, 3, 1).contiguous()
        cls = F.log_softmax(cls, dim=3)
        return cls

    def forward(self, data):
        """ only used in training
        """
        template = data['template']
        search = data['search']
        label_cls = data['label_cls']
        label_loc = data['label_loc']

        # get feature
        zf = self.backbone(template)
        xf = self.backbone(search)
        if cfg.ADJUST.ADJUST:
            self.neck.forward_template(zf)
            C3_f, fusion = self.neck.forward_search(xf)
            # 训练使用Path B（高精度路径）
            cls, loc = self.head(fusion)

        # get loss

        # cls loss with cross entropy loss
        cls = self.log_softmax(cls)
        cls_loss = select_cross_entropy_loss(cls, label_cls)

        # loc loss with iou loss
        loc_loss = select_iou_loss(loc, label_loc, label_cls)

        outputs = {}
        outputs['total_loss'] = cfg.TRAIN.CLS_WEIGHT * cls_loss + \
            cfg.TRAIN.LOC_WEIGHT * loc_loss
        outputs['cls_loss'] = cls_loss
        outputs['loc_loss'] = loc_loss

        return outputs
