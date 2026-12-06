import math
import sys
from typing import Iterable

import torch

import utils.misc as misc
import utils.lr_sched as lr_sched
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

import torch.nn.functional as F
from torch.autograd import Variable
from data import data_utils as d_utils
import torchvision.transforms as transforms

from utils.mvtec3d_util import *
from models.pointnet2_utils import interpolating_points
@torch.no_grad()
def train_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None,group_divider=None,
                    args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    average = torch.nn.AvgPool2d(3, stride=1)
    resize = torch.nn.AdaptiveAvgPool2d((56, 56))

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))
    for data_iter_step, (samples, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        img_paths, point_paths = samples[3], samples[4]
        img_samples = samples[0].to(device)
        point_samples = samples[1].to(device)
        point_resize_samples = []
        centers = []
        ori_idx = []
        center_idx = []
        nonzero_indices_list = []
        points = []
        for i in range(len(point_samples)):
            resized_organized_pc = point_samples[i].unsqueeze(0)
            organized_pc = resized_organized_pc
            organized_pc_np = organized_pc.squeeze().permute(1, 2, 0).cpu().numpy()
            unorganized_pc = organized_pc_to_unorganized_pc(organized_pc=organized_pc_np)
            nonzero_indices = np.nonzero(np.all(unorganized_pc != 0, axis=1))[0]
            nonzero_indices_list.append(nonzero_indices)
            unorganized_pc_no_zeros = torch.tensor(unorganized_pc[nonzero_indices, :]).unsqueeze(dim=0).permute(0, 2, 1).cuda()
            unorganized_pc_no_zeros = unorganized_pc_no_zeros.contiguous()
            points.append(unorganized_pc_no_zeros)
            unorganized_pc_no_zeros = unorganized_pc_no_zeros.transpose(-1, -2)
            unorganized_pc_no_zeros, center, oriidx, centeridx = group_divider(unorganized_pc_no_zeros.cuda())
            point_resize_samples.append(unorganized_pc_no_zeros)
            centers.append(center)
            ori_idx.append(oriidx)
            center_idx.append(centeridx)
        
        point_resize_samples = torch.cat(point_resize_samples, dim=0).cuda()
        centers = torch.cat(centers, dim=0).cuda()
        ori_idx, center_idx = torch.cat(ori_idx, dim=0).cuda(), torch.cat(center_idx, dim=0).cuda()
        
        img_feats, point_feats = model(img_samples, point_resize_samples, centers, ori_idx, center_idx)#, rgb_samples)
        #loss = 0
        """
        loss_value = loss
        metric_logger.update(loss=loss_value)
        for p in range(len(img_paths)):
            pathsave = img_paths[p].replace('.png', 'rgb.pt')
            img_feats_save = img_feats[p].reshape(img_feats[p].shape[1]*img_feats[p].shape[2], img_feats[p].shape[0])
            torch.save(img_feats[p], pathsave)
            print(pathsave)
            


        for p in range(len(point_paths)):
            pathsave = point_paths[p].replace('.tiff', 'point.pt')
            point_feats_save = point_feats[p]
            nonzero_indices = nonzero_indices_list[p]

            xyz = points[p]
            xyz_feature_maps = point_feats_save
            center = centers[p]
            center, xyz_feature_maps = center.unsqueeze(0), xyz_feature_maps.unsqueeze(0)
            interpolated_feature_maps = interpolating_points(xyz, center.permute(0,2,1), xyz_feature_maps)
            interpolated_pc = interpolated_feature_maps
            xyz_patch = xyz_feature_maps
            xyz_patch_full = torch.zeros((1, interpolated_pc.shape[1], img_samples.shape[-2]*img_samples.shape[-1]), dtype=xyz_patch.dtype).cuda()
            xyz_patch_full[:,:,nonzero_indices] = interpolated_pc

            xyz_patch_full_2d = xyz_patch_full.view(1, interpolated_pc.shape[1], img_samples.shape[-2], img_samples.shape[-1])
            xyz_patch_full_resized = resize(average(xyz_patch_full_2d))
            xyz_patch = xyz_patch_full_resized.reshape(xyz_patch_full_resized.shape[1], -1).T
            #torch.save(xyz_patch, pathsave)
            print(pathsave, xyz_patch.shape)
        """

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
