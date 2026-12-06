import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
torch.autograd.set_detect_anomaly(True)
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms

import timm

import timm.optim.optim_factory as optim_factory

import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler


from engine_fusion_pretrain import train_one_epoch
#from feature_extractors.deepfusion import FeatureFusionColorizaion

import data.mvtec3d

import torch
from models.feature_fusion import FeatureFusionBlock

 
from torch import nn
import torch.nn.functional as F
from models.models import PointTransformer, Group


class Model_Recon(torch.nn.Module):
      def __init__(self, device,classname):
          super().__init__()
          self.device = device
          self.model_encoder = timm.create_model(model_name='vit_base_patch8_224_dino', pretrained=True, drop_path_rate=0, checkpoint_path='./v_imyuewang/AD/ckpt/dino_vitbase8_pretrain.pth')
          group_size=128
          num_group=1024
          self.point_encoder = PointTransformer(group_size=group_size, num_group=num_group)
          self.point_encoder.load_model_from_ckpt("checkpoints/pointmae_pretrain.pth")

          self.pool = torch.nn.AdaptiveAvgPool2d((56, 56))
          newdict = torch.load('./savemodel/modelrgb_vitbase_finetunewholenew_fcall_bnpointnewv'+classname+'.pkl')
          parm = {}
          for key in newdict.keys():
              if key.startswith("point_encoder."):
                 parm[key.replace('point_encoder.', '')] = newdict[key]
          msg = self.point_encoder.load_state_dict(parm,strict=False)
          print(msg)
      def forward(self, img_samples, neighborhood, centers, ori_idx, center_idx, flag=True):

          self.model_encoder.eval()
          x = self.model_encoder.patch_embed(img_samples)
          x = self.model_encoder._pos_embed(x)
          x = self.model_encoder.norm_pre(x)
          if self.model_encoder.grad_checkpointing and not torch.jit.is_scripting():
             x = checkpoint_seq(self.blocks, x)
          else:
             x = self.model_encoder.blocks(x)
          x = self.model_encoder.norm(x)
          feat = x[:, 1:].permute(0, 2, 1).view(x.shape[0], -1, 28, 28)
          feat = self.pool(feat)
          features_img = feat

          self.point_encoder.eval()
          features_point, _, _, _ = self.point_encoder(neighborhood, centers, ori_idx, center_idx)
          return features_img, features_point


def get_args_parser():
    parser = argparse.ArgumentParser('MAE pre-training', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')


    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=1.5e-6,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=0.002, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=1, metavar='N',
                        help='epochs to warmup LR')

    # Dataset parameters
    parser.add_argument('--data_path', default='', type=str,
                        help='dataset path')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    parser.add_argument('--classname', default='0',type=int,
                        help='url used to set up distributed training')
    return parser



def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    classall = [
        "bagel",
        "cable_gland",
        "carrot",
        "cookie",
        "dowel",
        "foam",
        "peach",
        "potato",
        "rope",
        "tire",
    ]
    class_name_id = args.classname


    class_name = classall[class_name_id]

    dataset_train = data.mvtec3d.MVTec3DTest(class_name = class_name, img_size = 224)
    print(class_name)
    print(dataset_train)

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )
    

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)


    model = Model_Recon(device,class_name)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    group_divider = Group(num_group=1024, group_size=128).cuda()
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    model.train()
    for epoch in range(args.start_epoch, min(args.epochs,1)):
        
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,group_divider=group_divider,
            args=args
        )

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
