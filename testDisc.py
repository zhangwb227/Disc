# -*- coding:utf-8 -*-
import os, argparse
from tqdm import tqdm
from prefetch_generator import BackgroundGenerator
import torch
import torch.nn as nn
import numpy as np
import cv2 as cv

from loaddata.LoadDiscDataset import LoadDiscDataset
from models.attentionunetDisc import AttUNet
from utils import DiceLoss,cal_miou,BinaryDiceLoss
from util.log_function import print_options, print_network
# 损失函数对比实验
from torchvision.utils import save_image

""" set flags / seeds """
torch.backends.cudnn.benchmark = True
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

if __name__ == "__main__":
    """ Hpyer parameters """
    parser = argparse.ArgumentParser(description="")
    # training option
    parser.add_argument('--batch_size', type=int, default=1)
    # unetpp;imffnet；igavnet;
    parser.add_argument('--model_name', type=str, default="attunet")
    # data option
    parser.add_argument('--img_path', type=str, default="datasets/AVSegmentData/images/")
    parser.add_argument('--lab_path', type=str, default="datasets/AVSegmentData/Binary_A/")
    parser.add_argument('--result_dir', type=str, default='results/Disc/All_AV_Images/')
    opt = parser.parse_args()

    """ dataset and dataloader """
    train_dataset = LoadDiscDataset(img_path=opt.img_path,lab_path=opt.lab_path,is_aug=False)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=4)

    """ device configuration """
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    if opt.model_name=="attunet":
        model = AttUNet(in_channels=3, n_classes=2, channels=128)

    """model init or load checkpoint"""
    model.load_state_dict(torch.load('results/Disc/best.pt'))
    
    """ training part """
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        pbar = tqdm(enumerate(BackgroundGenerator(train_loader)), total=len(train_loader))
        for j, (img, lab,w,h, img_name) in pbar:
            img = img.to(device)
            lab = lab.to(device, dtype=torch.long).squeeze(1).cpu().detach().numpy()
            out = model(img)
            pred = torch.argmax(out,dim=1)
            pred = pred.cpu().detach().numpy()
            print(pred.shape,lab.shape,w.shape,h.shape)
            save_img = np.uint8(pred[0]*255)
            w,h = w.item(),h.item()
            save_img = cv.resize(save_img,(w,h),interpolation=cv.INTER_NEAREST)
            cv.imwrite(opt.result_dir+img_name[0],save_img)
            # break
