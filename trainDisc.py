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
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--Epochs', type=int, default=200)
    parser.add_argument('--numbers', type=int, default=1)
    # unetpp;imffnet；igavnet;
    parser.add_argument('--model_name', type=str, default="attunet")
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    # data option
    parser.add_argument('--img_path', type=str, default="datasets/All_Optic_Disk/images/")
    parser.add_argument('--lab_path', type=str, default="datasets/All_Optic_Disk/labels/")
    parser.add_argument('--result_dir', type=str, default='results/Disc/')
    opt = parser.parse_args()

    if not os.path.exists(opt.result_dir): os.mkdir(opt.result_dir)
    print_options(parser, opt)

    """ dataset and dataloader """
    train_dataset = LoadDiscDataset(img_path=opt.img_path,lab_path=opt.lab_path,is_aug=True)
    train_num = train_dataset.__len__()
    train_subset = torch.utils.data.Subset(train_dataset, range(0,train_num-int(train_num*0.1)))
    val_subset = torch.utils.data.Subset(train_dataset, range(train_num-int(train_num*0.1),train_num))

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=opt.batch_size, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_subset, batch_size=opt.batch_size, shuffle=False, num_workers=4)
    print(len(train_loader),len(val_loader))

    """ device configuration """
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'
        # select model name
    if opt.model_name=="attunet":
        model = AttUNet(in_channels=3, n_classes=2, channels=128)
    """set loss function"""
    Loss_CE = nn.CrossEntropyLoss()
    Loss_DSC = DiceLoss()
    print_network(model, opt)
    """model init or load checkpoint"""
    
    model.load_state_dict(torch.load('results/Disc/best.pt'))

    """ optimizer and scheduler """
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999))

    # setting learing scheduler
    cosineScheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=opt.Epochs,
        eta_min=opt.weight_decay)
    
    """ training part """
    model = model.to(device)
    Loss_CE = Loss_CE.to(device)
    Loss_DSC = Loss_DSC.to(device)

    # best model pth
    best_valid_miou=0.0
    for e in range(opt.Epochs):
        with tqdm(total= len(train_loader)*opt.numbers) as _tqdm:
            _tqdm.set_description('epoch: {}/{}'.format(e + 1, opt.Epochs))
            model.train()
            loss_sum = 0
            for i in range(opt.numbers):
                for j, (img, lab, img_name) in enumerate(train_loader):
                    img = img.to(device)
                    lab = lab.to(device, dtype=torch.long)

                    out = model(img)

                    full_loss = Loss_CE(out,lab)+0.6*Loss_DSC(out,lab)

                    optimizer.zero_grad()
                    full_loss.backward()
                    optimizer.step()
                    loss_sum += full_loss.item()
                    _tqdm.update(1)
            l = loss_sum/(len(train_loader)*opt.numbers)
        cosineScheduler.step()
        with torch.no_grad():
            model.eval()
            if e%opt.Epochs==0 and e%9==0:
                temp = '{:.6f}'.format(l)
                torch.save(model.state_dict(),os.path.join(opt.result_dir,str(e)+'_'+str(temp)+'.pt'))
            val_miou_sum = 0
            pbar = tqdm(enumerate(BackgroundGenerator(val_loader)), total=len(val_loader))
            for j, (img, lab, img_name) in pbar:
                img = img.to(device)
                lab = lab.to(device, dtype=torch.long).squeeze(1).cpu().detach().numpy()

                out = model(img)
                pred = torch.argmax(out,dim=1)
                pred = pred.squeeze(1).cpu().detach().numpy()
                val_miou_sum += cal_miou(pred, lab)
            save_image(img[0],opt.result_dir+"result/"+str(e)+"_img.png")
            cv.imwrite(opt.result_dir+"result/"+str(e)+"_pred.png",np.uint8(pred[0]*255))
            cv.imwrite(opt.result_dir+"result/"+str(e)+"_lab.png",np.uint8(lab[0]*255))
            val_miou = val_miou_sum / (len(val_loader))
            print("Step:{},loss:{}\tValid_mIoU:{}".format(e,l,val_miou))
            # save best model
            if val_miou > best_valid_miou:
                torch.save(model.state_dict(),os.path.join(opt.result_dir,'best.pt'))
                best_valid_miou = val_miou
                print("save best model!")
