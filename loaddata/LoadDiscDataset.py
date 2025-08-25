# -*- coding:utf-8 -*-
import os
import numpy as np
from torch.utils.data.dataset import Dataset
from torchvision import transforms
import imgaug.augmenters as iaa
from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import torch
from PIL import Image
import cv2 as cv
from torchvision.utils import save_image

class LoadDiscDataset(Dataset):
    def __init__(self, img_path, lab_path, is_aug=True):
        self.img_paths = []
        self.lab_paths = []
        self.img_names = []
        self.transforms1 = transforms.Compose([
            transforms.ToTensor()
        ])
        self.is_aug = is_aug
        # 数据增强，随机选择0-3个增强模式
        self.seq = iaa.SomeOf((0,2),[
                    iaa.Affine(rotate=(0, 90), mode="constant"),  # 旋转
                    iaa.Affine(rotate=(0, 90), mode="constant"),  # 旋转
                    iaa.Fliplr(0.5),  # 水平翻转
                    iaa.Flipud(0.5),  # 垂直翻转
                    iaa.GaussianBlur(sigma=(0, 1.5)),
                    iaa.Sharpen(alpha=(0, 0.3), lightness=(0.9, 1.1)),
                    iaa.LinearContrast((0.75, 1.5), per_channel=True),
                    iaa.AdditiveGaussianNoise(loc=0, scale=(0.0, 0.05 * 255), per_channel=0.5),
                    iaa.Multiply((0.8, 1.2), per_channel=0.2),
                    ],random_order=True)
        for image_name in os.listdir(img_path):
            # if image_name.find(dataset_name)!=-1:
                # continue
            self.img_paths.append(os.path.join(img_path,image_name))
            self.img_names.append(os.path.join(image_name))
            self.lab_paths.append(os.path.join(lab_path,image_name))
        # 打乱数据集
        random_index = np.random.permutation(len(self.img_names))
        self.img_paths = np.array(self.img_paths)[random_index]
        self.img_names = np.array(self.img_names)[random_index]
        self.lab_paths = np.array(self.lab_paths)[random_index]
    
    def __getitem__(self, index):
        img = Image.open(self.img_paths[index]).convert('RGB')
        lab = Image.open(self.lab_paths[index]).convert('L')
        w,h = img.size
        # img = self.resize_and_pad(img, target_size=(768, 512))
        # lab = self.resize_and_pad(lab, target_size=(768, 512),is_mask=True)

        img = img.resize((768, 768))
        lab = lab.resize((768, 768))
        img = np.array(img)
        lab = np.array(lab)
        lab[lab<=128]=0
        lab[lab>128]=1
        if self.is_aug:
            segmap = SegmentationMapsOnImage(lab, shape=lab.shape)
            img, lab = self.seq(image=img, segmentation_maps=segmap)
            lab = lab.draw(size=lab.shape[:2])[0]
            lab = cv.cvtColor(lab,cv.COLOR_BGR2GRAY)
            if len(np.unique(lab).tolist())==2:
                b,a = np.unique(lab)
                lab[lab==b]=0
                lab[lab==a]=1
            elif len(np.unique(lab).tolist())==1:
                b = np.unique(lab)
                lab[lab==b]=0
        
        img = self.transforms1(img.copy())
        # transforms1转为0-1的浮点数，标签强度减弱
        lab = torch.from_numpy(np.ascontiguousarray(lab.copy()).astype(np.float32))
        return img, lab, w,h,self.img_names[index]

    def __len__(self):
        return len(self.img_paths)
    
    def resize_and_pad(self, image, target_size=(768, 512), is_mask=False):
        """
        将图像等比缩放并填充到指定大小

        参数:
            image: PIL.Image 对象（图像或 mask）
            target_size: 输出尺寸，如 (786, 512)
            is_mask: 是否是分割标签，决定插值方式

        返回:
            result: 目标大小的 PIL.Image 对象
        """
        target_w, target_h = target_size
        w, h = image.size
        # 等比缩放
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        # 选择插值方式
        resample = Image.NEAREST if is_mask else Image.BILINEAR
        resized = image.resize((new_w, new_h), resample=resample)
        # 创建空图（黑色填充）
        if is_mask:
            new_image = Image.new("L", (target_w, target_h), 0)  # mask：单通道
        else:
            new_image = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        # 将 resized 图像粘贴到中央
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        new_image.paste(resized, (paste_x, paste_y))
        return new_image

if __name__== "__main__":
    img_path = "datasets/All_Optic_Disk/images/"
    lab_path = "datasets/All_Optic_Disk/labels/"

    train_dataset = LoadDiscDataset(img_path=img_path, lab_path=lab_path, is_aug=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4, shuffle=False, num_workers=4)

    for j, (img, lab, img_name) in enumerate(train_loader):
        save_image(img,"img_"+img_name[0])
        save_image(lab.unsqueeze(1),"lab_"+img_name[0])
        break