import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from sklearn.metrics import confusion_matrix

def check_dir_exist(dir):
    """create directories"""
    if os.path.exists(dir):
        return
    else:
        names = os.path.split(dir)
        dir = ''
        for name in names:
            dir = os.path.join(dir, name)
            if not os.path.exists(dir):
                try:
                    os.mkdir(dir)
                except:
                    pass
        print('dir', '\'' + dir + '\'', 'is created.')


def cal_Dice(img1, img2):
    shape = img1.shape
    I = 0
    U = 0
    for i in range(shape[0]):
        for j in range(shape[1]):
            if img1[i, j] >= 1 and img2[i, j] >= 1:
                I += 1
            if img1[i, j] >= 1 or img2[i, j] >= 1:
                U += 1
    return 2 * I / (I + U + 1e-5)


def cal_acc(img1, img2):
    shape = img1.shape
    acc = 0
    for i in range(shape[0]):
        for j in range(shape[1]):
            if img1[i, j] == img2[i, j]:
                acc += 1
    return acc / (shape[0] * shape[1])


def cal_miou(img1, img2):
    classnum = img2.max()
    if classnum==0:
        return 0
    iou = np.zeros((int(classnum), 1))
    for i in range(int(classnum)):
        imga = img1 == i + 1
        imgb = img2 == i + 1
        imgi = imga * imgb
        imgu = imga + imgb
        iou[i] = np.sum(imgi) / np.sum(imgu)
    miou = np.mean(iou)
    return miou


def cal_miou_s(img1, img2):
    iou = np.zeros((1, 1))
    for i in range(1):
        imga = img1 == i + 1
        imgb = img2 == i + 1
        imgi = imga * imgb
        imgu = imga + imgb
        iou[i] = np.sum(imgi) / np.sum(imgu)
    miou = np.mean(iou)
    return miou


def make_one_hot(input, shape):
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """
    # 热编码
    result = torch.zeros(shape)
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # print(device)
    # result.to(device=device)
    result.scatter_(1, input.cpu(), 1)
    # print(f"shape={shape}\tresult{result.shape}")
    # result = F.one_hot(input,shape[1])
    return result

"""
功能：
    计算混淆矩阵参数值
参数列表：
    t_labels：真实标签
    p_labels：预测标签
返回值：
    TP,TN,FP,FN
"""

def getConfusionMatrixInfomation(t_labels, p_labels):
    # 计算混淆矩阵
    conf_matrix = confusion_matrix(t_labels, p_labels)
    # print(f"混淆矩阵：\n{conf_matrix}")
    # 计算 TP, TN, FP, FN
    num_classes = len(np.unique(t_labels))
    # 获取对角元素
    TP = np.diag(conf_matrix)

    # 纵向FP
    FP = np.sum(conf_matrix, axis=0) - TP
    # 横向FN
    FN = np.sum(conf_matrix, axis=1) - TP
    TN = []
    for i in range(num_classes):
        temp = np.delete(conf_matrix, i, 0)
        temp = np.delete(temp, i, 1)
        TN.append(np.sum(temp))
    return TP,TN,FP,FN

class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """

    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1).cpu()
        target = target.contiguous().view(target.shape[0], -1).cpu()

        num = torch.sum(torch.mul(predict, target), dim=1) + self.smooth
        den = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

        loss = 1 - num / den

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))


class DiceLoss(nn.Module):
    """Dice loss, need one hot encode input
    Args:
        weight: An array of shape [num_classes,]
        ignore_index: class index to ignore
        predict: A tensor of shape [N, C, *]
        target: A tensor of same shape with predict
        other args pass to BinaryDiceLoss
    Return:
        same as BinaryDiceLoss
    """

    def __init__(self, weight=None, ignore_index=None, **kwargs):
        super(DiceLoss, self).__init__()
        self.kwargs = kwargs
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, predict, target):
        shape = predict.shape
        target = torch.unsqueeze(target, 1)
        # print(f"target={target.shape}")
        target = make_one_hot(target.long(), shape)
        assert predict.shape == target.shape, 'predict & target shape do not match'
        dice = BinaryDiceLoss(**self.kwargs)
        total_loss = 0
        predict = F.softmax(predict, dim=1)

        for i in range(target.shape[1]):
            if i != self.ignore_index:
                dice_loss = dice(predict[:, i], target[:, i])
                if self.weight is not None:
                    assert self.weight.shape[0] == target.shape[1], \
                        'Expect weight shape [{}], get[{}]'.format(target.shape[1], self.weight.shape[0])
                    dice_loss *= self.weights[i]
                total_loss += dice_loss

        return total_loss / target.shape[1]


"""
    函数功能：计算当前图像的联通区域信息
    参数列表：
        img:待处理图像
    返回值：
        num_label,s_sum,c_sum
        当前图像的联通区域个数，面积总和和周长总和
"""


def getConnectInfo(a_test, v_test):
    # 将标签图像分为动脉图像和静脉图像
    a_test[a_test == 1] = 0
    v_test[v_test == 2] = 0
    # 处理当前图像，获得图像中的联通区域和面积
    # 返回值为：联通区域个数，联通区域区别标签图，联通区域的属性（左上角坐标、高度和宽度、面积），中心点坐标
    # 参数列表：待处理图像，联通区域参数，
    a_test = np.uint8(a_test)
    a_num_label, a_label_img, a_stats, a_cent = cv2.connectedComponentsWithStats(a_test, connectivity=8,
                                                                                 ltype=cv2.CV_32S)
    a_s_sum = 0
    a_c_sum = 0
    # 用于循环标签图像中静脉的所有联通区域，计算联通区域的属性值
    # 从1开始循环是因为要跳过背景联通区域
    for i in range(1, a_num_label):
        lab = a_label_img.copy()
        lab[lab != i] = 0
        lab[lab != 0] = 1
        # 二值化
        lab = np.uint8(lab * 255)
        # 计算联通区域的周长信息
        contours, hierarchy = cv2.findContours(lab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 计算第一个轮廓的周长
        perimeter = cv2.arcLength(contours[0], closed=True)
        a_c_sum += perimeter
        a_s_sum += a_stats[i][-1]
    # 处理静脉
    v_test = np.uint8(v_test)
    v_num_label, v_label_img, v_stats, v_cent = cv2.connectedComponentsWithStats(v_test, connectivity=8,
                                                                                 ltype=cv2.CV_32S)
    v_s_sum = 0
    v_c_sum = 0
    # 用于循环标签图像中静脉的所有联通区域，计算联通区域的属性值
    # 从1开始循环是因为要跳过背景联通区域
    for i in range(1, v_num_label):
        lab = v_label_img.copy()
        lab[lab != i] = 0
        lab[lab != 0] = 1
        # 二值化
        lab = np.uint8(lab * 255)
        # 计算联通区域的周长信息
        contours, hierarchy = cv2.findContours(lab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 计算第一个轮廓的周长
        perimeter = cv2.arcLength(contours[0], closed=True)
        v_c_sum += perimeter
        v_s_sum += v_stats[i][-1]
    lab_connect = np.array(
        [a_num_label / 10, a_c_sum / 1000, a_s_sum / 1000, v_num_label / 10, v_c_sum / 1000, v_s_sum / 1000],
        dtype=np.float32)
    return lab_connect


"""
计算联通性损失
参数列表：
    img,预测图像
    lab_connect,标签图像的联通性参数，
    （a脉连通区域个数，a脉联通区域面积，a脉联通区域周长，v脉连通区域个数，v脉联通区域面积，v脉联通区域周长，）
    MSE_Loss,损失函数
"""


def ConnectLoss(test_connect, lab_connect, MSE_Loss=nn.MSELoss()):
    a_num_loss = MSE_Loss(test_connect[:,0], lab_connect[:,0])
    a_c_loss = MSE_Loss(test_connect[:,1], lab_connect[:,1])
    a_s_loss = MSE_Loss(test_connect[:,2], lab_connect[:,2])
    v_num_loss = MSE_Loss(test_connect[:,3], lab_connect[:,3])
    v_c_loss = MSE_Loss(test_connect[:,4], lab_connect[:,4])
    v_s_loss = MSE_Loss(test_connect[:,5], lab_connect[:,5])
    # 计算总的loss
    loss = 2 * (a_num_loss + v_num_loss) + 1.5 * (a_c_loss + a_s_loss + v_c_loss + v_s_loss)
    return loss


"""
计算联通性损失
参数列表：
    pred,预测图像
    label_a,标签图像动脉联通分量个数
    label_v,标签图像静脉联通分量个数
返回值：
    con_loss,联通分量损失值
"""

def Connect_Loss(pred, label_a, label_v, device, MSE_Loss=nn.MSELoss()):
    Loss_CE = nn.CrossEntropyLoss()
    Loss_DSC= DiceLoss()
    # 获取预测标签图像
    pred_argmax = torch.argmax(pred, dim=1)
    pred_argmax = pred_argmax.cpu().detach().numpy()
    # 将标签图像分为动脉图像和静脉图像
    a_pred = pred_argmax.copy()
    v_pred = pred_argmax.copy()
    a_pred[a_pred == 2] = 0
    v_pred[v_pred == 1] = 0
    v_pred[v_pred == 2] = 1
    # 处理当前图像，获得图像中的联通区域和面积
    # 返回值为：联通区域个数，联通区域区别标签图，联通区域的属性（左上角坐标、高度和宽度、面积），中心点坐标
    # 参数列表：待处理图像，联通区域参数，
    a_pred = np.uint8(a_pred)
    a_num, a_l, a_s, a_c = cv2.connectedComponentsWithStats(a_pred, connectivity=8, ltype=cv2.CV_32S)
    v_pred = np.uint8(v_pred)
    v_num, v_l, v_s, v_c = cv2.connectedComponentsWithStats(v_pred, connectivity=8, ltype=cv2.CV_32S)

    # 计算联通分量个数 返回联通区域的三个属性，包括动脉、静脉的联通分量个数，周长和面积
    test_connect = getConnectInfo(pred_argmax[0,:,:,], pred_argmax[0,:,:,]).reshape(1,6)
    for i in range(1,pred_argmax.shape[0]):
        test_connect = np.concatenate([test_connect, getConnectInfo(pred_argmax[0,:,:,],pred_argmax[0,:,:,]).reshape(1,6)])
        # 每50次调整一下连通性的损失权重
        test_connect = torch.tensor(test_connect).to(device=device, dtype=torch.float32)
        return 1


class C_Loss(nn.Module):

    def __init__(self,alpha,beta,device):
        super(C_Loss, self).__init__()
        self.MSE = nn.MSELoss()
        self.beta = beta
        self.alpha = alpha
        self.device = device
    
    def get_connect(self,pred):
        # 将标签图像分为动脉图像和静脉图像
        a_pred = pred.copy()
        v_pred = pred.copy()
        a_pred[a_pred == 2] = 0
        v_pred[v_pred == 1] = 0
        v_pred[v_pred == 2] = 1
        # 处理当前图像，获得图像中的联通区域和面积
        # 返回值为：联通区域个数，联通区域区别标签图，联通区域的属性（左上角坐标、高度和宽度、面积），中心点坐标
        # 参数列表：待处理图像，联通区域参数，
        a_pred = np.uint8(a_pred)
        a_num, a_l, a_s, a_c = cv2.connectedComponentsWithStats(a_pred, connectivity=8, ltype=cv2.CV_32S)
        v_pred = np.uint8(v_pred)
        v_num, v_l, v_s, v_c = cv2.connectedComponentsWithStats(v_pred, connectivity=8, ltype=cv2.CV_32S)
        return a_num,v_num

    def forward(self, pred, lab):
        # 权重归一化
        a = 1/math.sqrt((self.alpha**2+self.beta**2))
        loss_value = 0
        for i,p_l in enumerate(zip(pred,lab)):
            p,l = p_l
            pred_a,pred_v = self.get_connect(p)
            lab_a,lab_v = self.get_connect(l)
            # pred_a,pred_v = torch.tensor(pred_a).to(device=self.device, dtype=torch.float),torch.tensor(pred_v).to(device=self.device, dtype=torch.float)
            # lab_a,lab_v = torch.tensor(lab_a).to(device=self.device, dtype=torch.float),torch.tensor(lab_v).to(device=self.device, dtype=torch.float)
            loss_value += a*math.sqrt(self.alpha*((lab_a-pred_a)/lab_a)**2+self.beta*((lab_v-pred_v)/lab_v)**2)
        loss = loss_value/pred.shape[0]
        return torch.tensor(loss).to(device=self.device, dtype=torch.float)

"""
计算分割指标
"""
def getSegIndex(pred,lab):
    TP, TN, FP, FN = getConfusionMatrixInfomation(lab.flatten(), pred.flatten())
    TN = np.array(TN)

    # 计算Acc相关
    Over_Acc = TP.sum() / (TP.sum() + FN.sum())
    Acc = (TP.sum() + TN.sum()) / (TP.sum() + TN.sum() + FP.sum() + FN.sum())
    Acc_a = TP[1] / (TP[1] + FN[1])
    Acc_v = TP[2] / (TP[2] + FN[2])
    mAcc = (TP / (TP + FN)).mean()

    SP = TN.sum() / (TN.sum() + FP.sum())
    SP_a = TN[1] / (TN[1] + FP[1])
    SP_v = TN[2] / (TN[2] + FP[2])
    mSP = (TN / (TN + FP)).mean()

    # 计算dice系数
    Dice_a = 2 * TP[1] / (2 * TP[1] + FN[1] + FP[1])
    Dice_v = 2 * TP[2] / (2 * TP[2] + FN[2] + FP[2])
    mDice = ((2*TP)/(2*TP+FN+FP)).mean()

    IoU = (TP.sum() / (TP.sum() + FP.sum() + FN.sum()))
    IoU_a = TP[1] / (TP[1] + FN[1] + FP[1])
    IoU_v = TP[2] / (TP[2] + FN[2] + FP[2])
    mIoU = (TP / (TP + FP + FN)).mean()

    return Over_Acc,Acc,Acc_a,Acc_v,mAcc,SP,SP_a,SP_v,mSP,Dice_a,Dice_v,mDice,IoU,IoU_a,IoU_v,mIoU

"""
计算分割指标
"""
def getSegIndexSignal(pred,lab):
    TP, TN, FP, FN = getConfusionMatrixInfomation(lab.flatten(), pred.flatten())
    TN = np.array(TN)

    # 计算Acc相关
    Over_Acc = TP.sum() / (TP.sum() + FN.sum())
    Acc = (TP.sum() + TN.sum()) / (TP.sum() + TN.sum() + FP.sum() + FN.sum())
    Acc_a = TP[1] / (TP[1] + FN[1])
    mAcc = (TP / (TP + FN)).mean()

    SP = TN.sum() / (TN.sum() + FP.sum())
    SP_a = TN[1] / (TN[1] + FP[1])
    mSP = (TN / (TN + FP)).mean()

    # 计算dice系数
    Dice_a = 2 * TP[1] / (2 * TP[1] + FN[1] + FP[1])
    mDice = ((2*TP)/(2*TP+FN+FP)).mean()

    IoU = (TP.sum() / (TP.sum() + FP.sum() + FN.sum()))
    IoU_a = TP[1] / (TP[1] + FN[1] + FP[1])
    mIoU = (TP / (TP + FP + FN)).mean()

    return Over_Acc,Acc,Acc_a,mAcc,SP,SP_a,mSP,Dice_a,mDice,IoU,IoU_a,mIoU

