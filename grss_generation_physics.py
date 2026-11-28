import os,time,argparse, network
import torch
import torch.nn as nn
import torch.optim as optim

from torch.autograd import Variable
from datasets import ImageDataset
from util import Logger
import h5py
import torch.nn.functional as F
import scipy.io
#import to save png image
import matplotlib.pyplot as plt 
import tifffile



#for gdal
#from osgeo import gdal , make sure the sqlite3 and gdal have same version
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=False, default='grss_dfc_2018',  help='')
parser.add_argument('--batch_size', type=int, default=1, help='train batch size')
parser.add_argument('--lib_path', required=False, default='spe_grss_75.mat', help='spectral lib path')
parser.add_argument('--ngf', type=int, default=128)
parser.add_argument('--ndf', type=int, default=128)
parser.add_argument('--crop_size', type=int, default=128, help='crop size')
parser.add_argument('--start_epoch', type=int, default=1, help='number of start training epoch')
parser.add_argument('--lrd_start_epoch', type=int, default=400, help='number of start lr decay epoch')
parser.add_argument('--train_epoch', type=int, default=1800, help='number of train epochs')
parser.add_argument('--D_start_epoch', type=int, default=0, help='start D epoch')
parser.add_argument('--G_iter', type=int, default=3, help='G iters peer D iter')

parser.add_argument('--lrD', type=float, default=0.00001, help='learning rate, default=0.0002')#调学习率，保证初始是 0.0001
parser.add_argument('--lrG', type=float, default=0.0001, help='learning rate, default=0.0002')

parser.add_argument('--G_Decay_epoch', type=int, default=800, help='learning rate decay epoch, default=100')
parser.add_argument('--D_Decay_epoch', type=int, default=800, help='learning rate decay epoch, default=100')
parser.add_argument('--spe_inter_size', type=int, default=16, help='spetral select inter')

parser.add_argument('--L1_lambda', type=float, default=100, help='lambda for L1 loss')
parser.add_argument('--Cos_lambda', type=float, default=1000, help='lambda for cosine loss')
parser.add_argument('--Sam_lambda', type=float, default=100, help='lambda for spectral angle loss')
parser.add_argument('--SpecCorr_lambda', type=float, default=0.4, help='lambda for spectral correlation loss')

parser.add_argument('--spe_lambda', type=float, default=0.8, help='lambda for spectral discriminator loss')
parser.add_argument('--save_epoch', type=int, default=100, help='save model each save_epoch')
parser.add_argument('--beta1', type=float, default=0.9, help='beta1 for Adam optimizer')#0.5
parser.add_argument('--beta2', type=float, default=0.999, help='beta2 for Adam optimizer')
parser.add_argument('--save_root', required=False, default='results', help='results save path')
opt = parser.parse_args()#解析参数
print(opt)#显示参数

# 创建结果保存路径
root = opt.dataset + '_' + opt.save_root + '/'
model_root=root + 'model/'
model = opt.dataset + '_'
if not os.path.isdir(root):
    os.mkdir(root)
if not os.path.isdir(model_root):
    os.mkdir(model_root)

train_dataset = ImageDataset('data/'+opt.dataset+'/train',opt.crop_size)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True)


#lambda parameter
lambda_mf = 1.0
# Convert methane spectrum to a PyTorch tensor
#2109,2310,2350
#8 bands - 460, 550, 640,2004, 2109, 2310, 2350, 2360
methane_spectra = [0.9810,	0.9901,	0.9931,	0.9302,	0.9072,	0.1566,	0.2719,	0.2524] # all 8 bands including rgb in order
methane_spectrum = torch.tensor(methane_spectra, dtype=torch.float32).cuda()  # Shape: (8,)
sand_spectrum = torch.tensor([0.1623,	0.2180,	0.2525,	0.3245,	0.3773,	0.3668,	0.3515,	0.3491], dtype=torch.float32).cuda()  # Shape: (8,)
desert_varnish_spectrum = torch.tensor([0.0530,	0.0613,	0.0720,	0.2036,	0.2296,	0.2006,	0.1948,	0.1956], dtype=torch.float32).cuda()  # Shape: (8,)
concrete_road_spectrum = torch.tensor([0.2292,	0.2862,	0.3133,	0.3248,	0.3448,	0.3239,	0.3132,	0.3139], dtype=torch.float32).cuda()  # Shape: (8,)
asphalt_road_spectrum = torch.tensor([0.0702,	0.0856,	0.1014,	0.2155,	0.2244,	0.1869,	0.1844,	0.1865], dtype=torch.float32).cuda()  # Shape: (8,)
sheet_metal_spectrum = torch.tensor([0.0932,	0.0886,	0.0796,	0.1207,	0.1226,	0.1238,	0.1242,	0.1241], dtype=torch.float32).cuda()  # Shape: (8,)
painted_aluminium_spectrum = torch.tensor([0.4710,	0.5233,	0.5190,	0.2907,	0.2914,	0.2373,	0.2444,	0.2460], dtype=torch.float32).cuda()  # Shape: (8,)
roof_spectrum = torch.tensor([0.0381,	0.0391,	0.0413,	0.1417,	0.1248,	0.0914,	0.0925,	0.0950], dtype=torch.float32).cuda()  # Shape: (8,)
water_spectrum = torch.tensor([0.1574,	0.1722,	0.1568,	0.0050,	0.0050,	0.0050,	0.0050,	0.0051  ], dtype=torch.float32).cuda()  # Shape: (8,)
black_brush_spectrum = torch.tensor([0.0405,	0.0858,	0.0557,	0.0361,	0.0558,	0.0552,	0.0438,	0.0427], dtype=torch.float32).cuda()  # Shape: (8,)
juniper_spectrum = torch.tensor([0.0785,	0.1464,	0.1172,	0.0664,	0.0926,	0.0716,	0.0648,	0.0605], dtype=torch.float32).cuda()  # Shape: (8,)
# data = h5py.File(opt.lib_path)
# spe_lib = torch.tensor(data['spe_grss']).float().cuda()

#for new spectral lib
data = scipy.io.loadmat(opt.lib_path)
spe_lib = torch.tensor(data['spe_grss'].T).float().cuda()

num_class = spe_lib.size()[1]
print('spectral lib shape:',spe_lib.size())
print('num_class:',num_class)

fixed_multi, fixed_hyper = train_loader.__iter__().__next__()
multi_channel=fixed_multi.size()[1]
hyper_channel=fixed_hyper.size()[1]
input_nc=hyper_channel+multi_channel

#compute image statistics
def compute_background_stats(real_imgs):
    """
    Compute the mean and inverse covariance matrix for the background.
    """
    N, C, H, W = real_imgs.shape
    img_reshaped = real_imgs.permute(0, 2, 3, 1).reshape(-1, C)  # (N*H*W, C)

    # Compute mean and covariance
    background_mean = torch.mean(img_reshaped, dim=0)  # (C,)
    background_cov = torch.cov(img_reshaped.T)  # (C, C)

    # Move the covariance matrix to the same device as real_imgs
    device = real_imgs.device
    background_cov = background_cov.to(device)
    
    # Use the same device for the identity matrix
    eye = torch.eye(C, device=device)
    
    # Regularization for numerical stability
    background_cov_inv = torch.linalg.inv(background_cov + 1e-6 * eye)

    return background_mean, background_cov_inv


# def compute_matched_filter(img, background_mean, background_cov_inv, target_spectrum):
#     """
#     Compute the Matched Filter (MF) response for a hyperspectral image.

#     :param img: (B, C, H, W) Hyperspectral image tensor.
#     :param background_mean: (C,) Mean spectrum of background.
#     :param background_cov_inv: (C, C) Inverse covariance matrix of background.
#     :param target_spectrum: (C,) Methane spectral signature.
#     :return: (B, H, W) Matched Filter response map.
#     """
#     B, C, H, W = img.shape  # (Batch, Spectral Bands, Height, Width)

#     # Reshape image from (B, C, H, W) to (B, H*W, C)
#     img_reshaped = img.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, H*W, C)

#     # Compute mean-centered data
#     x_centered = img_reshaped - background_mean  # (B, H*W, C)
#     target_centered = target_spectrum - background_mean  # (C,)

#     # Compute Matched Filter response
#     mf_response = torch.einsum('bpc,cc,c->bp', x_centered, background_cov_inv, target_centered)

#     # Reshape back to (B, H, W)
#     return mf_response.view(B, H, W)



# # Matched Filter Loss
# def matched_filter_loss(gen_img, real_img, background_mean, background_cov_inv, methane_spectrum):
#     mf_real = compute_matched_filter(real_img, background_mean, background_cov_inv, methane_spectrum)
#     mf_gen = compute_matched_filter(gen_img, background_mean, background_cov_inv, methane_spectrum)
#     return F.mse_loss(mf_gen, mf_real)

def compute_matched_filter(img, background_mean, background_cov_inv, target_spectrum):
    """
    Compute the Matched Filter (MF) response for a hyperspectral image.

    :param img: (B, C, H, W) Hyperspectral image tensor.
    :param background_mean: (C,) Mean spectrum of background.
    :param background_cov_inv: (C, C) Inverse covariance matrix of background.
    :param target_spectrum: (C,) Methane spectral signature.
    :return: (B, H, W) Matched Filter response map.
    """
    B, C, H, W = img.shape  # (Batch, Spectral Bands, Height, Width)

    # Reshape image from (B, C, H, W) to (B, H*W, C)
    img_reshaped = img.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, H*W, C)

    # Compute mean-centered data
    x_centered = img_reshaped - background_mean  # (B, H*W, C)
    target_centered = target_spectrum - background_mean  # (C,)

    # Compute numerator of matched filter: (x - mu)^T * Sigma^-1 * (s - mu)
    mf_response = torch.einsum('bpc,cc,c->bp', x_centered, background_cov_inv, target_centered)

    # ---- NEW: Add standard MF normalization factor ----
    # denominator = (s - mu)^T * Sigma^-1 * (s - mu)
    denom = torch.einsum('c,cc,c->', target_centered, background_cov_inv, target_centered)
    denom = denom + 1e-12  # for numerical stability
    mf_response = mf_response / denom
    # ---------------------------------------------------

    # Reshape back to (B, H, W)
    return mf_response.view(B, H, W)


def matched_filter_loss(gen_img, real_img, background_mean, background_cov_inv, methane_spectrum):
    """
    Matched Filter loss:
    Mean Squared Error between the MF responses of the real vs. generated images.
    """
    mf_real = compute_matched_filter(real_img, background_mean, background_cov_inv, methane_spectrum)
    mf_gen = compute_matched_filter(gen_img, background_mean, background_cov_inv, methane_spectrum)
    return F.mse_loss(mf_gen, mf_real)

# Compute background stats from the dataset (before training starts)
#background_mean, background_cov_inv = compute_background_stats(next(iter(train_loader))[1])  # Using real HSI batch
#print size of background_mean and background_cov_inv
# print('background_mean:',background_mean.size())
# print('background_cov_inv:',background_cov_inv.size())

#spectral angle loss(SAM)
def spectral_angle_loss(pred, target):
    """
    Computes the mean spectral angle loss in radians.
    Args:
        pred (Tensor): (B, C, H, W)
        target (Tensor): (B, C, H, W)
    Returns:
        Scalar spectral angle loss.
    """
    B, C, H, W = pred.shape
    pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, C)
    target_flat = target.permute(0, 2, 3, 1).reshape(-1, C)

    dot_product = torch.sum(pred_flat * target_flat, dim=1)
    pred_norm = torch.norm(pred_flat, dim=1)
    target_norm = torch.norm(target_flat, dim=1)

    cos_theta = dot_product / (pred_norm * target_norm + 1e-8)
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)  # avoid NaNs
    angle = torch.acos(cos_theta)

    return torch.mean(angle)

def spectral_corr_loss(pred, target, eps=1e-8):
    # pred, target: [B, C, H, W]
    B, C, H, W = pred.shape

    pred_flat = pred.view(B, C, -1)  # [B, C, H*W]
    target_flat = target.view(B, C, -1)

    pred_mean = pred_flat.mean(dim=2, keepdim=True)
    target_mean = target_flat.mean(dim=2, keepdim=True)

    pred_centered = pred_flat - pred_mean
    target_centered = target_flat - target_mean

    numerator = torch.sum(pred_centered * target_centered, dim=2)
    denominator = torch.sqrt(
        torch.sum(pred_centered ** 2, dim=2) * torch.sum(target_centered ** 2, dim=2) + eps
    )

    corr = numerator / (denominator + eps)  # [B, C]
    mean_corr = torch.mean(corr)  # scalar

    return 1 - mean_corr

# Add realistic AVIRIS-NG-like Gaussian noise


def add_bandwise_noise(hsi, snr_db_list):
    """
    Adds per-band zero-mean Gaussian noise to hyperspectral image using SNR values (in dB).
    
    Args:
        hsi (Tensor): (B, C, H, W) tensor representing the hyperspectral image.
        snr_db_list (list of float): Length-C list with SNR in decibels for each channel.
    
    Returns:
        Tensor: Noisy hyperspectral image (B, C, H, W)
    """
    B, C, H, W = hsi.shape
    assert C == len(snr_db_list), "Length of SNR list must match number of channels"

    noisy_hsi = hsi.clone()
    for i in range(C):
        band = hsi[:, i, :, :]
        signal_power = torch.mean(band ** 2)

        snr_linear = 10 ** (snr_db_list[i] / 10)
        noise_power = signal_power / snr_linear
        std = torch.sqrt(noise_power + 1e-12)  # numerical stability

        noise = torch.normal(mean=0.0, std=std.item(), size=band.shape).to(hsi.device)
        noisy_hsi[:, i, :, :] += noise

    return noisy_hsi


# network
G = network.generator(network.ResBlock,opt.ngf, multi_channel,num_class)#生成器是一个编解码Unet，kernel_d=ngf

D_spa = network.con_discriminator(opt.ndf, input_nc)
D_spe =network.spe_discriminator(hyper_channel,opt.spe_inter_size,2*opt.ndf)

G.weight_init(mean=0.0, std=0.02)
D_spa.weight_init(mean=0.0, std=0.02)
D_spe.weight_init(mean=0.0, std=0.02)
G.cuda()
D_spa.cuda()
D_spe.cuda()

G.train()
D_spa.train()
D_spe.train()

# loss
BCE_loss = nn.BCELoss().cuda()
L1_loss = nn.L1Loss().cuda()
Cos_loss= nn.CosineSimilarity(dim=1).cuda()

# Adam optimizer
G_optimizer = optim.Adam([{'params':G.parameters(),'initial_lr':0.0001}],lr=opt.lrG, betas=(opt.beta1, opt.beta2))
D_spa_optimizer = optim.Adam([{'params':D_spa.parameters(),'initial_lr':0.00001}], lr=opt.lrD, betas=(opt.beta1, opt.beta2))
D_spe_optimizer = optim.Adam([{'params':D_spe.parameters(),'initial_lr':0.00001}], lr=opt.lrD, betas=(opt.beta1, opt.beta2))

G_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(G_optimizer, T_max=opt.G_Decay_epoch,eta_min=0.0000001,last_epoch=-1)
D_spa_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(D_spa_optimizer, T_max=opt.D_Decay_epoch,eta_min=0.0000001,last_epoch=-1)
D_spe_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(D_spe_optimizer, T_max=opt.D_Decay_epoch,eta_min=0.0000001,last_epoch=-1)

#判断是否存在初始模型
# G_dir = os.path.join(model_root, 'generator_param_' + str(opt.start_epoch) + '.pth')
# if opt.start_epoch <= opt.D_start_epoch:
#     if os.path.exists(G_dir):
#         G.load_state_dict(torch.load(G_dir))
#         start_epoch = opt.start_epoch
#         print('load successful!')
#     else:
#         start_epoch=0
#         print('load failed, training from initial!')
# else:
#     D_spa_dir = os.path.join(model_root, 'discriminator_spa_param_' + str(opt.start_epoch) + '.pth')
#     D_spe_dir = os.path.join(model_root, 'discriminator_spe_param_' + str(opt.start_epoch) + '.pth')
#     if os.path.exists(G_dir) and os.path.exists(D_spa_dir) and os.path.exists(D_spe_dir):
#         G.load_state_dict(torch.load(G_dir))
#         D_spa.load_state_dict(torch.load(D_spa_dir))
#         D_spe.load_state_dict(torch.load(D_spe_dir))
#         start_epoch =opt.start_epoch
#         print('load successful!')
#     else:
#         start_epoch = 0
#         print('load failed, training from initial!')

# print('training start!')

# Load models from checkpoint at opt.start_epoch (e.g., 1000)
G_dir = os.path.join(model_root, f'generator_param_{opt.start_epoch}.pth')
D_spa_dir = os.path.join(model_root, f'discriminator_spa_param_{opt.start_epoch}.pth')
D_spe_dir = os.path.join(model_root, f'discriminator_spe_param_{opt.start_epoch}.pth')

loaded_all = True

if os.path.exists(G_dir):
    G.load_state_dict(torch.load(G_dir))
    print(f'✅ Loaded generator from epoch {opt.start_epoch}')
else:
    print(f'❌ Generator model not found at epoch {opt.start_epoch}')
    loaded_all = False

if os.path.exists(D_spa_dir):
    D_spa.load_state_dict(torch.load(D_spa_dir))
    print(f'✅ Loaded discriminator_spa from epoch {opt.start_epoch}')
else:
    print(f'⚠️ Discriminator spa model not found at epoch {opt.start_epoch}')
    loaded_all = False

if os.path.exists(D_spe_dir):
    D_spe.load_state_dict(torch.load(D_spe_dir))
    print(f'✅ Loaded discriminator_spe from epoch {opt.start_epoch}')
else:
    print(f'⚠️ Discriminator spe model not found at epoch {opt.start_epoch}')
    loaded_all = False

if loaded_all:
    start_epoch = opt.start_epoch
    print(f'✅ All models loaded. Resuming training from epoch {start_epoch + 1}')
else:
    start_epoch = 0
    print(f'⚠️ Incomplete checkpoint. Starting training from scratch.')

print('training start!')


#logger = Logger(opt.train_epoch, len(train_loader))
logger = Logger(opt.train_epoch, len(train_loader), start_epoch=start_epoch)

num_iters=0

for epoch in range(start_epoch+1,opt.train_epoch):


    num_iter = 0
        
    
    # If we're at an epoch where we want to save images, prepare the save directory.
    if epoch % 10 == 0:
        base_save_path = os.path.join('images', str(epoch))
        
        os.makedirs(base_save_path, exist_ok=True)
    for x_, y_ in train_loader:

        x_, y_ = Variable(x_.cuda()), Variable(y_.cuda())

         # Compute background statistics for the current real HSI image batch
        background_mean, background_cov_inv = compute_background_stats(y_)
        pos,brightness = G(x_)
        abundance = F.softmax(pos)
        print(y_.shape)
        print(abundance.size())
        print(spe_lib.size())
        # G_result = brightness * \
        #            torch.matmul(spe_lib, torch.reshape(abundance.permute(1, 0, 2, 3),(abundance.shape[1], -1))).\
        #                reshape(y_.shape[1],y_.shape[0], y_.shape[2], y_.shape[3]).permute( 1, 0, 2, 3)
        G_result = torch.matmul(spe_lib, torch.reshape(abundance.permute(1, 0, 2, 3),(abundance.shape[1], -1))).\
                       reshape(y_.shape[1],y_.shape[0], y_.shape[2], y_.shape[3]).permute( 1, 0, 2, 3)
        
        # SNRs from AVIRIS-NG specs (conservative field-use values): noise levels for each band
        snr_db_list = [45, 45, 45, 38, 35, 35, 33, 33]  # 3 RGB + 5 SWIR

        # After mixing model (linear mixing or GAN output)
        G_result = add_bandwise_noise(G_result, snr_db_list)

        # train generator G
        G.zero_grad()#生成器梯度置0
        G_L1_loss = L1_loss(G_result, y_)
        G_cos_loss = 1 - torch.mean(Cos_loss(G_result, y_))
        methane_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, methane_spectrum)
        sand_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, sand_spectrum)
        desert_varnish_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, desert_varnish_spectrum)
        concrete_road_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, concrete_road_spectrum)
        asphalt_road_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, asphalt_road_spectrum)
        sheet_metal_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, sheet_metal_spectrum)  
        painted_aluminium_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, painted_aluminium_spectrum)
        roof_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, roof_spectrum)
        water_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, water_spectrum)
        black_brush_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, black_brush_spectrum)
        juniper_mf_loss = matched_filter_loss(G_result, y_, background_mean, background_cov_inv, juniper_spectrum)
        mf_loss = methane_mf_loss + sand_mf_loss + desert_varnish_mf_loss + concrete_road_mf_loss + asphalt_road_mf_loss + sheet_metal_mf_loss + painted_aluminium_mf_loss + roof_mf_loss + water_mf_loss + black_brush_mf_loss + juniper_mf_loss
        print("MF LOSS----->>>>>", mf_loss)
        sam_loss = spectral_angle_loss(G_result, y_)
        spec_corr_loss_val = spectral_corr_loss(G_result, y_)


        if epoch > opt.D_start_epoch:
            # train discriminator D
            D_spa.zero_grad()
            D_spe.zero_grad()

            D_real_result = D_spa(x_, y_).squeeze()
            pre_real, pre_result = D_spe(y_, G_result)
            D_pre_result = D_spa(x_, G_result).squeeze()

            D_spa_real_loss = BCE_loss(D_real_result, Variable(torch.ones(D_pre_result.size()).cuda()))  # 真实数据的loss，希望判定真实数据为真实的概率是1，因此概率与1比
            D_spa_fake_loss = BCE_loss(D_pre_result, Variable(torch.zeros(D_pre_result.size()).cuda()))
            D_spa_loss = (D_spa_real_loss + D_spa_fake_loss) * 0.5

            D_spe_real_loss = BCE_loss(pre_real, Variable(torch.ones(pre_real.size()).cuda()))
            D_spe_fake_loss = BCE_loss(pre_result, Variable(torch.zeros(pre_real.size()).cuda()))
            D_spe_loss = (D_spe_real_loss + D_spe_fake_loss) * 0.5

            D_loss = D_spa_loss + opt.spe_lambda * D_spe_loss
            if (num_iter % opt.G_iter == 0):
                D_loss.backward(retain_graph=True)  # loss反传
                D_spa_optimizer.step()  # 优化
                D_spe_optimizer.step()  # 优化
                pre_real, pre_result = D_spe(y_, G_result)
                D_pre_result = D_spa(x_, G_result).squeeze()
            G_spa_loss = BCE_loss(D_pre_result, Variable(torch.ones(D_pre_result.size()).cuda()))
            G_spe_loss = BCE_loss(pre_result, Variable(torch.ones(pre_result.size()).cuda()))

           # G_train_loss = G_spa_loss + opt.spe_lambda * G_spe_loss + opt.L1_lambda * G_L1_loss + opt.Cos_lambda * G_cos_loss + lambda_mf * mf_loss
            #G_train_loss = opt.L1_lambda * G_L1_loss + opt.Cos_lambda * G_cos_loss + lambda_mf * mf_loss + opt.Sam_lambda * sam_loss # removed both spatial and spectral loss
            G_train_loss = (
    opt.L1_lambda * G_L1_loss +
    opt.Cos_lambda * G_cos_loss +
    lambda_mf * mf_loss +
    opt.Sam_lambda * sam_loss +
    opt.SpecCorr_lambda * spec_corr_loss_val
)


        else:  # 不训D，只训G
            G_train_loss = opt.L1_lambda * G_L1_loss + opt.Cos_lambda * G_cos_loss + lambda_mf * mf_loss + opt.Sam_lambda * sam_loss
            G_spa_loss = torch.zeros([1])
            G_spe_loss = torch.zeros([1])
            D_spa_loss = torch.zeros([1])
            D_spe_loss = torch.zeros([1])
            D_spa_real_loss = torch.zeros([1])
            D_spe_real_loss = torch.zeros([1])
            D_spa_fake_loss = torch.zeros([1])
            D_spe_fake_loss = torch.zeros([1])
            D_loss = torch.zeros([1])

        G_train_loss.backward()
        # nn.utils.clip_grad_norm_(G.parameters(),max_norm=1)
        G_optimizer.step()


        num_iter += 1
        num_iters += 1

        logger.log({'D_spa_real_loss': D_spa_real_loss,'D_spa_fake_loss': D_spa_fake_loss, 'D_spa_loss': D_spa_loss,
                    'D_spe_real_loss': D_spe_real_loss,'D_spe_fake_loss': D_spe_fake_loss,'D_spe_loss': D_spe_loss,
                    'D_loss':D_loss,
                    'G_L1_loss': G_L1_loss,'G_cos_loss':G_cos_loss,'G_spe_loss': G_spe_loss,'G_spa_loss': G_spa_loss,
                    'G_train_loss': G_train_loss,
                    'Methane_Matched filter_loss_ methane': methane_mf_loss,
                    'Matched Filter Loss': mf_loss,
                    'SAM_Loss': sam_loss,
                    'SpectralCorrelationLoss': spec_corr_loss_val
                    },
                   images={'MSI': x_, 'real_HSI': y_, 'fake_HSI': G_result})

        #save image
        # If it's one of the saving epochs, save the fake image from this iteration
        # if epoch % 10 == 0:
        #     fake_filename = os.path.join(base_save_path, f'fake_HSI_{num_iter}.tif')
        #     tifffile.imwrite(fake_filename, G_result.detach().cpu().numpy())


            
            


            

        if epoch > opt.lrd_start_epoch:
            G_scheduler.step()
            if (epoch > opt.D_start_epoch):
                D_spe_scheduler.step()
                D_spa_scheduler.step()

    if (epoch % opt.save_epoch ==0): #and (epoch>0):
        if epoch > opt.D_start_epoch:
            torch.save(D_spa.state_dict(), model_root + 'discriminator_spa_param_' + str(epoch) + '.pth')
            torch.save(D_spe.state_dict(), model_root + 'discriminator_spe_param_' + str(epoch) + '.pth')

        torch.save(G.state_dict(), model_root + 'generator_param_'+str(epoch)+'.pth')



