# import torch, network, argparse, os
# import torch.nn.functional as F
# import scipy.io as scio
# from util import Cal
# from datasets import ImageDataset
# from osgeo import gdal
# import h5py
# import scipy.io
# import numpy as np

# def write_img(filename, im_data):#im_geotrans, im_proj,

#     if 'int8' in im_data.dtype.name:
#         datatype = gdal.GDT_Byte
#     elif 'int16' in im_data.dtype.name:
#         datatype = gdal.GDT_UInt16
#     else:
#         datatype = gdal.GDT_Float32


#     if len(im_data.shape) == 3:
#         im_bands, im_height, im_width = im_data.shape
#     else:
#         im_bands, (im_height, im_width) = 1, im_data.shape


#     driver = gdal.GetDriverByName("GTiff")
#     dataset = driver.Create(filename, im_width, im_height, im_bands, datatype)

#     if im_bands == 1:
#         dataset.GetRasterBand(1).WriteArray(im_data)
#     else:
#         for i in range(im_bands):
#             dataset.GetRasterBand(i + 1).WriteArray(im_data[i])
#     del dataset


# if __name__=='__main__':

#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataset', required=False, default='grss_dfc_2018',  help='')
#     parser.add_argument('--lib_path', required=False, default='spe_grss_75.mat', help='spectral lib path')
#     parser.add_argument('--ngf', type=int, default=128)
#     parser.add_argument('--input_size', type=int, default=256, help='input size')
#     parser.add_argument('--model_epoch', default='1400', help='Which model to test?')
#     parser.add_argument('--test_flag', default='test_mini',help='train or test_mini')
#     parser.add_argument('--abun_flag', default=True, help='save abundance mat')
#     parser.add_argument('--cal_performance', default=True, help='cal performance?')
#     opt = parser.parse_args()
#     print(opt)

#     test_dataset = ImageDataset('./data/'+opt.dataset+'/'+opt.test_flag ,opt.input_size)
#     test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

#     save_root= opt.dataset + '_results/test_results_'+ opt.model_epoch

#     if not os.path.isdir(save_root):
#         os.mkdir(save_root)
#     save_dir= save_root+'/'+opt.test_flag
#     if not os.path.isdir(save_dir):
#         os.mkdir(save_dir)

#     # data = h5py.File(opt.lib_path)
#     # spe_lib = torch.tensor(data['spe_grss']).float().cuda()
#     #for new spectral lib
#     data = scipy.io.loadmat(opt.lib_path)
#     spe_lib = torch.tensor(data['spe_grss'].T).float().cuda()
#     num_class = spe_lib.size()[1]

#     fixed_multi, fixed_hyper = test_loader.__iter__().__next__()
#     multi_channel=fixed_multi.size()[1]
#     hyper_channel=fixed_hyper.size()[1]
#     input_nc=multi_channel+hyper_channel

#     G = network.generator(network.ResBlock, opt.ngf, multi_channel, num_class)
#     G.cuda()

#     G_path = opt.dataset + '_results/model/' + 'generator_param_' + opt.model_epoch + '.pth'
#     checkpoint=torch.load(G_path)
#     G.load_state_dict(checkpoint)
#     # G.eval()
#     if opt.cal_performance:
#         cal_performance=Cal(65535)
#         sum_ssim=0
#         sum_psnr=0
#         sum_sam=0
#         sum_rmse=0
#         sum_mrae=0
#         f = open(save_dir + '/performance.txt', 'w')
#     # network
#     n = 0
#     print('test start!')
#     for x_, y_ in test_loader:
#         with torch.no_grad():
#             x_ = x_.cuda()
#         s = test_loader.dataset.multi_path[n][0:-4]
#         pos,brightness = G(x_)
#         abundance=F.softmax(pos,dim=1)
#         if opt.abun_flag:
#             abun=abundance[0].cpu().detach().numpy()
#             bright=brightness[0].cpu().detach().squeeze().numpy()
#             scio.savemat(save_dir+'/'+s+'_abundance.mat', {'abundance': abun,'bright':bright,})
#         pre_img=brightness * torch.matmul(spe_lib,torch.reshape(abundance[0],(abundance.shape[1],-1))).reshape(y_.shape)
#          # save hyper
#         hyper_image = (pre_img[0].cpu().detach().numpy() * 4095).astype('uint16')  # chw
#         path = save_dir + '/' + s + '.tif'
#         write_img(path, hyper_image)
#         #calculating metrics
#         hyper_image.astype('float64')
#         hyper = (y_[0].cpu().detach().numpy() * 4095).astype('float64')
#         if opt.cal_performance:
#             mssim=cal_performance.cal_ssim(hyper_image,hyper)
#             mpsnr=cal_performance.cal_psnr(hyper_image,hyper)
#             rmse,mrae,sam = cal_performance.cal_rmse_mrae_sam(hyper_image,hyper)
#             f.write('\n')
#             f.write(s)
#             f.write('    rmse='+str(rmse)+'   mrae='+str(mrae)+'   sam='+str(sam)+'   ssim='+str(mssim)+'   psnr='+str(mpsnr))
#             f.write('\n')
#             sum_psnr+=mpsnr
#             sum_ssim+=mssim
#             sum_sam+=sam
#             sum_rmse+=rmse
#             sum_mrae+=mrae
#         n += 1
#         print('%d images generation complete!' % n)
#     if opt.cal_performance:
#         mean_ssim=sum_ssim/n
#         mean_rmse=sum_rmse/n
#         mean_mrae=sum_mrae/n
#         mean_sam=sum_sam/n
#         mean_psnr=sum_psnr/n
#         f.write('mean of all images:\n')
#         f.write('rmse='+str(mean_rmse)+'   mrae='+str(mean_mrae)+'   sam='+str(mean_sam)+'   ssim='+str(mean_ssim)+'   psnr='+str(mean_psnr))
#         f.write('\n')
#         f.close()


import torch, network, argparse, os
import torch.nn.functional as F
import scipy.io as scio
from util import Cal
from datasets import ImageDataset
from osgeo import gdal
import h5py
import scipy.io
import numpy as np
import cv2  # For FSIM calculation

def write_img(filename, im_data):
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32

    if len(im_data.shape) == 3:
        im_bands, im_height, im_width = im_data.shape
    else:
        im_bands, (im_height, im_width) = 1, im_data.shape

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(filename, im_width, im_height, im_bands, datatype)

    if im_bands == 1:
        dataset.GetRasterBand(1).WriteArray(im_data)
    else:
        for i in range(im_bands):
            dataset.GetRasterBand(i + 1).WriteArray(im_data[i])
    del dataset

# New metric functions

def cal_mae(pred, ref):
    """Calculate Mean Absolute Error between predicted and reference images."""
    return np.mean(np.abs(pred - ref))

def cal_spectral_corr(pred, ref):
    """Calculate the average spectral correlation coefficient across bands.
       Assumes input shape is (bands, height, width)."""
    if pred.ndim == 3:
        bands, height, width = pred.shape
        corr_list = []
        for b in range(bands):
            pred_band = pred[b].flatten()
            ref_band = ref[b].flatten()
            corr = np.corrcoef(pred_band, ref_band)[0, 1]
            corr_list.append(corr)
        return np.mean(corr_list)
    else:
        return 1.0

def cal_fsim(pred, ref):
    """A simplified approximation of the Feature Similarity Index (FSIM)
       based on gradient magnitude similarity.
       For multi-channel images, the channels are averaged to form a grayscale image."""
    # Convert to grayscale if multi-channel
    if pred.ndim == 3:
        pred_gray = np.mean(pred, axis=0)
        ref_gray = np.mean(ref, axis=0)
    else:
        pred_gray = pred
        ref_gray = ref

    # Compute gradients using Sobel operator
    grad_x1 = cv2.Sobel(pred_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y1 = cv2.Sobel(pred_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag1 = np.sqrt(grad_x1**2 + grad_y1**2)
    
    grad_x2 = cv2.Sobel(ref_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y2 = cv2.Sobel(ref_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag2 = np.sqrt(grad_x2**2 + grad_y2**2)
    
    # Normalize gradient magnitudes
    grad_mag1 = (grad_mag1 - np.min(grad_mag1)) / (np.max(grad_mag1) - np.min(grad_mag1) + 1e-10)
    grad_mag2 = (grad_mag2 - np.min(grad_mag2)) / (np.max(grad_mag2) - np.min(grad_mag2) + 1e-10)
    
    # Compute gradient magnitude similarity
    sim = (2 * grad_mag1 * grad_mag2 + 0.01) / (grad_mag1**2 + grad_mag2**2 + 0.01)
    fsim_val = np.mean(sim)
    return fsim_val

if __name__=='__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=False, default='grss_dfc_2018',  help='')
    parser.add_argument('--lib_path', required=False, default='spe_grss_75.mat', help='spectral lib path')
    parser.add_argument('--ngf', type=int, default=128)
    parser.add_argument('--input_size', type=int, default=256, help='input size')
    parser.add_argument('--model_epoch', default='1600', help='Which model to test?')
    parser.add_argument('--test_flag', default='test_mini',help='train or test_mini')
    parser.add_argument('--abun_flag', default=True, help='save abundance mat')
    parser.add_argument('--cal_performance', default=True, help='cal performance?')
    opt = parser.parse_args()
    print(opt)

    test_dataset = ImageDataset('./data/'+opt.dataset+'/'+opt.test_flag, opt.input_size)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    save_root = opt.dataset + '_results/test_results_' + opt.model_epoch
    if not os.path.isdir(save_root):
        os.mkdir(save_root)
    save_dir = save_root + '/' + opt.test_flag
    if not os.path.isdir(save_dir):
        os.mkdir(save_dir)

    # Load spectral library (transpose to match expected dimensions)
    data = scipy.io.loadmat(opt.lib_path)
    spe_lib = torch.tensor(data['spe_grss'].T).float().cuda()
    num_class = spe_lib.size()[1]

    fixed_multi, fixed_hyper = test_loader.__iter__().__next__()
    multi_channel = fixed_multi.size()[1]
    hyper_channel = fixed_hyper.size()[1]
    input_nc = multi_channel + hyper_channel

    G = network.generator(network.ResBlock, opt.ngf, multi_channel, num_class)
    G.cuda()

    G_path = opt.dataset + '_results/model/' + 'generator_param_' + opt.model_epoch + '.pth'
    #G_path = f'/media/sachin/Sachin/updated_model/generator_param_{opt.model_epoch}.pth'
   # G_path = f'/media/sachin/Sachin/saved_results/second_run/model/generator_param_{opt.model_epoch}.pth'
    checkpoint = torch.load(G_path)
    G.load_state_dict(checkpoint)
    # G.eval()

    if opt.cal_performance:
        cal_performance = Cal(65535)
        sum_ssim = 0
        sum_psnr = 0
        sum_sam = 0
        sum_rmse = 0
        sum_mrae = 0
        sum_mae = 0
        sum_spec_corr = 0
        sum_fsim = 0
        f = open(save_dir + '/performance.txt', 'w')

    n = 0
    print('test start!')
    for x_, y_ in test_loader:
        with torch.no_grad():
            x_ = x_.cuda()
        s = test_loader.dataset.multi_path[n][0:-4]
        pos, brightness = G(x_)
        abundance = F.softmax(pos, dim=1)
        if opt.abun_flag:
            abun = abundance[0].cpu().detach().numpy()
            bright = brightness[0].cpu().detach().squeeze().numpy()
            scio.savemat(save_dir + '/' + s + '_abundance.mat', {'abundance': abun, 'bright': bright})
        pre_img = brightness * torch.matmul(spe_lib, torch.reshape(abundance[0], (abundance.shape[1], -1))).reshape(y_.shape)
        
        # Save hyper image
        hyper_image = (pre_img[0].cpu().detach().numpy() * 4095).astype('uint16')  # chw
        path = save_dir + '/' + s + '.tif'
        write_img(path, hyper_image)
        
        # Calculating metrics
        hyper_image = hyper_image.astype('float64')
        hyper = (y_[0].cpu().detach().numpy() * 4095).astype('float64')
        if opt.cal_performance:
            mssim = cal_performance.cal_ssim(hyper_image, hyper)
            mpsnr = cal_performance.cal_psnr(hyper_image, hyper)
            rmse, mrae, sam = cal_performance.cal_rmse_mrae_sam(hyper_image, hyper)
            mae_val = cal_mae(hyper_image, hyper)
            spec_corr_val = cal_spectral_corr(hyper_image, hyper)
            fsim_val = cal_fsim(hyper_image, hyper)
            
            f.write('\n' + s + '\n')
            f.write('    rmse=' + str(rmse) + '   mrae=' + str(mrae) +
                    '   sam=' + str(sam) + '   ssim=' + str(mssim) +
                    '   psnr=' + str(mpsnr))
            f.write('   mae=' + str(mae_val) +
                    '   spec_corr=' + str(spec_corr_val) +
                    '   fsim=' + str(fsim_val) + '\n')
            sum_psnr += mpsnr
            sum_ssim += mssim
            sum_sam += sam
            sum_rmse += rmse
            sum_mrae += mrae
            sum_mae += mae_val
            sum_spec_corr += spec_corr_val
            sum_fsim += fsim_val
        n += 1
        print('%d images generation complete!' % n)
    if opt.cal_performance:
        mean_ssim = sum_ssim / n
        mean_rmse = sum_rmse / n
        mean_mrae = sum_mrae / n
        mean_sam = sum_sam / n
        mean_psnr = sum_psnr / n
        mean_mae = sum_mae / n
        mean_spec_corr = sum_spec_corr / n
        mean_fsim = sum_fsim / n
        f.write('mean of all images:\n')
        f.write('rmse=' + str(mean_rmse) + '   mrae=' + str(mean_mrae) +
                '   sam=' + str(mean_sam) + '   ssim=' + str(mean_ssim) +
                '   psnr=' + str(mean_psnr))
        f.write('   mae=' + str(mean_mae) +
                '   spec_corr=' + str(mean_spec_corr) +
                '   fsim=' + str(mean_fsim) + '\n')
        f.close()
