import os
from glob import glob

'''
# ---- First, let us clarify the steps to preparation

# --
First we find the crossing point, find all the block that line crossed
then, we train the data from outer->inner
'''
import math
import cv2 as cv
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.ndimage import sobel # For Magnitude and Frequency Sobel
from scipy.signal import convolve2d # For Orientation Sobel

def check_8_con(pos_list, ks_map):
    filter_pos_list = []
    for pos in pos_list:
        row, col = pos
        start_row, start_col = row-1, col-1
        buffer = False
        for i in range(3):
            for j in range(3):
                if ks_map[start_row+i, start_col+j]<=0:
                    buffer = True
                    break
            if buffer:
                break
        if not buffer:
            filter_pos_list.append(pos)
    return filter_pos_list

def intensitySobel(image):
    # Ensure float type to preserve negative values
    img_float = image.astype(np.float32)
    
    # axis=1 is horizontal (dx), axis=0 is vertical (dy)
    dx = sobel(img_float, axis=1)
    dy = sobel(img_float, axis=0)

    return dy, dx

def orientationSobel(arr):
    '''
        Special Sobel function so that it should work with orientation
        input is 0-pi so this should work
    '''
    arr = arr.astype(np.float32)
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)
    validArea = ~np.isnan(arr)
    arr_noNan = np.where(validArea, arr, 0.0)
    # Compute gradiant x and y
    dx = convolve2d(arr_noNan, kx, mode='same', boundary='symm')
    dy = convolve2d(arr_noNan, ky, mode='same', boundary='symm')
    # Gemini Fucking Suggest I do this, should be faster using np where boolean type shii
    valid_count = convolve2d(validArea.astype(np.float64), np.ones((3, 3)), mode='same', boundary='fill', fillvalue=0)
    fully_valid = valid_count == 9
    # Set any pixel touching a None value back to NaN
    dx[~fully_valid] = np.nan
    dy[~fully_valid] = np.nan

    return dy, dx

def sobelMagnitudeDirection(dy, dx):
    sb_magnitude = np.hypot(dx, dy)
    sb_direction = np.arctan2(dy, dx)
    return sb_magnitude, sb_direction
if __name__ == "__main__":
    


    from framework.blockbase_pipeline import BlockBaseFrameWork
    from framework.grouping_framework import BlockGroup
    from framework.orientation_estimation import ban_bandpass
    from framework.orientation_estimation import banning_peak, local_multipeak
    from framework.crossing_field import ban_bandpass_gaussian, exclude_boundary, visualize_crossings, find_orientation_crossings

    from framework.blockattribute import findAllAttribute

    from framework.grouping_framework import map_clustering_peak_threshold

    from framework.utils.plot_all import plot_all
    from framework.utils.freqfilter import FreqFilter
    from framework.utils.kurtosis import fft_kurtosis
    from framework.utils.plot_all import plot_all
    out_path = r"C:\work\image_processing\latent_fingerprint\model\data\data_tv"

    # out_path = r"D:\work\image_processing\Latent_fingerprint\segment\data\data_b"
    # ---- Define Params ----
    o_block_size = 64
    no_block_size = 16
    bp_r = (3, 16)
    gss_f_size = 3
    # ---- ---- ----
    for file in tqdm(glob(os.path.join(out_path, '*'))):

        # file = r"D:\work\image_processing\Latent_fingerprint\segment\data\data_tv\Good_Quality.png"
        # file = r"C:\work\image_processing\latent_fingerprint\model\data\U_roll\00002302_U_500_roll_01.png"
        img = cv.imread(file, 0) # This is a Texture TV image.
        img = cv.bitwise_not(img)
        # ---- Run BlockBase PipeLine ----
        BBF = BlockBaseFrameWork(img, overlap_block_size=o_block_size, nonoverlap_block_size=no_block_size, zeromean=True, window_func='Gaussian', blur_edge=False)
        row_map_index, col_map_index = BBF.row_map_block_index_list, BBF.col_map_block_index_list
        row_o_index, col_o_index = BBF.row_o_block_index_list, BBF.col_o_block_index_list
        row_no_index, col_no_index = BBF.row_no_block_index_list, BBF.col_no_block_index_list
        pad_img = BBF.get_img()
        BBF.stft()
        magnitude = BBF.getMagnitude().astype(np.float32)
        # plot_all(magnitude[row_map_index[index]:row_map_index[index]+o_block_size, col_map_index[index]:col_map_index[index]+o_block_size], cmap='hot', title_list=["Original Magnitude"])
        # ---- ---- ----
        
        # ---- Apply Gaussian Bandpass ----
        magnitude = BBF.apply_func_map(magnitude, ban_bandpass_gaussian, bp_r[0], bp_r[1], gss_f_size)
        # plot_all(magnitude[row_map_index[index]:row_map_index[index]+o_block_size, col_map_index[index]:col_map_index[index]+o_block_size], cmap='hot', title_list=["Gaussian Bandpass Magnitude"])
        
        # ---- Create kurtosis map ----
        ks_map = np.zeros((len(row_map_index), len(col_map_index)))
        ks_map = BBF.apply_func_map(magnitude, fft_kurtosis, output_is_img=False, output_vector=ks_map)
        # ---- ---- ----
        
        # ---- Crop Kurtosis and picture for better Visualization ----
        # block_pad = np.array(BBF.fp_pad)//no_block_size
        # ks_map = ks_map[block_pad[0]:-block_pad[1], block_pad[2]:-block_pad[3]]
        # pad_img = pad_img[BBF.fp_pad[0]:-BBF.fp_pad[1], BBF.fp_pad[2]:-BBF.fp_pad[3]]
        
        # plot_all([pad_img, ks_map], cmap=['gray', 'hot'])

        # # /// C1: ---- Create Activation map from watershed clustering
        # bg_list = map_clustering_watershed(ks_map)
        # max_pos_list = [item.max_pos for item in bg_list] # each item is a Block Group
        # mp_grp = BlockGroup([itm1[0] for itm1 in max_pos_list], [itm2[1] for itm2 in max_pos_list])
        # # ---- ---- ----
        
        # /// C2: ---- Create Activation map from localmultipeak and banningpeak
        max_pos_list = local_multipeak(ks_map, mean_radius_ban=None, radius_ban=2, max_peak_count=np.inf)
        # max_pos_list = banning_peak(ks_map, mean_radius_ban=None)
        # -- Check if 8 connectivity have 0 kurtosis
        max_pos_list = check_8_con(max_pos_list, ks_map)
        row_mp_list, col_mp_list = [item[0] for item in max_pos_list], [item[1] for item in max_pos_list]
        mp_grp = BlockGroup(row_mp_list, col_mp_list)
        # ---- ---- ----
        
        # ---- Create Activation Map
        activation_map = mp_grp.generate_activation_map(ks_map.shape[0], ks_map.shape[1])
        activation_map = exclude_boundary(activation_map)
        # plot_all([pad_img, ks_map, activation_map], cmap=['gray', 'hot', 'gray'])

        # ---- Create Attribute map ----
        row_map_size, col_map_size = len(row_map_index), len(col_map_index)
        attribute_map = np.empty((row_map_size, col_map_size), dtype=np.ndarray)
        attribute_map = BBF.apply_func_map(magnitude, findAllAttribute, output_is_img=False, output_vector=attribute_map)
        # ----*/
        
        # */ ---- Seperate the Attribute Map
        orientation_map = np.zeros((row_map_size, col_map_size))
        frequency_map = np.zeros((row_map_size, col_map_size))
        magnitude_map = np.zeros((row_map_size, col_map_size))
        for idx in range(row_map_size):
            for jdx in range(col_map_size):
                # Get a couple peak
                couple_peak = attribute_map[idx][jdx]
                if couple_peak is None:
                    orientation_map[idx][jdx] = None
                    continue
                # Get the first peak
                first_peak = couple_peak[0]
                # Feed Value
                orientation_map[idx][jdx] = first_peak["angle"]
                frequency_map[idx][jdx] = first_peak["distance"]
                magnitude_map[idx][jdx] = first_peak["magnitude"]
        # Compute the Sobel
        orientation_dy, orientation_dx = orientationSobel(orientation_map)
        frequency_dy, frequency_dx = intensitySobel(frequency_map)
        magnitude_dy, magnitude_dx = intensitySobel(magnitude_map)

        ##### Show 3 Map
        # # -- Show Orientation --
        # plot_all([orientation_map, orientation_dy, orientation_dx], title_list=["Angle Map", "Dy", "Dx"])
        # # -- Show Frequencies --
        # plot_all([frequency_map, frequency_dy, frequency_dx], title_list=["Frequency Map", "Dy", "Dx"])
        # # -- Show Magnitude --
        # plot_all([magnitude_map, magnitude_dy, magnitude_dx], title_list=["Magnitude Map", "Dy", "Dx"])

        '''
        Sobel Filter Magnitude Tell Us how large the difference is.
        Sobel Filter Direction Point to the steepest intensity increase.
        cost = a(orient_mag)+b(freq_mag)+c(magnitude_mag) -> Stop Condition: Should be three ifs
        Therefore, the lowest "cost" would be perpendicular to the Gradient Direction.
        We Find the estimate direction from
        Select Direction = (a(dO)+b(dF)+c(dM))/3 # Not Exactly /3, Because pi==0 rad & a+b+c == 1
        *** how do we solve getting just a straight line??
        1. one Direction should yield atleast 2 Blocks
        # Check ts concept first
        2. Run along the gradient Direction, Check correlation between perpendicular of Main Route and Extra Route
        
        ***EXTRA IDEA: INTEGRATOR, draw line again and again
        '''
        orientation_mag, orientation_di = sobelMagnitudeDirection(orientation_dy, orientation_dx)
        frequency_mag, frequency_di = sobelMagnitudeDirection(frequency_dy, frequency_dx)
        magnitude_mag, magnitude_di = sobelMagnitudeDirection(magnitude_dy, magnitude_dx)