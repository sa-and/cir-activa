"""
Data Generation Module for Time Series Causal Effect Estimation

This module provides functionality for generating synthetic time series data from structural causal models (SCMs),
particularly focusing on cyclic causal relationships. It includes functions for creating different types of structural
equations, building random causal graphs, and sampling trajectories from these models with optional interventions.

The module is designed to generate datasets for training and testing causal effect estimation methods in time series data.
It supports both linear and non-linear relationships, as well as various types of noise distributions.
"""

from typing import List, Dict, Tuple, Callable, Optional, Union, Any
import CausalPlayground as cp
import networkx as nx
import numpy.random as random
import numpy as np
from pandas import DataFrame as df
from matplotlib import pyplot as plt
from scipy.stats import multivariate_normal
import jax.numpy as jnp
import jax
import itertools
import joblib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from functools import partial
from tqdm import tqdm

# Configuration constants
DEFAULT_FP_ITERATIONS = 2
DEFAULT_WARMUP = 100
DEFAULT_EDGE_PROBABILITY = 0.5
DEFAULT_N_INT_TRAJECTORIES = 5
DEFAULT_N_RUNS_PER_SCM = 5
DEFAULT_N_NODES = 3
DEFAULT_N_DATASETS = 5000
DEFAULT_SAVE_FILE = './data/generated/noncyclical025_mean_5000_5perscm_5inttraj_subsampled.joblib'
DEFAULT_NEURAL_NET_SIZE = 64
DEFAULT_INTERVENTION_TYPE = 'mean' # 'mean' or 'variance
DEFAULT_CONFOUNDING = True
VALUE_RANGE_MIN = -0.1
VALUE_RANGE_MAX = 10
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO   = 0.15
DEFAULT_TEST_RATIO  = 0.15
DEFAULT_SPLIT_SEED  = 0
# Per-trajectory pool sizes for generation, and the subsampled sizes that are
# actually saved. Subsampling at data-gen gives per-instance variation in time
# support and horizon while keeping tensor shapes fixed (so baseline methods
# see the same shapes as our model). Diversity across saved instances comes
# from the n_runs_per_scm loop drawing fresh subsamples each time.
DEFAULT_OBS_POOL = 200      # observational pool length
DEFAULT_INT_POOL = 100      # interventional pool length per trajectory
DEFAULT_N_OBS_SAMPLES = 50  # observational subsample size (overrides earlier default)
DEFAULT_N_INT_SAMPLES = 30  # interventional subsample size per trajectory

# --- Cyclical (time-dependent) CIR long-run mean -----------------------------
# When enabled, the CIR reversion target becomes time-modulated:
#     b(t) = b * (1 + A * sin(omega * t + phi))
# This is mean-preserving (the time-average of sin over a full period is 0), so
# the marginal level distribution still matches the calibrated theta GMM -- the
# cycle only injects the *temporal dependence* of the mean, which the chunked
# calibration never identified anyway. A, omega, phi are sampled per structural
# equation. omega is chosen so the interventional window (DEFAULT_INT_POOL steps,
# the saved x time labels) shows n_cyc full cycles, n_cyc ~ U(CYCLICAL_NCYC_RANGE)
# -> by default anything from 0 (flat) to 3 cycles across the interventional
# samples. Time is already a parent of every variable in the output graph
# (see process_graph_for_output), so a time-dependent mechanism is graph-consistent.
DEFAULT_CYCLICAL = False
CYCLICAL_AMP_RANGE = (0.2, 0.5)    # amplitude A as a fraction of b
CYCLICAL_NCYC_RANGE = (0.0, 3.0)   # full cycles visible across the interventional window

# # ## For only 2016 okt to 2017 okt data
# # # kappa: 0.487673
# # # theta: 1.031699
# # # sigma: 0.155398
# # x0 : 0.774300
# CIR_WEIGHTS = [0.72016456,0.27983544]
# CIR_MEANS =[[-2.02907568,-0.26898137,-2.03784949,-0.21277797],
#  [ 3.197118  , 2.84664231, 4.72459194,-0.01443355]]
# CIR_COVARIANCE = [[[ 2.74999556,-0.48585677,-0.38604635,-0.32277409],
#   [-0.48585677, 0.44101252, 0.25096304, 0.43563697],
#   [-0.38604635, 0.25096304, 0.17784268, 0.24562086],
#   [-0.32277409, 0.43563697, 0.24562086, 0.48833339]],

#  [[15.14902771,14.84304175,14.87222019, 0.79835168],
#   [14.84304175,17.91068031,14.79108019, 0.89177093],
#   [14.87222019,14.79108019,15.90223195, 0.84010549],
#   [ 0.79835168, 0.89177093, 0.84010549, 0.68288597]]]

## For only 2017 nov to 2018 nov data
# kappa: 0.586101
# theta: 0.835236
# sigma: 0.139530
# x0 : 0.564500
# CIR_WEIGHTS = [0.92485595,0.07514405]
# CIR_MEANS =[[-0.20677989, 0.33216522,-0.4191262 ,-0.55634056],
#  [ 2.12990258, 1.54638585, 4.28241441, 0.33105503]]
# CIR_COVARIANCE = [[[ 4.07071754, 2.23179876, 4.98889484, 0.32212134],
#   [ 2.23179876, 2.093493  , 3.98431053, 0.43660929],
#   [ 4.98889484, 3.98431053, 8.23708951, 0.5799374 ],
#   [ 0.32212134, 0.43660929, 0.5799374 , 0.35114776]],

#  [[49.51857795,45.76533645,45.57706745, 2.10148478],
#   [45.76533645,70.99041423,41.87299604, 3.72287006],
#   [45.57706745,41.87299604,43.62454672, 1.66827442],
#   [ 2.10148478, 3.72287006, 1.66827442, 1.32812985]]]

## For only 2019 nov to 2020 nov data
# kappa: 0.199842
# theta: 0.728403
# sigma: 0.143633
# # x0 : 0.602750
# CIR_WEIGHTS = [0.09996644,0.90003356]
# CIR_MEANS =[[ 2.41941873, 2.00391149, 4.07268025,-0.06815895],
#  [-2.03002036,-0.28367539,-1.93898461,-0.5162253 ]]
# CIR_COVARIANCE = [[[12.48806547,11.64298503,11.77607955, 1.16602432],
#   [11.64298503,26.24067008,10.10156198, 1.37967439],
#   [11.77607955,10.10156198,12.84144141, 1.25129473],
#   [ 1.16602432, 1.37967439, 1.25129473, 0.63812049]],

#  [[ 1.39292134,-0.50421869,-0.29513707,-0.21229425],
#   [-0.50421869, 0.66158947, 0.34819509, 0.49584736],
#   [-0.29513707, 0.34819509, 0.20120045, 0.25746774],
#   [-0.21229425, 0.49584736, 0.25746774, 0.46066816]]]

## params for no chunks
# # CIR model parameters mixture of 2:
# kappa: 29.334751
# theta: 26.010415
# sigma: 97.276901
# x0 : 0.671000
# CIR_WEIGHTS = [0.60811108,0.39188892]
# CIR_MEANS =[[ 3.55013693, 3.49170234, 5.23469982,-0.42177527],
#  [ 2.13208645,-0.89983501, 2.47734354,-0.16101022]]
# CIR_COVARIANCE =[[[ 2.27854896e-02, 3.38531000e-02, 9.46853348e-02,-6.12884539e-03],
#   [ 3.38531000e-02, 5.09429891e-02, 1.38204558e-01,-1.12640336e-02],
#   [ 9.46853348e-02, 1.38204558e-01, 4.56548896e-01,-8.72734020e-02],
#   [-6.12884539e-03,-1.12640336e-02,-8.72734020e-02, 4.97460102e-01]],

#  [[ 9.60349339e+00, 1.57935886e+01, 1.61899634e+00, 4.28669533e-01],
#   [ 1.57935886e+01, 5.08082197e+01,-7.16975836e-01, 2.36056090e+00],
#   [ 1.61899634e+00,-7.16975836e-01, 5.07920906e+00,-1.55335884e-01],
#   [ 4.28669533e-01, 2.36056090e+00,-1.55335884e-01, 7.85563538e-01]]]

## params for ~1 year chunks
# # CIR model parameters mixture of 2:
# kappa: 0.395654
# theta: 0.764631
# sigma: 0.147643
# x0 : 0.727750
# CIR_WEIGHTS = [0.00801871,0.99198129]
# CIR_MEANS =[[ 2.05896789e+01, 1.99181786e+01, 2.14629219e+01, 4.53062811e-01],
#  [-7.06144267e-01,-1.26860641e-02,-9.50881947e-01,-2.27177833e-01]]
# CIR_COVARIANCE = [[[13.42483927,12.05449319,13.16666416, 2.53382043],
#   [12.05449319,10.92386672,11.8138279 , 2.09008008],
#   [13.16666416,11.8138279 ,12.91619532, 2.50746901],
#   [ 2.53382043, 2.09008008, 2.50746901, 0.86478795]],

#  [[ 3.53537531, 1.99399468, 3.49894047, 0.14959033],
#   [ 1.99399468, 3.5143306 , 2.81521871, 0.65624556],
#   [ 3.49894047, 2.81521871, 5.84069745, 0.54112316],
#   [ 0.14959033, 0.65624556, 0.54112316, 0.62060635]]]

## params for ~0.5 year chunks
# # CIR model parameters mixture of 2:
# kappa: 0.665919
# theta: 0.954097
# sigma: 0.143724
# # x0 : 0.673947
# CIR_WEIGHTS = [0.07140067,0.92859933]
# CIR_MEANS =[[ 4.08507807, 3.07856928, 6.11540909, 0.47150001],
#  [-0.21269832, 0.37478613,-0.36103414,-0.3708436 ]]
# CIR_COVARIANCE = [[[46.67645609,49.67070559,43.52333168, 1.16908524],
#   [49.67070559,69.77397458,45.98598673, 3.1135186 ],
#   [43.52333168,45.98598673,41.90208878, 1.34920983],
#   [ 1.16908524, 3.1135186 , 1.34920983, 1.33959605]],

#  [[ 4.28192627, 2.07277115, 4.95685222, 0.20178817],
#   [ 2.07277115, 2.0428754 , 3.94673827, 0.50177755],
#   [ 4.95685222, 3.94673827, 8.46037556, 0.6128102 ],
#   [ 0.20178817, 0.50177755, 0.6128102 , 0.4871775 ]]]

## params for ~0.5 year chunks
# # CIR model parameters mixture of 4:
# kappa: 0.665919
# theta: 0.954097
# sigma: 0.143724
# x0 : 0.673947
# CIR_WEIGHTS = [0.28299005,0.43897369,0.26692421,0.01111204]
# CIR_MEANS =[[ 3.22356932, 3.14305554, 5.00585197,-0.02297301],
#  [-0.68969771,-0.61038035,-2.31564482,-0.50907349],
#  [-1.81434953, 0.2141972 ,-1.08199416,-0.26620038],
#  [-2.79149786,-9.97556026,-0.89096214,-0.87052974]]
# CIR_COVARIANCE = [[[10.01773855, 9.61407467, 9.63457611, 0.37381452],
#   [ 9.61407467, 9.24772733, 9.26244851, 0.3682145 ],
#   [ 9.63457611, 9.26244851, 9.73776865, 0.53133324],
#   [ 0.37381452, 0.3682145 , 0.53133324, 0.5795896 ]],

#  [[ 0.1553483 ,-0.06114018,-0.06160421,-0.08032834],
#   [-0.06114018, 0.37308435, 0.20172588, 0.38933035],
#   [-0.06160421, 0.20172588, 0.11676466, 0.21843132],
#   [-0.08032834, 0.38933035, 0.21843132, 0.46547137]],

#  [[ 5.47796496, 1.24795846, 3.82222838, 0.44750496],
#   [ 1.24795846, 1.03101788, 1.63257019, 0.63311643],
#   [ 3.82222838, 1.63257019, 3.79727322, 0.67935803],
#   [ 0.44750496, 0.63311643, 0.67935803, 0.67597346]],

#  [[ 5.61556338, 0.94925073, 2.39526516, 0.23035489],
#   [ 0.94925073,49.75653578,-7.95300852, 1.93386224],
#   [ 2.39526516,-7.95300852, 4.71547602,-0.218045  ],
#   [ 0.23035489, 1.93386224,-0.218045  , 0.1431143 ]]]

#params for ~0.25 year chunks
CIR_WEIGHTS = [0.34354078,0.49348297,0.16297626]
CIR_MEANS = [[ 2.14775408, 2.13187025, 3.85238576,-0.14317875],
 [-1.35236854,-0.5259846 ,-2.30900967,-0.6014538 ],
 [ 3.23091023, 2.62615311, 4.30879781,-0.06323402]]
CIR_COVARIANCE = [[[ 6.56561181e-02, 6.93949736e-02, 1.89397133e-01, 9.49568254e-03],
  [ 6.93949736e-02, 8.28867339e-02, 2.24580732e-01, 4.38542617e-02],
  [ 1.89397133e-01, 2.24580732e-01, 7.80836642e-01, 1.25440803e-01],
  [ 9.49568254e-03, 4.38542617e-02, 1.25440803e-01, 4.80942578e-01]],
 [[ 1.67274868e+00,-3.89770814e-01,-2.76372646e-01,-2.19642411e-01],
  [-3.89770814e-01, 4.55694066e-01, 2.59630701e-01, 4.15734604e-01],
  [-2.76372646e-01, 2.59630701e-01, 1.56015618e-01, 2.36095923e-01],
  [-2.19642411e-01, 4.15734604e-01, 2.36095923e-01, 4.65865769e-01]],
 [[ 2.74802150e+01, 2.63454540e+01, 2.25842732e+01, 1.41955807e+00],
  [ 2.63454540e+01, 2.99832942e+01, 2.31912618e+01, 1.69794159e+00],
  [ 2.25842732e+01, 2.31912618e+01, 2.71799291e+01, 1.59714266e+00],
  [ 1.41955807e+00, 1.69794159e+00, 1.59714266e+00, 8.19467533e-01]]]

# # CIR model parameters mixture of 2:
# CIR_WEIGHTS = [0.25180528,0.74819472]
# CIR_MEANS = [[ -6.59420113,-11.07546016, -1.84266821, -4.92517724],
#  [ -1.09639055, -4.94307944, -4.2302873 , -4.79381589]]
# CIR_COVARIANCE = [[[ 6.76732903e+01, 6.39993206e+01,-1.32590490e+01, 1.01349981e+00],
#   [ 6.39993206e+01, 8.71228717e+01,-9.77115995e+00, 1.71503680e+00],
#   [-1.32590490e+01,-9.77115995e+00, 1.27575665e+01, 4.02920111e-01],
#   [ 1.01349981e+00, 1.71503680e+00, 4.02920111e-01, 5.37017162e-01]],

#  [[ 2.11363374e-01,-7.21772384e-02,-8.48374365e-02,-7.06773610e-02],
#   [-7.21772384e-02, 5.32210252e-01, 2.89839393e-01, 5.40111335e-01],
#   [-8.48374365e-02, 2.89839393e-01, 2.06494520e-01, 2.95015008e-01],
#   [-7.06773610e-02, 5.40111335e-01, 2.95015008e-01, 6.51929690e-01]]]
#  [[ 2.11363374e-01,-7.21772384e-02,-8.48374365e-02,-7.06773610e-02],
#   [-7.21772384e-02, 5.32210252e-01, 2.89839393e-01, 5.40111335e-01],
#   [-8.48374365e-02, 2.89839393e-01, 2.06494520e-01, 2.95015008e-01],
#   [-7.06773610e-02, 5.40111335e-01, 2.95015008e-01, 6.51929690e-01]]]

# # CIR model parameters mixture of 5:
# CIR_WEIGHTS = [0.00801868,0.71693335,0.18515547,0.0400842 ,0.0498083 ]
# CIR_MEANS =[[  8.72796407,  7.78743999,  9.84178213, -4.15210463],
#  [ -1.05225586, -4.96812117, -4.25655662, -4.80844752],
#  [ -3.36910032, -6.22647203, -3.68415922, -4.83768988],
#  [-23.38569437,-27.63088698,  3.19784619, -5.08031701],
#  [ -4.72117058,-14.60501865, -2.05515611, -4.95695294]]
# CIR_COVARIANCE =[[[ 1.16052887e+01, 2.30453675e+01, 8.94143216e+00, 3.07387105e+00],
#   [ 2.30453675e+01, 6.12725148e+01, 1.43400305e+01, 5.23363050e+00],
#   [ 8.94143216e+00, 1.43400305e+01, 7.65059304e+00, 2.56277486e+00],
#   [ 3.07387105e+00, 5.23363050e+00, 2.56277486e+00, 8.64786877e-01]],
# # CIR model parameters mixture of 5:
# CIR_WEIGHTS = [0.00801868,0.71693335,0.18515547,0.0400842 ,0.0498083 ]
# CIR_MEANS =[[  8.72796407,  7.78743999,  9.84178213, -4.15210463],
#  [ -1.05225586, -4.96812117, -4.25655662, -4.80844752],
#  [ -3.36910032, -6.22647203, -3.68415922, -4.83768988],
#  [-23.38569437,-27.63088698,  3.19784619, -5.08031701],
#  [ -4.72117058,-14.60501865, -2.05515611, -4.95695294]]
# CIR_COVARIANCE =[[[ 1.16052887e+01, 2.30453675e+01, 8.94143216e+00, 3.07387105e+00],
#   [ 2.30453675e+01, 6.12725148e+01, 1.43400305e+01, 5.23363050e+00],
#   [ 8.94143216e+00, 1.43400305e+01, 7.65059304e+00, 2.56277486e+00],
#   [ 3.07387105e+00, 5.23363050e+00, 2.56277486e+00, 8.64786877e-01]],

#  [[ 1.59124573e-01,-4.40623202e-02,-6.19514491e-02,-5.37135566e-02],
#   [-4.40623202e-02, 5.03946111e-01, 2.70115585e-01, 5.18944049e-01],
#   [-6.19514491e-02, 2.70115585e-01, 1.86487507e-01, 2.81033449e-01],
#   [-5.37135566e-02, 5.18944049e-01, 2.81033449e-01, 6.29498480e-01]],
#  [[ 1.59124573e-01,-4.40623202e-02,-6.19514491e-02,-5.37135566e-02],
#   [-4.40623202e-02, 5.03946111e-01, 2.70115585e-01, 5.18944049e-01],
#   [-6.19514491e-02, 2.70115585e-01, 1.86487507e-01, 2.81033449e-01],
#   [-5.37135566e-02, 5.18944049e-01, 2.81033449e-01, 6.29498480e-01]],

#  [[ 1.02563568e+00, 7.96137596e-01, 2.70958530e-03, 3.59860579e-02],
#   [ 7.96137596e-01, 7.64786554e+00, 4.81650723e-01, 1.09734256e+00],
#   [ 2.70958530e-03, 4.81650723e-01, 4.32986437e-01, 2.92588041e-01],
#   [ 3.59860579e-02, 1.09734256e+00, 2.92588041e-01, 6.92227054e-01]],
#  [[ 1.02563568e+00, 7.96137596e-01, 2.70958530e-03, 3.59860579e-02],
#   [ 7.96137596e-01, 7.64786554e+00, 4.81650723e-01, 1.09734256e+00],
#   [ 2.70958530e-03, 4.81650723e-01, 4.32986437e-01, 2.92588041e-01],
#   [ 3.59860579e-02, 1.09734256e+00, 2.92588041e-01, 6.92227054e-01]],

#  [[ 4.49735453e+01, 1.54166903e-03,-1.50266293e+01, 9.19394518e-01],
#   [ 1.54166903e-03, 1.43035935e-06,-7.66859359e-04,-1.01220712e-05],
#   [-1.50266293e+01,-7.66859359e-04, 7.50318583e+00,-1.11240543e-01],
#   [ 9.19394518e-01,-1.01220712e-05,-1.11240543e-01, 3.57879100e-01]],
#  [[ 4.49735453e+01, 1.54166903e-03,-1.50266293e+01, 9.19394518e-01],
#   [ 1.54166903e-03, 1.43035935e-06,-7.66859359e-04,-1.01220712e-05],
#   [-1.50266293e+01,-7.66859359e-04, 7.50318583e+00,-1.11240543e-01],
#   [ 9.19394518e-01,-1.01220712e-05,-1.11240543e-01, 3.57879100e-01]],

#  [[ 6.21199888e+00, 1.39185842e+01, 3.70224909e-01, 1.08893423e-02],
#   [ 1.39185842e+01, 5.31920299e+01, 3.34555142e+00, 1.27665992e-01],
#   [ 3.70224909e-01, 3.34555142e+00, 2.71900216e+00, 1.24331680e-01],
#   [ 1.08893423e-02, 1.27665992e-01, 1.24331680e-01, 3.64470181e-01]]]
#  [[ 6.21199888e+00, 1.39185842e+01, 3.70224909e-01, 1.08893423e-02],
#   [ 1.39185842e+01, 5.31920299e+01, 3.34555142e+00, 1.27665992e-01],
#   [ 3.70224909e-01, 3.34555142e+00, 2.71900216e+00, 1.24331680e-01],
#   [ 1.08893423e-02, 1.27665992e-01, 1.24331680e-01, 3.64470181e-01]]]

def split_parents(parents: List[str]) -> Tuple[List[str], List[str]]:
    """
    Separates parent variables into exogenous and endogenous groups.

    Args:
        parents: List of parent variable names

    Returns:
        A tuple containing (exogenous_variables, endogenous_variables)

    Note:
        Exogenous variables are identified by names starting with 'U'
    """
    exo = [n for n in parents if n[0] == 'U']  # Exogenous variables (noise terms)
    endo = [n for n in parents if n[0] != 'U']  # Endogenous variables
    return exo, endo

def check_value_range(values: Dict[str, float]) -> bool:
    """
    Checks if all values are within the acceptable range.

    Args:
        values: Dictionary of variable values to check

    Returns:
        True if all values are within range, False otherwise
    """
    return all(VALUE_RANGE_MIN <= v <= VALUE_RANGE_MAX for v in values.values())

def f_linear_noise_normal(parents: List[str]) -> Callable:
    """
    Creates a linear structural equation with normal noise.

    This function generates a structural equation where the output is a linear combination
    of parent variables plus a random normal noise term. The weights for each parent are
    randomly chosen to be either small negative or small positive values.

    Args:
        parents: List of parent variable names that influence this variable

    Returns:
        A function that computes the value of this variable given its parents' values

    Note:
        The generated function has the signature f(**kwargs) where kwargs should contain
        values for all parent variables.
    """
    weights = {p: random.choice([random.uniform(-0.1, -0.01), random.uniform(0.01, 0.1)]) for p in parents}
    offset = random.normal(100, 5)

    def f(**kwargs):
        mu = np.array([weights[p] * kwargs[p] for p in parents]).sum()
        return mu + offset + random.normal(0, 0.5) 

    return f

@dataclass
class CIRParameters:
    """
    Parameters for the Cox-Ingersoll-Ross (CIR) model.

    Attributes:
        a: Rate of mean reversion
        offset: Base value for the long-term mean
        sigma: Volatility parameter
        use_jax: Whether to use JAX arrays (for non-linear model)
    """
    a: Union[float, jnp.ndarray]
    b: Union[float, jnp.ndarray]
    sigma: Union[float, jnp.ndarray]
    x0: Union[float, jnp.ndarray]
    use_jax: bool = True
    _jax_key = jax.random.PRNGKey(0)


    @classmethod
    def seed(cls, seed: int) -> None:
        """Make sampling reproducible across NumPy & JAX."""
        cls._np_rng = np.random.default_rng(seed)
        cls._jax_key = jax.random.PRNGKey(seed)


    @classmethod
    def sample(cls, use_jax: bool = True) -> 'CIRParameters':
        """
        Sample CIR parameters from a multivariate normal distribution.

        Args:
            use_jax: Whether to convert parameters to JAX arrays

        Returns:
            CIRParameters object with sampled values
        """
        #a, b, sigma, _ = np.exp(np.random.multivariate_normal(CIR_MEANS, CIR_COVARIANCE))

        if use_jax:
            cls._jax_key, k_key, z_key = jax.random.split(cls._jax_key, 3)
            k = jax.random.choice(k_key, len(CIR_WEIGHTS), p=jnp.array(CIR_WEIGHTS))
            z = jax.random.multivariate_normal(z_key, jnp.array(CIR_MEANS[k]), jnp.array(CIR_COVARIANCE[k]))
            a, b, sigma, x0 = jnp.exp(z)
            return cls(a, b, sigma, x0, True)

        else:
            k = cls._np_rng.choice(len(CIR_WEIGHTS), p=np.asarray(CIR_WEIGHTS))
            z = cls._np_rng.multivariate_normal(np.asarray(CIR_MEANS[k]),
                                                np.asarray(CIR_COVARIANCE[k]))
            a, b, sigma, x0 = np.exp(z)
            return cls(a, b, sigma, x0, False)


    def apply_cir_formula(self, prev_val: float, b: float, noise: float) -> float:
        """
        Apply the exact-discretization CIR-type update for a unit time step.

        `self.a` (kappa) is a continuous-time reversion RATE, not a per-step
        fraction: the discrete drift closes fraction `1 - exp(-kappa)` of the
        gap to `b` per step (the plain Euler scheme used `kappa` itself, which
        overshoots and diverges for kappa >= 2 -- about half the calibrated
        mixture -- and over-reverts shocks for the rest). The diffusion term is
        scaled to match the true one-step variance of the underlying OU-type
        process, `sigma^2 * (1 - exp(-2*kappa)) / (2*kappa)`, which saturates
        (shrinks relative to the Euler sigma^2) as kappa grows; fixing only the
        drift without this would let fast-reverting draws back in with
        variance up to ~2.6x too high. `noise` is unit-variance, so it
        multiplies the resulting standard deviation.

        Args:
            prev_val: Previous value of the variable
            b: Long-term mean
            noise: Unit-variance noise term

        Returns:
            Next value according to the exact-discretization CIR-type update
        """
        if self.use_jax:
            drift_frac = -jnp.expm1(-self.a)
            noise_var_ratio = -jnp.expm1(-2 * self.a) / (2 * self.a)
            next_val = (prev_val + drift_frac * (b - prev_val)
                        + self.sigma * jnp.sqrt(noise_var_ratio) * noise * jnp.sqrt(prev_val))
            return next_val
        else:
            drift_frac = -np.expm1(-self.a)
            noise_var_ratio = -np.expm1(-2 * self.a) / (2 * self.a)
            next_val = (prev_val + drift_frac * (b - prev_val)
                        + self.sigma * np.sqrt(noise_var_ratio) * noise * np.sqrt(prev_val))
            return next_val

def _make_cyclical_factor() -> Callable:
    """Build the per-equation time-modulation factor c(t) for the CIR mean.

    Returns a callable c(time) -> float. With DEFAULT_CYCLICAL the factor is
        c(t) = 1 + A * sin(omega * t + phi)
    so the reversion target becomes b(t) = b * c(t): a mean-preserving cyclical
    modulation (time-average of sin over a period is 0, so the marginal level
    still matches the calibrated theta distribution). A, omega, phi are sampled
    per structural equation; omega is chosen so the interventional window of
    DEFAULT_INT_POOL steps shows n_cyc full cycles with n_cyc ~
    U(CYCLICAL_NCYC_RANGE). The random phase phi also absorbs the warmup offset
    between dynamics-time (the absolute index passed to the equation) and the
    saved x time labels. When DEFAULT_CYCLICAL is False the factor is identically
    1 and *no* RNG is drawn (preserving the legacy random stream).

    The returned callable carries a `.knobs` attribute = (A, omega, phi, n_cyc)
    (or None when disabled) for introspection/plotting.
    """
    if not DEFAULT_CYCLICAL:
        c = lambda time: 1.0
        c.knobs = None
        return c
    A = random.uniform(*CYCLICAL_AMP_RANGE)
    n_cyc = random.uniform(*CYCLICAL_NCYC_RANGE)
    omega = 2.0 * np.pi * n_cyc / DEFAULT_INT_POOL
    phi = random.uniform(0.0, 2.0 * np.pi)

    def c(time):
        return 1.0 + A * np.sin(omega * time + phi)

    c.knobs = (A, omega, phi, n_cyc)
    return c


def f_cir_linear(parents: List[str]) -> Callable:
    """
    Creates a linear Cox-Ingersoll-Ross (CIR) structural equation.

    This function generates a structural equation based on the CIR model, which is commonly
    used in financial mathematics for modeling interest rates and other time series. The model
    includes mean reversion, time dependency, and state-dependent volatility.

    The equation has the form:
    dx = a(b - x)dt + σ√|x|dW

    where:
    - a is the rate of mean reversion
    - b is the long-term mean (influenced by parent variables and time)
    - σ is the volatility parameter
    - W is a noise term

    Args:
        parents: List of parent variable names that influence this variable

    Returns:
        A function that computes the next value of this variable given its previous value,
        current time, and parent values

    Note:
        The generated function has the signature f(prev_val, time, **kwargs) where:
        - prev_val is the previous value of the variable
        - time is the current time step
        - kwargs should contain values for all parent variables

        Parents are divided into exogenous (starting with 'U') and endogenous variables.
    """
    # Get CIR parameters
    params = CIRParameters.sample(use_jax=False)
    while params.b > 5:
        params = CIRParameters.sample(use_jax=False)

    # Split parents into exogenous and endogenous
    exo, endo = split_parents(parents)

    # Generate weights for endogenous variables ensure the weights are close to the sampled b
    
    weights_raw = jax.nn.softmax(jnp.array([random.uniform(0.3,3) for _ in range(len(endo)+1)]))
    weights = {e: weights_raw[i] for i,e in enumerate(endo)}

    # Per-equation cyclical time-modulation of the long-run mean b(t) = b * cyc(t).
    cyc = _make_cyclical_factor()

    # take default value if no causal parents
    if len(endo) == 0:
        def f(prev_val, time, **kwargs):
            noise = np.array([kwargs[n] for n in exo]).sum()/jnp.sqrt(len(exo))
            return params.apply_cir_formula(prev_val, params.b * cyc(time), noise)
    else:
        def f(prev_val, time, **kwargs):
            # Calculate long-term mean (b) as a function of parent variables and time
            b = np.array([weights[n] * kwargs[n] for n in endo]+[weights_raw[-1]*params.b]).sum() #+ weights['time'] * time
            # print('-',np.array([weights[n] * kwargs[n] for n in endo]+[weights_raw[-1]*params.b]).sum() )
            # print(b)
            # print(params.b)
            b = b * cyc(time)  # cyclical, mean-preserving time modulation
            # Calculate noise term from exogenous variables and rescalte to unit variance
            noise = np.array([kwargs[n] for n in exo]).sum()/jnp.sqrt(len(exo))

            # Apply CIR model formula
            return params.apply_cir_formula(prev_val, b, noise)
    f.weights = weights_raw
    f.kappa = params.a
    f.theta = params.b
    f.sigma = params.sigma
    f.cyclical = cyc.knobs
    return f

def f_cir_nonlinear(parents: List[str]) -> Callable:
    """
    Creates a non-linear Cox-Ingersoll-Ross (CIR) structural equation using a neural network.

    This function extends the CIR model by using a two-layer neural network to compute the
    long-term mean (b) as a non-linear function of parent variables and time. This allows
    for more complex relationships between variables than the linear CIR model.

    The neural network has:
    - An input layer with weights for each endogenous variable and time
    - A hidden layer with tanh activation
    - An output layer with tanh activation

    The final CIR equation has the form:
    dx = a(b - x)dt + σ√|x|dW

    where b is computed using the neural network.

    Args:
        parents: List of parent variable names that influence this variable

    Returns:
        A function that computes the next value of this variable given its previous value,
        current time, and parent values

    Note:
        The generated function has the signature f(prev_val, time, **kwargs) where:
        - prev_val is the previous value of the variable
        - time is the current time step
        - kwargs should contain values for all parent variables

        This implementation uses JAX for efficient neural network computations.
    """
    # Get CIR parameters with JAX arrays
    params = CIRParameters.sample(use_jax=False)

    # Split parents into exogenous and endogenous
    exo, endo = split_parents(parents)

    # Initialize neural network weights
    # Second layer weights (NxN matrix)
    weights2 = (jnp.array(np.random.rand(DEFAULT_NEURAL_NET_SIZE, DEFAULT_NEURAL_NET_SIZE)))

    # First layer weights (dictionary mapping each input to a vector of N weights)
    weights1 = {e: jnp.array([
            random.choice(jnp.array([ random.uniform(0.1, 1)]))
            for _ in range(DEFAULT_NEURAL_NET_SIZE)
        ]) for e in endo}
    
    # last layer
    weights3 = (jnp.array(np.random.rand(1, DEFAULT_NEURAL_NET_SIZE)))

    # Time weights. The NN time channel stays disabled; time-dependence of the
    # mean is injected separately through the cyclical factor cyc(t) below so it
    # is controllable and shared with the linear variant.
    weights1['time'] = jnp.array([0 for _ in range(DEFAULT_NEURAL_NET_SIZE)])#jnp.array([
      #  random.choice([random.uniform(-0.002, -0.0005), random.uniform(0.0005, 0.002)])
      #  for _ in range(DEFAULT_NEURAL_NET_SIZE)
    #])

    # Per-equation cyclical time-modulation of the long-run mean b(t) = b * cyc(t).
    cyc = _make_cyclical_factor()

    if len(endo) == 0:
        def f(prev_val, time, **kwargs):
            noise = np.array([kwargs[n] for n in exo]).sum()/jnp.sqrt(len(exo))
            return params.apply_cir_formula(prev_val, params.b * cyc(time), noise)
    else:
        def f(prev_val, time, **kwargs):
            # Add time to kwargs for neural network input
            kwargs['time'] = time

            # First layer: weighted inputs
            input = jnp.array([weights1[n] * kwargs[n] for n in endo+['time']])

            # Sum inputs and apply tanh activation
            h1 = input.sum(axis=0)
            h1 = jnp.tanh(h1)*2  # Scale to [0, b]

            # Second layer: matrix multiplication and tanh activation
            h2 = weights2 @ h1
            h2 = jnp.tanh(h2)*2 # Scale to [0, b]

            # Compute long-term mean (b) from neural network output
            b = weights3 @ h2
            b = b[0]*params.b + params.b # Scale to [0, 2b]
            b = b * cyc(time)  # cyclical, mean-preserving time modulation

            # Calculate noise term from exogenous variables
            noise = np.array([kwargs[n] for n in exo]).sum()/jnp.sqrt(len(exo))

            # Apply CIR model formula
            return params.apply_cir_formula(prev_val, b, noise)
    f.cyclical = cyc.knobs
    return f


def topological_sort_with_cliques(graph: nx.DiGraph) -> List[set]:
    """
    Performs a topological sort on a directed graph that may contain cycles.

    In a standard topological sort, cycles are not allowed. This function handles cycles
    by first identifying strongly connected components (SCCs) in the graph, which are
    subgraphs where every node is reachable from every other node. Each SCC is treated
    as a single unit in the topological ordering.

    The function returns a list of sets, where each set contains the nodes in an SCC,
    and the list is ordered according to the topological dependencies between SCCs.

    Args:
        graph: A directed graph (NetworkX DiGraph object)

    Returns:
        A list of sets, where each set contains nodes that form a strongly connected
        component, and the list is ordered according to topological dependencies

    Note:
        This function is particularly useful for causal models with feedback loops,
        where standard topological sorting would fail.
    """
    # Step 1: Identify strongly connected components (SCCs)
    sccs = list(nx.strongly_connected_components(graph))

    # Step 2: Create a new graph where each SCC is a single node
    condensed_graph = nx.condensation(graph)

    # Step 3: Perform topological sort on the condensed graph
    topo_sorted_nodes = list(nx.topological_sort(condensed_graph))

    # Step 4: Map the sorted nodes back to the original SCCs
    sorted_sccs = [sccs[node] for node in topo_sorted_nodes]

    return sorted_sccs



def make_scm(nodes: int, edge_prob: float, confounding: bool = True, seed: int = 42) -> cp.StructuralCausalModel:
    """
    Creates a random structural causal model (SCM) with potential cycles and confounding.

    This function generates a random directed graph using the Erdős–Rényi model, where each
    possible edge is included with probability `edge_prob`. It then adds exogenous (noise)
    variables for each endogenous variable and optionally adds confounding effects.

    The resulting SCM uses non-linear CIR models for the structural equations, which makes
    it suitable for time series data generation.

    Args:
        nodes: Number of endogenous nodes in the SCM
        edge_prob: Probability of including each possible edge between nodes
        confounding: If True, adds random confounding effects where exogenous variables
                    can affect multiple endogenous variables
        seed: Random seed for reproducibility

    Returns:
        A StructuralCausalModel object from the CausalPlayground library

    Note:
        The initial values of endogenous variables are set to random values around 100.
        The model uses non-linear CIR functions for all structural equations.
    """
    # Create endogenous nodes using Erdős–Rényi random graph model
    graph = nx.fast_gnp_random_graph(nodes, edge_prob, directed=True, create_using=nx.DiGraph, seed=seed)
    for n in graph.nodes:
        graph.nodes[n]["type"] = 'endo' 
    # Convert node IDs to strings
    nx.relabel_nodes(graph, {n: str(n) for n in range(nodes)}, copy=False)
    endo_nodes = [str(n) for n in range(nodes)]

    # Create exogenous (noise) nodes, one for each endogenous node
    exo_nodes = [f"U{x}" for x in graph.nodes]
    [graph.add_node(u, type="exo") for u in exo_nodes]

    # Connect each exogenous node to its corresponding endogenous node
    [graph.add_edge(f'U{x}', x) for x in endo_nodes]

    if confounding:
        # Randomly generate confounding edges from exogenous to endogenous nodes
        # (excluding the direct connections already created)
        all_combos = [(exo, endo) for exo in exo_nodes for endo in endo_nodes if exo[-1] != endo]
    else:
        all_combos = []
    for e in all_combos:
        epsilon = random.random()
        if epsilon < edge_prob:
            graph.add_edge(e[0], e[1])

    # Create an SCM generator with the defined structural equation functions
    scm_gen = cp.SCMGenerator(all_functions={'linear_cir': f_cir_linear, 'nonlinear_cir': f_cir_nonlinear}, seed=seed)

    # Generate the SCM from the graph, using non-linear CIR functions and standard normal noise
    scm = scm_gen.create_scm_from_graph(graph, possible_functions=['linear_cir'], 
                                        exo_distribution=random.normal, 
                                        exo_distribution_kwargs={'loc': 0, 'scale': 1})

    # Initialize endogenous variables at the calibrated CIR x0 scale (~0.5-0.8),
    # matching prev_vals in sample_scm_trajectory. Cross-cycle reads within an
    # SCC's first fixed-point sweep read scm.endogenous_vars directly (not
    # prev_vals) for partner nodes not yet updated this sweep, so a stale ~100
    # seed here blows the CIR reversion target b = w . 100 far outside
    # VALUE_RANGE and gets every cyclic SCM's first run discarded.
    for node in scm.endogenous_vars:
        scm.endogenous_vars[node] = CIRParameters.sample(use_jax=False).x0

    return scm

def sample_cyclic_TS_scm(scm: cp.StructuralCausalModel, prev_vals: Dict[str, float], time: int, FP_iterations: int) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Samples one time step from a cyclic time series structural causal model.

    This function updates the values of all variables in the SCM for a single time step.
    It handles cyclic dependencies by using the topological ordering of strongly connected
    components and applying a fixed-point iteration method for components with cycles.

    The process works as follows:
    1. Update all exogenous (noise) variables by sampling from their distributions
    2. Determine the topological ordering of strongly connected components
    3. For each component in the ordering:
       a. If the component has only one node, update it once
       b. If the component has multiple nodes (a cycle), perform fixed-point iterations

    Args:
        scm: The structural causal model to sample from
        prev_vals: Dictionary mapping variable names to their previous values
        time: Current time step
        FP_iterations: Number of fixed-point iterations for cyclic components

    Returns:
        A tuple containing:
        - Dictionary of updated endogenous variable values
        - Dictionary of updated exogenous variable values

    Note:
        For cyclic components, the fixed-point iteration may not converge to a true fixed
        point in the specified number of iterations, but in practice, a small number of
        iterations often provides a good approximation.
    """
    # Update exogenous variables by sampling from their distributions
    for key in scm.exogenous_vars:
        dist = scm.exogenous_distributions[key]
        res = dist[0](**dist[1])
        scm.exogenous_vars[key] = res

    # Get the causal graph structure and determine topological ordering of components
    structure_model = scm.create_graph()
    node_order = topological_sort_with_cliques(structure_model)

    # Remove exogenous variables from the ordering (they're already updated)
    [node_order.remove({n}) for n in scm.exogenous_vars]

    # Propagate causal effects along the topological ordering
    for component in node_order:
        # Convert set to list for indexing
        component_nodes = list(component)
        params = {}

        # Determine number of iterations:
        # - Single node: just one update
        # - Multiple nodes (cycle): use fixed-point iteration
        iterations = 1 if len(component_nodes) == 1 else FP_iterations

        # Perform fixed-point iteration for this component
        for _ in range(iterations):
            for i in range(len(component_nodes)):
                # Collect parameter values for the structural equation
                for param in scm.functions[component_nodes[i]][1]:
                    param_var = scm.functions[component_nodes[i]][1][param]
                    if param_var in scm.endogenous_vars:
                        params[param] = scm.endogenous_vars[param_var]
                    else:
                        params[param] = scm.exogenous_vars[param_var]

                # Update variable according to its structural equation
                scm.endogenous_vars[component_nodes[i]] = scm.functions[component_nodes[i]][0](
                    prev_vals[component_nodes[i]], time, **params
                )

    # Return copies of the variable dictionaries
    return dict(scm.endogenous_vars), dict(scm.exogenous_vars)

def process_graph_for_output(scm: cp.StructuralCausalModel, n_nodes: int) -> np.ndarray:
    """
    Process the causal graph for output by removing exogenous nodes and adding time as a node.

    Args:
        scm: The structural causal model
        n_nodes: Number of nodes in the SCM

    Returns:
        Adjacency matrix of the processed graph
    """
    # Extract the causal graph structure
    graph = scm.create_graph()

    # Remove exogenous nodes from the graph
    exo_nodes = [f"U{x}" for x in range(n_nodes)]
    [graph.remove_node(n) for n in exo_nodes]

    # Convert to adjacency matrix and add time as a node
    graph = nx.adjacency_matrix(graph).toarray()

    # Add row for time (time affects all variables)
    graph = np.append(graph, [[1 for _ in range(n_nodes)]], axis=0)

    # Add column for time (nothing affects time)
    graph = np.append(graph, np.array([[0 for _ in range(n_nodes+1)]]).T, axis=1)

    # Time doesn't affect itself
    graph[-1][-1] = 0

    return graph

def create_intervention_vector(intervention_vars: List[str], intervention_values: List[float], n_nodes: int) -> jnp.ndarray:
    """
    Create a vector representation of interventions.

    Args:
        intervention_vars: List of variable names to intervene on
        intervention_values: List of values to set for the intervention variables
        n_nodes: Number of nodes in the SCM

    Returns:
        Vector representation of interventions
    """
    intervention_vector = jnp.zeros(shape=(n_nodes+1))
    indices = [int(var) for var in intervention_vars]
    if len(indices) == 0:
        return intervention_vector
    else:
        return intervention_vector.at[jnp.array(indices)].set(jnp.array(intervention_values))

def simulate_time_step(
    scm: cp.StructuralCausalModel, 
    prev_vals: Dict[str, float], 
    time_index: int, 
    fp_iterations: int = DEFAULT_FP_ITERATIONS
) -> Dict[str, float]:
    """
    Simulate one time step of the SCM and check for exploding values.

    Args:
        scm: The structural causal model
        prev_vals: Dictionary of previous variable values
        time_index: Current time index
        fp_iterations: Number of fixed-point iterations for cyclic components

    Returns:
        Dictionary of updated variable values

    Raises:
        ValueError: If values explode beyond the acceptable range
    """
    # Sample the next state of the SCM
    sample = sample_cyclic_TS_scm(scm, prev_vals, time=time_index, FP_iterations=fp_iterations)[0]

    # Check for exploding values
    if not check_value_range(sample): # and time_index > DEFAULT_WARMUP:
        if nx.is_directed_acyclic_graph(scm.create_graph()):
            raise ValueError('the values are exploding with DAG')
        elif not  nx.is_directed_acyclic_graph(scm.create_graph()):
            raise ValueError('the values are exploding with cyclic graph')
        else: 
            raise ValueError('the values are exploding')

    return sample

def format_sample_for_output(sample: Dict[str, float], time_index: int) -> List[float]:
    """
    Format a sample for output by converting to a list and adding time index.

    Args:
        sample: Dictionary of variable values
        time_index: Current time index

    Returns:
        List of values with time index appended
    """
    # Convert sample to a list of values
    formatted_sample = [float(value) for key, value in sample.items()]

    # Add time index
    formatted_sample.append(time_index)

    return formatted_sample

def apply_intervention(
    scm: cp.StructuralCausalModel, 
    intervention_vars: List[str]
) -> List[float]:
    """
    Apply interventions to the SCM.

    Args:
        scm: The structural causal model
        intervention_vars: List of variable names to intervene on

    Returns:
        The values that have been used as b for the interventions
    """
    if not intervention_vars:
        return []
    # sample new variance addition  for each intervened variable
    if DEFAULT_INTERVENTION_TYPE == 'variance':
        intervention_values = {var: random.normal(0.8, 0.4) for var in intervention_vars}
    elif DEFAULT_INTERVENTION_TYPE == 'mean':
        intervention_values = {var: random.normal(0.2, 0.05) for var in intervention_vars}

    def _make_f(var):
        # exo, endo = split_parents(parents)
        func = scm.functions[var][0]
        def f(prev_val, time,  **kwargs):
            X = func(prev_val, time, **kwargs)
            if DEFAULT_INTERVENTION_TYPE == 'variance':
                return random.normal(X, func.sigma*intervention_values[var])
            elif DEFAULT_INTERVENTION_TYPE == 'mean':
                return X + X*intervention_values[var]
        return f
    
    scm.do_interventions([
        (var, (_make_f(var), scm.functions[var][1])) for var in  intervention_vars ])
    return list(intervention_values.values())

def sample_scm_trajectory(
    scm: cp.StructuralCausalModel,
    intervention_vars: List[str],
    # intervention_values: List[float],
    n_obs_samples: int = DEFAULT_N_OBS_SAMPLES,
    n_int_samples: int = DEFAULT_N_INT_SAMPLES,
    n_int_trajectories: int = DEFAULT_N_INT_TRAJECTORIES,
    obs_pool: int = DEFAULT_OBS_POOL,
    int_pool: int = DEFAULT_INT_POOL,
    warmup: int = DEFAULT_WARMUP,
    fp_iterations: int = DEFAULT_FP_ITERATIONS,
    verbose: bool = True
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Generates a time series trajectory from a structural causal model with an optional intervention.

    This function creates a random SCM, simulates it for a specified number of time steps,
    applies an intervention at a specified time point, and continues the simulation. It returns
    both the pre-intervention (observational) and post-intervention data, along with the causal
    graph structure and a vector representing the interventions.

    The simulation includes a warmup period to allow the system to reach a stable state before
    recording data. The function also checks for exploding values and raises an error if they occur.

    Args:
        intervention_vars: List of variable names to intervene on
        intervention_values: List of values to set for the intervention variables
        intervention_time: Time step at which to apply the intervention (relative to the end of warmup)
        n_obs_samples: Number of observational time steps to simulate (after warmup)
        n_int_samples: Number of interventional time steps to simulate 
        n_int_trajectories: How often the interventional trajectories should be resampled.
        n_nodes: Number of nodes in the SCM
        p: Probability of edges in the random graph
        warmup: Number of warmup steps before recording data
        fp_iterations: Number of fixed-point iterations for cyclic components

    Returns:
        A tuple containing:
        - Array of observational data (pre-intervention)
        - Array of interventional data (post-intervention)
        - Array representing the causal graph adjacency matrix (with time as an additional node)
        - Array representing the intervention values

    Raises:
        ValueError: If the simulation produces values outside the acceptable range
        AssertionError: If the number of intervention variables and values don't match

    Note:
        Each row in the data arrays represents a time step, and each column represents a variable,
        with the last column being the time index.
    """


    assert obs_pool >= n_obs_samples, "obs_pool must be >= n_obs_samples"
    assert int_pool >= n_int_samples, "int_pool must be >= n_int_samples"

    # Initialize variable values
    prev_vals = {str(n):  CIRParameters.sample(use_jax=False).x0 for n in range(len(scm.endogenous_vars))}

    # --- Generate the full observational pool (length obs_pool, time labels 0..obs_pool-1) ---
    obs_pool_samples = []
    for i in tqdm(range(warmup + obs_pool), disable=not verbose):
        sample = simulate_time_step(scm, prev_vals, i, fp_iterations)
        prev_vals = sample
        if i >= warmup:
            obs_pool_samples.append(format_sample_for_output(sample, i - warmup))

    last_obs_value = prev_vals
    intervention_values = apply_intervention(scm, intervention_vars)

    # --- Generate the full interventional pools (length int_pool per trajectory,
    #     time labels obs_pool..obs_pool+int_pool-1) ---
    int_pool_samples_per_traj = []  # list of lists
    for _ in range(n_int_trajectories):
        prev_vals = last_obs_value  # reset trajectory
        traj_samples = []
        for i in range(warmup + obs_pool, warmup + obs_pool + int_pool):
            sample = simulate_time_step(scm, prev_vals, i, fp_iterations)
            prev_vals = sample
            traj_samples.append(format_sample_for_output(sample, i - warmup))
        int_pool_samples_per_traj.append(traj_samples)

    # --- Subsample observational pool: uniform random K_obs of obs_pool, sorted by time ---
    obs_indices = np.sort(random.choice(obs_pool, size=n_obs_samples, replace=False))
    dm_samples = [obs_pool_samples[i] for i in obs_indices]

    # --- Subsample each interventional trajectory: uniform random K_int of int_pool, sorted ---
    x_samples = []
    for traj_samples in int_pool_samples_per_traj:
        int_indices = np.sort(random.choice(int_pool, size=n_int_samples, replace=False))
        x_samples.extend([traj_samples[i] for i in int_indices])

    # Process graph for output
    graph = process_graph_for_output(scm, len(scm.endogenous_vars))

    # Create intervention vector
    intervention_vector = create_intervention_vector(intervention_vars, intervention_values, len(scm.endogenous_vars))

    return (
        jnp.array(dm_samples),       # Observational data (n_obs_samples, V+1)
        jnp.array(x_samples),        # Interventional data (n_int_trajectories*n_int_samples, V+1)
        jnp.array(graph),            # Causal graph
        intervention_vector          # Intervention vector
    )

def generate_powerset(n_nodes: int) -> List[List[str]]:
    """
    Generate all possible combinations of intervention variables.

    Args:
        n_nodes: Number of nodes in the SCM

    Returns:
        List of all possible combinations of node names
    """
    node_names = [str(i) for i in range(n_nodes)]
    return [list(s) for s in itertools.chain.from_iterable(
        itertools.combinations(node_names, r) for r in range(len(node_names)+1)
    )]

def _generation_worker(args: Tuple) -> Tuple[List, int]:
    """Worker that generates n_runs_per_scm datasets from one SCM. Must be top-level for pickling."""
    (seed, n_nodes, edge_prob, n_runs_per_scm, n_obs_samples, n_int_samples,
     n_int_trajectories, obs_pool, int_pool) = args
    random.seed(seed)
    CIRParameters.seed(seed)

    powerset = generate_powerset(n_nodes)
    scm = make_scm(n_nodes, edge_prob, seed=seed, confounding=DEFAULT_CONFOUNDING)

    results = []
    explosions = 0
    for _ in range(n_runs_per_scm):
        # do_interventions() is called inside generate_single_dataset (via
        # apply_intervention) and mutates scm.functions in place. Since we
        # reuse the same scm across n_runs_per_scm, undo it unconditionally
        # -- including on ValueError, which can be raised after the
        # intervention was already applied -- so every run's observational
        # phase starts from the true (uninterrupted) structural equations.
        try:
            dataset = generate_single_dataset(
                scm, powerset, n_nodes, n_obs_samples, n_int_samples, n_int_trajectories,
                obs_pool=obs_pool, int_pool=int_pool, verbose=False
            )
            results.append(dataset)
        except ValueError:
            explosions += 1
        finally:
            scm.undo_interventions()
    return results, explosions


def generate_datasets(
    n_datasets: int = DEFAULT_N_DATASETS,
    n_nodes: int = DEFAULT_N_NODES,
    edge_prob: float = DEFAULT_EDGE_PROBABILITY,
    n_obs_samples: int = DEFAULT_N_OBS_SAMPLES,
    n_int_samples: int = DEFAULT_N_INT_SAMPLES,
    n_int_trajectories: int = DEFAULT_N_INT_TRAJECTORIES,
    n_runs_per_scm: int = DEFAULT_N_RUNS_PER_SCM,
    obs_pool: int = DEFAULT_OBS_POOL,
    int_pool: int = DEFAULT_INT_POOL,
    save_file: str = DEFAULT_SAVE_FILE,
    n_workers: int = None,
) -> None:
    """
    Generate multiple datasets with random interventions and save them to a file.

    Args:
        n_datasets: Number of datasets to generate
        n_nodes: Number of nodes in each SCM
        edge_prob: Probability of edges in the random graph
        n_obs_samples: Number of observational time steps to simulate (after warmup)
        n_int_samples: Number of interventional time steps to simulate
        n_int_trajectories: How often the interventional trajectories should be resampled.
        save_file: Path to save the generated datasets
        n_workers: Number of parallel worker processes (default: all CPU cores)
    """
    if n_workers is None:
        n_workers = os.cpu_count()

    data = []
    explosions = 0
    seed_iter = itertools.count(start=42)

    def make_args() -> Tuple:
        return (next(seed_iter), n_nodes, edge_prob, n_runs_per_scm,
                n_obs_samples, n_int_samples, n_int_trajectories,
                obs_pool, int_pool)

    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as executor:
        # Keep 2× n_workers tasks in flight at all times
        pending = {executor.submit(_generation_worker, make_args())
                   for _ in range(n_workers * 2)}

        while len(data) < n_datasets:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                results, expl = fut.result()
                explosions += expl
                data.extend(results)
                print(f'{len(data)}/{n_datasets} datasets collected.')
            # Refill the pool
            while len(pending) < n_workers * 2 and len(data) < n_datasets:
                pending.add(executor.submit(_generation_worker, make_args()))

    data = data[:n_datasets]
    print(f"{explosions} series discarded due to exploding values.")
    split_and_save(data, save_file)

def split_and_save(data, save_file,
                   train_ratio=DEFAULT_TRAIN_RATIO,
                   val_ratio=DEFAULT_VAL_RATIO,
                   test_ratio=DEFAULT_TEST_RATIO,
                   seed=DEFAULT_SPLIT_SEED):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-9, "Split ratios must sum to 1.0"
    rng = random.default_rng(seed)
    idx = rng.permutation(len(data))
    n = len(data)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    train_d = [data[i] for i in idx[:n_train]]
    val_d   = [data[i] for i in idx[n_train:n_train + n_val]]
    test_d  = [data[i] for i in idx[n_train + n_val:]]
    base = save_file[:-7] if save_file.endswith('.joblib') else save_file
    for name, split in [('train', train_d), ('val', val_d), ('test', test_d)]:
        path = f"{base}_{name}.joblib"
        joblib.dump(split, path)
        print(f"{name}: {len(split)} samples -> {path}")


def generate_single_dataset(
    scm: cp.StructuralCausalModel,
    powerset: List[List[str]],
    n_nodes: int,
    n_obs_samples: int,
    n_int_samples: int,
    n_int_trajectories: int,
    obs_pool: int = DEFAULT_OBS_POOL,
    int_pool: int = DEFAULT_INT_POOL,
    verbose: bool = True
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Generate a single dataset with random interventions.

    Args:
        powerset: List of all possible combinations of node names
        n_nodes: Number of nodes in the SCM
        edge_prob: Probability of edges in the random graph
        intervention_time: Time step at which to apply the intervention
        n_samples: Number of time steps to simulate

    Returns:
        A tuple containing observational data, interventional data, graph, and intervention vector

    Raises:
        ValueError: If the simulation produces values outside the acceptable range
    """
    # Randomly select variables to intervene on
    intervention_vars = [random.choice([str(i) for i in range(n_nodes)])] #powerset[random.choice(range(len(powerset)))]

    # Generate a trajectory with the selected intervention
    return sample_scm_trajectory(
        scm=scm,
        intervention_vars=intervention_vars,
        n_obs_samples=n_obs_samples,
        n_int_samples=n_int_samples,
        n_int_trajectories=n_int_trajectories,
        obs_pool=obs_pool,
        int_pool=int_pool,
        verbose=verbose
    )

if __name__ == "__main__":
    """
    Main script execution - generates multiple datasets with random interventions.

    This script:
    1. Creates multiple time series datasets from random SCMs
    2. For each dataset, randomly selects variables to intervene on
    3. Applies random intervention values
    4. Saves all datasets to a joblib file for later use

    The datasets can be used for training causal effect estimation models.

    To customize the generation process, modify the constants at the top of the file
    or pass different parameters to the generate_datasets function.
    """
    # Generate datasets using default parameters
    generate_datasets()
