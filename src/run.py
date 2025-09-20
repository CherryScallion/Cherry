"""
Main execution script for training and inference.
"""

import yaml
import torch
from pathlib import Path
from models.main_model import EEGFMRIFusionModel
from training.trainer import ModelTrainer
from utils.data_loader import DataLoader