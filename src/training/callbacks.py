"""
Custom callbacks for training.
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np


class MetricsCallback(keras.callbacks.Callback):
    """
    Custom callback to log additional metrics.
    """
    
    def on_epoch_end(self, epoch, logs=None):
        """Log metrics at end of epoch."""
        if logs is None:
            logs = {}
        # Add custom metrics logging here
        pass


class LearningRateScheduler(keras.callbacks.Callback):
    """
    Custom learning rate scheduler.
    """
    
    def __init__(self, schedule):
        super().__init__()
        self.schedule = schedule
    
    def on_epoch_begin(self, epoch, logs=None):
        """Adjust learning rate at beginning of epoch."""
        lr = self.schedule(epoch)
        keras.backend.set_value(self.model.optimizer.lr, lr)

