
import numpy as np
import cv2
import os
import pickle
import sys
import math

from VideoSkeleton import VideoSkeleton
from VideoReader import VideoReader
from Skeleton import Skeleton



class GenNeirest:
    """ class that Generate a new image from videoSke from a new skeleton posture
       Fonc generator(Skeleton)->Image
       Neirest neighbor method: it select the image in videoSke that has the skeleton closest to the skeleton
    """
    def __init__(self, videoSkeTgt):
        self.videoSkeletonTarget = videoSkeTgt

    def generate(self, ske):           
        """ generator of image from skeleton """
        # TP-TODO
        dist_min = 10000000
        idx_min = 0
        for i in range(self.videoSkeletonTarget.skeCount()):
            ske_i = self.videoSkeletonTarget.ske[i]
            dist_i = ske.distance(ske_i)
            if i == 0:
               pass
            else:
                if dist_i < dist_min:
                    dist_min = dist_i
                    idx_min = i
        return cv2.imread(self.videoSkeletonTarget.imagePath(idx_min))




