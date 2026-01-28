import numpy as np
import cv2
import os
import pickle
import sys

from VideoSkeleton import VideoSkeleton
from VideoSkeleton import combineTwoImages
from VideoReader import VideoReader
from Skeleton import Skeleton
from GenNearest import GenNeirest
from GenVanillaNN import *

from GenGAN import *

class DanceDemo:
    """The animation/posture from self.source is applied to character define self.target using self.gen"""

    def __init__(self, filename_src, typeOfGen=2, filename="data/Dance/best_modele.pth",
                 filename_tgt="data/taichi1.mp4", mod_frame=5):

        self.mod_frame = mod_frame
        self.target = VideoSkeleton(filename_tgt, forceCompute=False, modFrame=self.mod_frame)
        self.source = VideoReader(filename_src)
        self.filename = filename

        if typeOfGen == 1:           # Nearest
            print("Generator: GenNeirest")
            self.generator = GenNeirest(self.target)

        elif typeOfGen == 2:         # VanillaNN ske->img
            print("Generator: GenVanillaNN (ske->img)")
            self.generator = GenVanillaNN(self.target, loadFromFile=True, optSkeOrImage=1, filename=filename)

        elif typeOfGen == 3:         # VanillaNN img-ske->img
            print("Generator: GenVanillaNN (img-ske->img)")
            self.generator = GenVanillaNN(self.target, loadFromFile=True, optSkeOrImage=2, filename=filename)

        elif typeOfGen == 4:         # GAN
            print("Generator: GenGAN")
            self.generator = GenGAN(self.target, loadFromFile=True, filename=filename)

        else:
            raise ValueError("DanceDemo: typeOfGen error!!!")


    def draw(self):
        ske = Skeleton()
        image_err = np.zeros((256, 256, 3), dtype=np.uint8)
        image_err[:, :] = (0, 0, 255)  # (B, G, R)
        for i in range(self.source.getTotalFrames()):
            image_src = self.source.readFrame()
            if i%5 == 0:
                isSke, image_src, ske = self.target.cropAndSke(image_src, ske)
                if isSke:
                    ske.draw(image_src)
                    image_tgt = self.generator.generate(ske)            # GENERATOR !!!
                    image_tgt = image_tgt*255
                    image_tgt = cv2.resize(image_tgt, (256, 256))
                else:
                    image_tgt = image_err
                image_combined = combineTwoImages(image_src, image_tgt)
                image_combined = cv2.resize(image_combined, (512, 256))
                cv2.imshow('Image', image_combined)
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q'):
                    break
                if key & 0xFF == ord('n'):
                    self.source.readNFrames( 100 )
        cv2.destroyAllWindows()



if __name__ == '__main__':
    # NEAREST = 1
    # VANILLA_NN_SKE = 2
    # VANILLA_NN_Image = 3
    # GAN = 4
    GEN_TYPE = 4
    ddemo = DanceDemo("data/taichi2_full.mp4", GEN_TYPE, filename="data/Dance/DanceGenGAN_Best.pth")
    #ddemo = DanceDemo("data/taichi2.mp4", GEN_TYPE)
    #ddemo = DanceDemo("data/karate1.mp4", GEN_TYPE)
    ddemo.draw()
