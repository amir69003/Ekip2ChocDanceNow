from typing import final

import numpy as np
import cv2
import os
import pickle
import sys
import math

from PIL import Image
import matplotlib.pyplot as plt
from torchvision.io import read_image

import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset
from torchvision import transforms


from VideoSkeleton import VideoSkeleton
from VideoReader import VideoReader
from Skeleton import Skeleton

torch.set_default_dtype(torch.float32)

IMAGE_SIZE = 256


class SkeToImageTransform:
    def __init__(self, image_size):
        self.imsize = image_size

    def __call__(self, ske):
        # image = Image.new('RGB', (self.imsize, self.imsize), (255, 255, 255))
        image = white_image = np.zeros((self.imsize, self.imsize, 3), dtype=np.uint8) * 255
        ske.draw(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # cv2.imshow('Image', image)
        # key = cv2.waitKey(-1)
        return image


class VideoSkeletonDataset(Dataset):
    def __init__(self, videoSke, ske_reduced, source_transform=None, target_transform=None):
        """ videoSkeleton dataset:
                videoske(VideoSkeleton): video skeleton that associate a video and a skeleton for each frame
                ske_reduced(bool): use reduced skeleton (13 joints x 2 dim=26) or not (33 joints x 3 dim = 99)
        """
        self.videoSke = videoSke
        self.source_transform = source_transform
        self.target_transform = target_transform
        self.ske_reduced = ske_reduced
        print("VideoSkeletonDataset: ",
              "ske_reduced=", ske_reduced, "=(", Skeleton.reduced_dim, " or ", Skeleton.full_dim, ")")

    def __len__(self):
        return self.videoSke.skeCount()

    def __getitem__(self, idx):
        # prepreocess skeleton (input)
        reduced = True
        ske = self.videoSke.ske[idx]
        ske = self.preprocessSkeleton(ske)
        # prepreocess image (output)
        image = Image.open(self.videoSke.imagePath(idx))
        if self.target_transform:
            image = self.target_transform(image)
        return ske, image

    def preprocessSkeleton(self, ske):
        if self.source_transform:
            ske = self.source_transform(ske)
        else:
            ske = torch.from_numpy(ske.__array__(reduced=self.ske_reduced).flatten())
            ske = ske.to(torch.float32)
            ske = ske.reshape(ske.shape[0], 1, 1)
        return ske

    def tensor2image(self, normalized_image):
        numpy_image = normalized_image.detach().cpu().numpy()
        numpy_image = np.transpose(numpy_image, (1, 2, 0))
        numpy_image = cv2.cvtColor(np.array(numpy_image), cv2.COLOR_RGB2BGR)
        denormalized_image = numpy_image * np.array([0.5, 0.5, 0.5]) + np.array([0.5, 0.5, 0.5])
        denormalized_output = denormalized_image * 1
        return denormalized_output


def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class GenNNSke26ToImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = Skeleton.reduced_dim  # 26
        self.hidden_dim = 1500
        self.output_dim = IMAGE_SIZE * IMAGE_SIZE * 3
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.Tanh()
        )
        print(self.model)

    def forward(self, z):
        # z: shape = (batch_size, 26, 1, 1)
        if z.dim() > 2:
            z = z.view(z.size(0), -1)  # aplati (batch_size, 26)
        img = self.model(z)
        img = img.view(-1, 3, IMAGE_SIZE, IMAGE_SIZE)
        return img


import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        B, C, H, W = x.size()
        y = x.mean(dim=(2, 3))
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        y = y.view(B, C, 1, 1)
        return x * y


class SpatialSelfAttention(nn.Module):
    """
    Attention spatiale
    """

    def __init__(self, channels, num_heads=4):
        super().__init__()
        if channels < num_heads:
            num_heads = 1

        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        flat_x = x.view(b, c, -1).permute(0, 2, 1)  # (B, H*W, C)
        norm_x = self.norm(flat_x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        out = flat_x + attn_out
        return out.permute(0, 2, 1).view(b, c, h, w)


import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)



class GenNNSkeImToImage(nn.Module):
    def __init__(self, input_channels=3):
        super().__init__()

        # --------- ENCODER ---------
        self.e1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.r1 = ResidualBlock(64)

        self.e2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            SEBlock(128)
        )
        self.r2 = ResidualBlock(128)

        self.e3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            SEBlock(256)
        )
        self.r3 = ResidualBlock(256)

        self.e4 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            SEBlock(512)
        )
        self.r4 = ResidualBlock(512)

        # --------- BOTTLENECK ---------
        self.attn_bottleneck = SpatialSelfAttention(512)
        self.r_bottleneck = ResidualBlock(512)

        # --------- DECODER ---------
        self.d1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            SEBlock(256)
        )
        self.r_d1 = ResidualBlock(256)

        self.d2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            SEBlock(128)
        )
        self.r_d2 = ResidualBlock(128)

        self.d3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            SEBlock(64)
        )
        self.r_d3 = ResidualBlock(64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        # --------- ENCODE ---------
        x1 = self.r1(self.e1(x))
        x2 = self.r2(self.e2(x1))
        x3 = self.r3(self.e3(x2))
        x4 = self.r4(self.e4(x3))

        # --------- BOTTLENECK ---------
        x4 = self.attn_bottleneck(x4)
        x4 = self.r_bottleneck(x4)

        # --------- DECODE ---------
        d1 = self.r_d1(self.d1(x4))
        d2 = self.r_d2(self.d2(d1))
        d3 = self.r_d3(self.d3(d2))

        return self.final(d3)



import torch.optim as optim


class GenVanillaNN():
    """ class that Generate a new image from a new skeleton posture
        Fonc generator(Skeleton)->Image
    """

    def __init__(self, videoSke, loadFromFile=False, optSkeOrImage=1, filename = 'data/Dance/nomParDefault.pth'):
        image_size = IMAGE_SIZE
        if optSkeOrImage == 1:  # skeleton_dim26 to image
            self.netG = GenNNSke26ToImage()
            src_transform = None  # transforms.Compose([ transforms.ToTensor(),
            # ])
            self.filename = filename
        else:  # skeleton_image to image
            self.netG = GenNNSkeImToImage()
            src_transform = transforms.Compose([SkeToImageTransform(image_size),
                                                transforms.ToTensor(),
                                                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                                                ])
            self.filename = filename

        tgt_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            # [transforms.Resize((64, 64)),
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        # ouput image (target) are in the range [-1,1] after normalization
        self.dataset = VideoSkeletonDataset(videoSke, ske_reduced=True, target_transform=tgt_transform,
                                            source_transform=src_transform)
        self.dataloader = torch.utils.data.DataLoader(dataset=self.dataset, batch_size=32, shuffle=True)
        if loadFromFile and os.path.isfile(self.filename):
            print("GenVanillaNN: Load=", self.filename)
            print("GenVanillaNN: Current Working Directory: ", os.getcwd())
            self.netG = torch.load(self.filename)

        # DEVICE (Apple M1, GPU CUDA or CPU)
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.netG.to(self.device)
        print("Running on:", self.device)

    # ======================================================================
    #                           TRAINING LOOP
    # ======================================================================
    def setFilename(self, filename):
        self.filename = filename

    def getFilename(self):
        return self.filename

    def train(self, n_epochs=20):

        criterion = nn.L1Loss()

        optimizer = optim.Adam(self.netG.parameters(), lr=0.0004)

        print("Start training for", n_epochs, "epochs")

        for epoch in range(n_epochs):

            epoch_loss = 0.0

            for batch_idx, (ske_src, img_tgt) in enumerate(self.dataloader):
                optimizer.zero_grad()
                ske_src = ske_src.to(self.device)



                img_tgt = img_tgt.to(self.device)

                output = self.netG(ske_src)

                loss = criterion(output, img_tgt)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            print(f"Epoch [{epoch + 1}/{n_epochs}]  Loss = {epoch_loss / len(self.dataloader):.4f}")
            if epoch % 10 == 0:
                print(f"Saving model...")
                torch.save(self.netG, self.filename)

        torch.save(self.netG, self.filename)

        print("Training completed, saved:", self.filename)

    def generate(self, ske):
        """ generator of image from skeleton """
        self.netG.eval()

        with torch.no_grad():
            ske_t = self.dataset.preprocessSkeleton(ske)
            ske_t_batch = ske_t.unsqueeze(0)  # make a batch

            # déplacer le tensor sur le même device que le modèle
            ske_t_batch = ske_t_batch.to(self.device)

            normalized_output = self.netG(ske_t_batch)
            res = self.dataset.tensor2image(normalized_output[0])
        return res


if __name__ == '__main__':
    force = False
    optSkeOrImage = 2  # use as input a skeleton (1) or an image with a skeleton drawed (2)
    n_epoch = 200  # 200
    train = 0  # False
    # train = True

    if len(sys.argv) > 1:
        filename = sys.argv[1]
        if len(sys.argv) > 2:
            force = sys.argv[2].lower() == "true"
    else:
        filename = "data/taichi1.mp4"
    print("GenVanillaNN: Current Working Directory=", os.getcwd())
    print("GenVanillaNN: Filename=", filename)
    print("GenVanillaNN: Filename=", filename)

    targetVideoSke = VideoSkeleton(filename)
    filename_model = 'data/Dance/DanceGenVanillaSkeim_test4.pth'
    if train:
        # Train
        gen = GenVanillaNN(targetVideoSke, loadFromFile=False, optSkeOrImage=optSkeOrImage, filename=filename_model)
        gen.train(n_epoch)
    else:
        gen = GenVanillaNN(targetVideoSke, loadFromFile=True, optSkeOrImage=optSkeOrImage, filename=filename_model)  # load from file

    filename = "data/taichi2.mp4"

    testVideoSke = VideoSkeleton(filename)

    # Test with a second video
    for i in range(targetVideoSke.skeCount()):
        image = gen.generate(targetVideoSke.ske[i])

        print("Image shape:", image.shape)
        # image = image*255
        nouvelle_taille = (256, 256)
        #image = cv2.resize(image, nouvelle_taille)
        cv2.imshow('Image', image)
        key = cv2.waitKey(3)
