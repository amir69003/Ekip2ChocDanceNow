import os
import sys
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader
from torch.nn.utils.parametrizations import spectral_norm

from VideoSkeleton import VideoSkeleton
from Skeleton import Skeleton
from GenVanillaNN import GenNNSkeImToImage, SkeToImageTransform, VideoSkeletonDataset, IMAGE_SIZE



class ConditionalDiscriminator(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()

        input_channels = in_channels * 2

        def conv_block(in_f, out_f, stride=2, use_norm=True):
            layers = [spectral_norm(nn.Conv2d(in_f, out_f, 4, stride, 1, bias=False))]
            if use_norm:
                layers.append(nn.BatchNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            conv_block(input_channels, 64, stride=2, use_norm=False),  # 64x64
            conv_block(64, 128, stride=2),  # 32x32
            conv_block(128, 256, stride=2),  # 16x16
            conv_block(256, 512, stride=1),  # 15x15
            nn.Conv2d(512, 1, 4, 1, 1)  # Sortie 14x14
        )

    def forward(self, img, condition):
        # img: [Batch, 3, H, W], condition: [Batch, 3, H, W]
        x = torch.cat([img, condition], dim=1)  # Devient [Batch, 6, H, W]
        return self.model(x)


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.slice1 = nn.Sequential(*vgg[:4])  # relu1_2
        self.slice2 = nn.Sequential(*vgg[4:9])  # relu2_2
        self.slice3 = nn.Sequential(*vgg[9:16])  # relu3_3
        for param in self.parameters():
            param.requires_grad = False
        self.criterion = nn.L1Loss()

    def forward(self, x, y):
        x = (x + 1) / 2
        y = (y + 1) / 2
        x_f1, y_f1 = self.slice1(x), self.slice1(y)
        x_f2, y_f2 = self.slice2(x_f1), self.slice2(y_f1)
        x_f3, y_f3 = self.slice3(x_f2), self.slice3(y_f2)
        return self.criterion(x_f1, y_f1) + self.criterion(x_f2, y_f2) + self.criterion(x_f3, y_f3)


class GenGAN:
    def __init__(self, videoSke, loadFromFile=False, filename="data/Dance/DanceGenGAN_Best1.pth"):
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        print(f"--- Training on {self.device} ---")

        self.netG = GenNNSkeImToImage().to(self.device)
        self.netD = ConditionalDiscriminator().to(self.device)
        self.filename = filename

        # Transforms
        self.src_transform = transforms.Compose([
            SkeToImageTransform(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        tgt_transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        self.dataset = VideoSkeletonDataset(videoSke, ske_reduced=True, target_transform=tgt_transform,
                                            source_transform=self.src_transform)
        self.dataloader = DataLoader(self.dataset, batch_size=16, shuffle=True)

        # Optimiseurs
        # Dans __init__ :

        self.optimizerG = optim.Adam(self.netG.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.optimizerD = optim.Adam(self.netD.parameters(), lr=0.00005, betas=(0.5, 0.999))

        self.criterionL1 = nn.L1Loss()
        self.criterionVGG = VGGPerceptualLoss().to(self.device)

        if loadFromFile and os.path.isfile(self.filename):
            print(f"Loading checkpoint from {self.filename}")
            checkpoint = torch.load(self.filename, map_location=self.device)
            self.netG.load_state_dict(checkpoint['netG'])
            self.netD.load_state_dict(checkpoint['netD'])

    def train(self, n_epochs=50):
        print("Starting Training Loop...")
        for epoch in range(n_epochs):
            for i, (ske_batch, real_imgs) in enumerate(self.dataloader):
                ske_batch = ske_batch.to(self.device).float()
                real_imgs = real_imgs.to(self.device)


                self.optimizerD.zero_grad()

                # Générer des images fakes
                fake_imgs = self.netG(ske_batch)

                pred_real = self.netD(real_imgs, ske_batch)

                pred_fake = self.netD(fake_imgs.detach(), ske_batch)

                # Hinge Loss D
                loss_D_real = torch.mean(nn.ReLU()(1.0 - pred_real))
                loss_D_fake = torch.mean(nn.ReLU()(1.0 + pred_fake))
                loss_D = (loss_D_real + loss_D_fake) * 0.5

                loss_D.backward()
                self.optimizerD.step()


                self.optimizerG.zero_grad()


                pred_fake_g = self.netD(fake_imgs, ske_batch)

                loss_G_adv = -torch.mean(pred_fake_g)

                # Content Losses
                loss_L1 = self.criterionL1(fake_imgs, real_imgs)
                loss_VGG = self.criterionVGG(fake_imgs, real_imgs)

                errG = loss_G_adv + (100.0 * loss_L1) + (10.0 * loss_VGG)

                errG.backward()
                self.optimizerG.step()

                if i % 10 == 0:
                    print(
                        f"Epoch[{epoch}/{n_epochs}] Batch[{i}/{len(self.dataloader)}] Loss_D: {loss_D.item():.4f} Loss_G: {errG.item():.4f}")
                    cv2.imshow('Result', self.dataset.tensor2image(fake_imgs[0]))
                    cv2.waitKey(1)

            # Sauvegarde à la fin de chaque époque
            torch.save({'netG': self.netG.state_dict(), 'netD': self.netD.state_dict()}, self.filename)
            print(f"Checkpoint saved epoch {epoch}")

    def generate(self, ske):
        self.netG.eval()
        with torch.no_grad():
            ske_t = self.dataset.preprocessSkeleton(ske)
            fake_img = self.netG(ske_t.unsqueeze(0).to(self.device))
            return self.dataset.tensor2image(fake_img[0])


if __name__ == '__main__':
    filename = "data/taichi1.mp4" if len(sys.argv) < 2 else sys.argv[1]
    print("GenGAN: Filename=", filename)
    targetVideoSke = VideoSkeleton(filename)

    MODE_TRAIN = True

    if MODE_TRAIN:
        print(">>> MODE ENTRAINEMENT ACTIVÉ")
        gen = GenGAN(targetVideoSke, loadFromFile=False)
        gen.train(200)
    else:
        print(">>> MODE LECTURE (CHARGEMENT) ACTIVÉ")
        if os.path.isfile('data/Dance/DanceGenGAN_Best.pth'):
            gen = GenGAN(targetVideoSke, loadFromFile=True, filename="data/Dance/DanceGenGAN_Best.pth")
        else:
            print("ERREUR : Le fichier n'existe pas.")
            sys.exit()

    print("Génération des images...")
