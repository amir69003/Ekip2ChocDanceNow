# models/app_model.py
import os
import sys


try:
    from GenGAN import GenGAN
    from VideoSkeleton import VideoSkeleton
    from DanceDemo import DanceDemo
    from GenVanillaNN import GenVanillaNN
    from GenVanillaNN import GenNNSke26ToImage, GenNNSkeImToImage
    from GenVanillaNN import ResidualBlock, SEBlock, SpatialSelfAttention
except ImportError as e:
    print(f"Erreur d'importation critique (Model) : {e}")
    sys.exit(1)


class AppModel:
    """
    MODEL : encapsule la logique métier / deep learning.
    Pas d'UI ici, uniquement des méthodes appelées par le contrôleur.
    """

    def __init__(self):
        self.VideoSkeleton = VideoSkeleton
        self.DanceDemo = DanceDemo
        self.GenVanillaNN = GenVanillaNN
        self.mod_frame = 5  # valeur par défaut

    # ------------------------------------------------------------------
    # 1) Traitement Squelette
    # ------------------------------------------------------------------
    def process_video_skeleton(self, filename: str, mod_frame: int, show_draw: bool) -> str:
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Le fichier '{filename}' n'existe pas.")

        if mod_frame < 1:
            raise ValueError("mod_frame doit être >= 1")

        self.mod_frame = mod_frame

        vs = self.VideoSkeleton(
            filename,
            forceCompute=True,
            modFrame=self.mod_frame,
            newVideoWidth=500,
            cropRatio=1.0,
            isCrop=False,
        )

        if show_draw:
            vs.draw()

        return "Traitement squelette terminé ✔️"

    # ------------------------------------------------------------------
    # 2) Demo Nearest Neighbor
    # ------------------------------------------------------------------
    def run_nearest_demo(self, filename_src: str) -> str:
        if not os.path.exists(filename_src):
            raise FileNotFoundError(f"Le fichier '{filename_src}' n'existe pas.")

        GEN_TYPE_NEAREST = 1
        ddemo = self.DanceDemo(filename_src, GEN_TYPE_NEAREST)
        ddemo.draw()
        return "Démo Nearest Neighbor terminée ✔️"

    # ------------------------------------------------------------------
    # 3) Train Vanilla NN (squelette → image)
    # ------------------------------------------------------------------
    def train_vanilla_nn(self, filename_target: str, model_save_path: str,
                         n_epochs: int, opt_ske_or_image: int = 1) -> str:
        if not os.path.exists(filename_target):
            raise FileNotFoundError(f"Vidéo target '{filename_target}' introuvable.")

        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

        target_video_ske = self.VideoSkeleton(
            filename_target,
            forceCompute=False,
            modFrame=self.mod_frame,
        )

        gen = self.GenVanillaNN(
            target_video_ske,
            loadFromFile=False,
            optSkeOrImage=opt_ske_or_image,
        )
        gen.setFilename(model_save_path)
        gen.train(n_epochs)

        return f"Entraînement NN terminé ✔️\nModèle sauvegardé : {model_save_path}"


    # ------------------------------------------------------------------
    # 4) Train Gen GAN
    # ------------------------------------------------------------------

    def train_gan(
            self,
            filename_target: str,
            model_save_path: str,
            n_epochs: int,
    ) -> str:
        """
        Entraîne un Conditional GAN à partir d'une vidéo target.

        :param filename_target: chemin vers la vidéo target
        :param model_save_path: chemin de sauvegarde du modèle GAN (.pth)
        :param n_epochs: nombre d'époques d'entraînement
        :return: message de confirmation
        """

        # ---------- Vérifications ----------
        if not os.path.exists(filename_target):
            raise FileNotFoundError(f"Vidéo target '{filename_target}' introuvable.")

        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

        # ---------- Chargement vidéo + squelette ----------
        target_video_ske = VideoSkeleton(
            filename_target,
            forceCompute=False,
            modFrame=self.mod_frame,
        )

        # ---------- Initialisation du GAN ----------
        gen_gan = GenGAN(
            videoSke=target_video_ske,
            loadFromFile=False,
            filename=model_save_path,
        )

        # ---------- Entraînement ----------
        gen_gan.train(n_epochs)

        return (
            "Entraînement GAN terminé ✔️\n"
            f"Modèle sauvegardé : {model_save_path}"
        )

    # ------------------------------------------------------------------
    # 5) Démo NN
    # ------------------------------------------------------------------
    def run_nn_demo(self, filename_src: str, model_path: str,
                    gen_type: int) -> str:
        if not os.path.exists(filename_src):
            raise FileNotFoundError(f"Vidéo source '{filename_src}' introuvable.")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle '{model_path}' introuvable.")

        ddemo = self.DanceDemo(filename_src, gen_type, model_path)
        ddemo.draw()
        return "Démo NN terminée ✔️"

    # ------------------------------------------------------------------
    # 6) Démo GAN
    # ------------------------------------------------------------------
    def run_gan_demo(self, filename_src: str, model_path: str,
                    gen_type: int) -> str:
        if not os.path.exists(filename_src):
            raise FileNotFoundError(f"Vidéo source '{filename_src}' introuvable.")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle '{model_path}' introuvable.")

        ddemo = self.DanceDemo(filename_src, gen_type, model_path)
        ddemo.draw()
        return "Démo NN terminée ✔️"