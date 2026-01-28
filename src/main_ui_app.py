# main.py
import os
import sys

# --- DÉPLACER CES IMPORTS ICI POUR LES EXPOSER AU NIVEAU GLOBAL (MODULE) ---
try:
    from VideoSkeleton import VideoSkeleton
    from DanceDemo import DanceDemo
    from GenVanillaNN import GenVanillaNN

    # Importez EXPLICITEMENT les classes d'architecture du modèle
    from GenVanillaNN import GenNNSke26ToImage, GenNNSkeImToImage
    from GenVanillaNN import ResidualBlock, SEBlock, SpatialSelfAttention
except ImportError as e:
    print(f"Erreur d'importation critique : {e}")
    sys.exit(1)

#TODO : Penser à gerer le cas ou le model n'utilise pas la vidéo taichi1.mp4 par défaut
class App:
    def __init__(self):
        """
        Chargement des dépendances nécessaires.
        On centralise les imports dans l'init pour éviter les crashs globaux.
        """
        try:
            self.VideoSkeleton = VideoSkeleton
            self.DanceDemo = DanceDemo
            self.GenVanillaNN = GenVanillaNN
            self.mod_frame = 5

        except ImportError as e:
            print(f"Erreur d'importation : {e}")
            print("Assurez-vous que VideoSkeleton.py, VideoReader.py, et Skeleton.py sont présents.")
            sys.exit(1)

    # ------------------------------------------------------------------
    # 1) Traitement Squelette
    # ------------------------------------------------------------------
    def process_video_skeleton(self):
        print("\n--- 🎬 Traitement Vidéo et Squelette ---")

        filename = input("Entrez le fichier vidéo (ex: data/taichi1.mp4) : ")
        if not os.path.exists(filename):
            print(f"Erreur : Le fichier '{filename}' n'existe pas.")
            return

        while True:
            try:
                mod_frame = int(input("Frames à sauter (ex: 5) : "))
                if mod_frame < 1:
                    raise ValueError
                break
                self.mod_frame = mod_frame
            except ValueError:
                print("Veuillez entrer un entier positif.")

        try:
            vs = self.VideoSkeleton(
                filename,
                forceCompute=True,
                modFrame= self.mod_frame,
                newVideoWidth=500,
                cropRatio=1.0,
                isCrop=False
            )
            print("\nTraitement terminé ✔️")

            if input("Afficher images et squelettes (oui/non) ? ").lower() == "oui":
                vs.draw()

        except Exception as e:
            print(f"Erreur pendant le traitement : {e}")

    # ------------------------------------------------------------------
    # 2) Nearest Neighbor Demo
    # ------------------------------------------------------------------
    def run_nearest_demo(self):
        print("\n--- 🕺 Démo Nearest Neighbor ---")

        filename_src = input("Vidéo SOURCE (ex: data/taichi2_full.mp4) : ")
        if not os.path.exists(filename_src):
            print(f"Erreur : '{filename_src}' n'existe pas.")
            return

        try:
            GEN_TYPE_NEAREST = 1
            ddemo = self.DanceDemo(filename_src, GEN_TYPE_NEAREST)
            ddemo.draw()

        except Exception as e:
            print(f"Erreur demo : {e}")

    # ------------------------------------------------------------------
    # 3) Train Vanilla NN
    # ------------------------------------------------------------------
    def train_vanilla_nn(self, filename_target, model_save_path, n_epochs):
        try:
            target_video_ske = self.VideoSkeleton(filename_target, forceCompute=False, modFrame=self.mod_frame)
            gen = self.GenVanillaNN(target_video_ske, loadFromFile=False, optSkeOrImage=1)
            gen.setFilename(model_save_path)
            gen.train(n_epochs)
            print("✔️ Entraînement terminé et modèle sauvegardé")

        except Exception as e:
            print(f"Erreur entraînement : {e}")

    # ------------------------------------------------------------------
    # 4) Démo NN
    # ------------------------------------------------------------------
    def run_nn_demo(self, filename_src, model_path):
        try:


            GEN_TYPE_VANILLA = 2
            ddemo = self.DanceDemo(filename_src, GEN_TYPE_VANILLA, model_path)
            ddemo.draw()

        except Exception as e:
            print(f"Erreur Démo NN : {e}")

    # ------------------------------------------------------------------
    # NN Sub-menu
    # ------------------------------------------------------------------
    def nn_sub_menu(self):
        while True:
            print("\n" + "=" * 50)
            print("🧠 Réseau Neuronal - Vanilla NN")
            print("=" * 50)
            print("1. Entraîner NN (Squelette → Image)")
            print("2. Lancer Démo NN")
            print("3. Retour menu principal")

            choice = input("Choix : ")

            if choice == '1':
                filename_target = input("Vidéo TARGET (dataset) : ")
                model_save = input("Nom modèle (ex: data/Dance/myNN.pth) : ")

                if not os.path.exists(os.path.dirname(model_save)):
                    os.makedirs(os.path.dirname(model_save))

                epochs = int(input("Nb epochs : "))
                self.train_vanilla_nn(filename_target, model_save, epochs)

            elif choice == '2':
                model = input("Modèle à charger : ")
                src = input("Vidéo SOURCE : ")
                self.run_nn_demo(src, model)

            elif choice == '3':
                break

            else:
                print("Choix invalide.")

        # ------------------------------------------------------------------
        # APPROCHE IMAGE SQUELETTE
        # 3) Train Vanilla NN
        # ------------------------------------------------------------------

    def train_vanilla_nn_image(self, filename_target, model_save_path, n_epochs):
        try:
            target_video_ske = self.VideoSkeleton(filename_target, forceCompute=False, modFrame=self.mod_frame)
            gen = self.GenVanillaNN(target_video_ske, loadFromFile=False, optSkeOrImage=2)
            gen.setFilename(model_save_path)
            gen.train(n_epochs)
            print("✔️ Entraînement terminé et modèle sauvegardé")

        except Exception as e:
            print(f"Erreur entraînement : {e}")

        # ------------------------------------------------------------------
        # 4) Démo NN
        # ------------------------------------------------------------------

    def run_nn_demo_image(self, filename_src, model_path):
        try:
            GEN_TYPE_VANILLA = 3
            ddemo = self.DanceDemo(filename_src, GEN_TYPE_VANILLA, model_path)
            ddemo.draw()

        except Exception as e:
            print(f"Erreur Démo NN : {e}")

        # ------------------------------------------------------------------
        # NN Sub-menu
        # ------------------------------------------------------------------

    def nn_sub_menu_image(self):
        while True:
            print("\n" + "=" * 50)
            print("🧠 Réseau Neuronal - Vanilla NN with the skeleton as input")
            print("=" * 50)
            print("1. Entraîner NN")
            print("2. Lancer Démo NN ")
            print("3. Retour menu principal")

            choice = input("Choix : ")

            if choice == '1':
                filename_target = input("Vidéo TARGET (dataset) : ")
                model_save = input("Nom modèle (ex: data/Dance/myNN.pth) : ")

                if not os.path.exists(os.path.dirname(model_save)):
                    os.makedirs(os.path.dirname(model_save))

                epochs = int(input("Nb epochs : "))
                self.train_vanilla_nn_image(filename_target, model_save, epochs)

            elif choice == '2':
                model = input("Modèle à charger : ")
                src = input("Vidéo SOURCE : ")
                self.run_nn_demo_image(src, model)

            elif choice == '3':
                break

            else:
                print("Choix invalide.")

    # ------------------------------------------------------------------
    # MENU PRINCIPAL
    # ------------------------------------------------------------------
    def main_menu(self):
        while True:
            print("\n" + "=" * 40)
            print("🎥 Interface de Traitement Vidéo")
            print("=" * 40)
            print("1. VideoSkeleton")
            print("2. DanceDemo Nearest Neighbor")
            print("3. Réseau Neuronal (Vanilla NN)")
            print("4. Réseau Neuronal (Vanilla NN with the skeleton as input)")
            print("5. Quitter")

            choice = input("Choisissez (1-4) : ")

            if choice == '1':
                self.process_video_skeleton()
            elif choice == '2':
                self.run_nearest_demo()
            elif choice == '3':
                self.nn_sub_menu()
            elif choice == '4':
                self.nn_sub_menu_image()
            elif choice == '5':
                print("Au revoir 👋")
                break
            else:
                print("Choix invalide.")

# ----------------------------------------------------------------------
# Point d'entrée
# ----------------------------------------------------------------------
if __name__ == "__main__":
    app = App()
    app.main_menu()
