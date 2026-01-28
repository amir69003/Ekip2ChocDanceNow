# controllers/main_controller.py
from PyQt6.QtWidgets import QMessageBox
from models.app_model import AppModel
from views.main_view import MainWindow


class MainController:
    """
    CONTROLLER : fait le lien entre la Vue (MainWindow) et le Modèle (AppModel).
    """

    def __init__(self, model: AppModel, view: MainWindow):
        self.model = model
        self.view = view

        # Connexions signaux <-> slots
        self._connect_videoskeleton()
        self._connect_nearest()
        self._connect_nn_ske()
        self._connect_nn_img()
        self._connect_gan()

    # ================== VideoSkeleton ==================================
    def _connect_videoskeleton(self):
        self.view.btn_vs_run.clicked.connect(self.on_vs_run)

    def on_vs_run(self):
        filename = self.view.vs_file.text().strip()
        mod_frame = self.view.vs_mod_frame.value()
        show_draw = self.view.vs_show_draw.isChecked()

        try:
            msg = self.model.process_video_skeleton(filename, mod_frame, show_draw)
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur VideoSkeleton", str(e))

    # ================== Nearest Neighbor ================================
    def _connect_nearest(self):
        self.view.btn_nn_nearest_run.clicked.connect(self.on_nn_nearest_run)

    def on_nn_nearest_run(self):
        filename_src = self.view.nn_src_file.text().strip()

        try:
            msg = self.model.run_nearest_demo(filename_src)
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur Nearest Neighbor", str(e))

    # ================== Vanilla NN (Ske→Img) ===========================
    def _connect_nn_ske(self):
        self.view.btn_nn_ske_train.clicked.connect(self.on_nn_ske_train)
        self.view.btn_nn_ske_demo.clicked.connect(self.on_nn_ske_demo)

    def on_nn_ske_train(self):
        target = self.view.nn_ske_target.text().strip()
        model_save = self.view.nn_ske_model_save.text().strip()
        epochs = self.view.nn_ske_epochs.value()

        try:
            msg = self.model.train_vanilla_nn(
                filename_target=target,
                model_save_path=model_save,
                n_epochs=epochs,
                opt_ske_or_image=1,  # squelette → image
            )
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur entraînement NN (Ske→Img)", str(e))

    def on_nn_ske_demo(self):
        model_path = self.view.nn_ske_demo_model.text().strip()
        src = self.view.nn_ske_demo_src.text().strip()

        try:
            GEN_TYPE_VANILLA_SKE = 2
            msg = self.model.run_nn_demo(
                filename_src=src,
                model_path=model_path,
                gen_type=GEN_TYPE_VANILLA_SKE,
            )
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur démo NN (Ske→Img)", str(e))

    # ================== Vanilla NN (Img-Ske→Img) =======================
    def _connect_nn_img(self):
        self.view.btn_nn_img_train.clicked.connect(self.on_nn_img_train)
        self.view.btn_nn_img_demo.clicked.connect(self.on_nn_img_demo)

    def on_nn_img_train(self):
        target = self.view.nn_img_target.text().strip()
        model_save = self.view.nn_img_model_save.text().strip()
        epochs = self.view.nn_img_epochs.value()

        try:
            msg = self.model.train_vanilla_nn(
                filename_target=target,
                model_save_path=model_save,
                n_epochs=epochs,
                opt_ske_or_image=2,  # image avec squelette → image
            )
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur entraînement NN (Img-Ske→Img)", str(e))

    def on_nn_img_demo(self):
        model_path = self.view.nn_img_demo_model.text().strip()
        src = self.view.nn_img_demo_src.text().strip()

        try:
            GEN_TYPE_VANILLA_IMG = 3
            msg = self.model.run_nn_demo(
                filename_src=src,
                model_path=model_path,
                gen_type=GEN_TYPE_VANILLA_IMG,
            )
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur démo NN (Img-Ske→Img)", str(e))

    # =============================Gen GAN ==============================
    def _connect_gan(self):
        self.view.btn_gan_train.clicked.connect(self.on_gan_train)
        self.view.btn_gan_demo.clicked.connect(self.on_gan_demo)

    def on_gan_train(self):
        target = self.view.gan_target.text().strip()
        model_save = self.view.gan_model_save.text().strip()
        epochs = self.view.gan_epochs.value()

        try:
            msg = self.model.train_gan(
                filename_target=target,
                model_save_path=model_save,
                n_epochs=epochs,
            )
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur entraînement GAN", str(e))

    def on_gan_demo(self):
        model_path = self.view.gan_demo_model.text().strip()
        src = self.view.gan_demo_src.text().strip()

        try:
            GEN_TYPE_VANILLA_IMG = 4
            msg = self.model.run_nn_demo(
                filename_src=src,
                model_path=model_path,
                gen_type=GEN_TYPE_VANILLA_IMG,
            )
            self.view.append_log(msg)
        except Exception as e:
            self._show_error("Erreur démo NN (Img-Ske→Img)", str(e))

    # ================== Utilitaire =====================================
    def _show_error(self, title: str, message: str):
        self.view.append_log(f"[ERREUR] {title} : {message}")
        box = QMessageBox(self.view)
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setText(message)
        box.exec()
