# views/main_view.py
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSpinBox, QCheckBox, QTextEdit,
    QFileDialog
)
from PyQt6.QtCore import Qt



class MainWindow(QMainWindow):
    """
    VIEW : contient uniquement l'interface graphique.
    Aucun appel direct à VideoSkeleton / NN ici.
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Everybody Dance Now – GUI")
        self.resize(900, 600)

        # Style rapide pour faire "moderne"
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0f1115;
                color: #f0f0f0;
            }

            /* ========== STYLE DES TABS ========== */

            QTabWidget::pane {
                border: 0;
                background-color: #0f1115;
                margin-top: 12px; /* espace entre boutons et contenu */
            }

            QTabBar::tab {
                background: #1a1d23;
                color: #d0d0d0;
                padding: 10px 20px;
                margin-right: 6px;        /* espace entre les tabs */
                border-radius: 6px 6px 0 0;
                font-size: 14px;
                font-weight: 500;
                min-width: 140px;
            }

            QTabBar::tab:hover {
                background: #2b2f37;
                color: white;
            }

            QTabBar::tab:selected {
                background: #3b82f6;       /* bleu moderne */
                color: white;
                font-weight: bold;
                border-bottom: 2px solid #3b82f6;
            }

            /* Zone intérieure */
            QWidget {
                background-color: #121418;
                color: #f0f0f0;
            }

            QLabel {
                color: #f0f0f0;
            }

            QLineEdit, QTextEdit, QSpinBox {
                background-color: #181b20;
                color: #ffffff;
                border: 1px solid #30343a;
                border-radius: 4px;
                padding: 4px;
            }

            QPushButton {
                background-color: #3b82f6;
                color: white;
                border-radius: 5px;
                padding: 8px 14px;
                font-size: 14px;
                font-weight: 500;
            }

            QPushButton:hover {
                background-color: #2563eb;
            }
        """)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)

        title = QLabel("EVERYBODY DANCE NOW")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title.setStyleSheet("""
            font-family: 'Arial';
            font-size: 32px;
            font-weight: 900;
            color: qlineargradient(
                x1:0, y1:0, x2:1, y2:0,
                stop:0 #3b82f6,
                stop:1 #60a5fa
            );
            letter-spacing: 3px;
            padding: 12px;
            text-transform: uppercase;
        """)

        layout.addWidget(title)

        self.tabs = QTabWidget()

        layout.addWidget(self.tabs, stretch=3)


        # Zone de logs globale
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Logs...")
        layout.addWidget(self.log, stretch=1)

        # Onglets
        self._create_tab_videoskeleton()
        self._create_tab_nearest()
        self._create_tab_nn_ske()
        self._create_tab_nn_img()
        self._create_tab_gan()

    # =============== Onglet 1 : VideoSkeleton ==========================
    def _create_tab_videoskeleton(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        # Ligne : fichier vidéo
        row1 = QHBoxLayout()
        self.vs_file = QLineEdit()
        btn_browse = QPushButton("Parcourir…")
        row1.addWidget(QLabel("Vidéo :"))
        row1.addWidget(self.vs_file)
        row1.addWidget(btn_browse)
        lay.addLayout(row1)

        # Ligne : mod_frame
        row2 = QHBoxLayout()
        self.vs_mod_frame = QSpinBox()
        self.vs_mod_frame.setMinimum(1)
        self.vs_mod_frame.setMaximum(999)
        self.vs_mod_frame.setValue(5)
        row2.addWidget(QLabel("Frames à sauter (mod_frame) :"))
        row2.addWidget(self.vs_mod_frame)
        lay.addLayout(row2)

        # Afficher squelettes
        self.vs_show_draw = QCheckBox("Afficher les images et squelettes après traitement")
        self.vs_show_draw.setChecked(True)
        lay.addWidget(self.vs_show_draw)

        # Bouton lancer
        self.btn_vs_run = QPushButton("Lancer VideoSkeleton")
        lay.addWidget(self.btn_vs_run, alignment=Qt.AlignmentFlag.AlignRight)

        lay.addStretch(1)
        self.tabs.addTab(tab, "VideoSkeleton")

        # Parcourir fichier
        btn_browse.clicked.connect(self._browse_vs_file)

    def _browse_vs_file(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir une vidéo", "", "Vidéos (*.mp4 *.avi *.mov *.mkv);;Tous (*.*)")
        if file:
            self.vs_file.setText(file)

    # =============== Onglet 2 : Nearest Neighbor =======================
    def _create_tab_nearest(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        row1 = QHBoxLayout()
        self.nn_src_file = QLineEdit()
        btn_browse = QPushButton("Parcourir…")
        row1.addWidget(QLabel("Vidéo SOURCE :"))
        row1.addWidget(self.nn_src_file)
        row1.addWidget(btn_browse)
        lay.addLayout(row1)

        self.btn_nn_nearest_run = QPushButton("Lancer Démo Nearest Neighbor")
        lay.addWidget(self.btn_nn_nearest_run, alignment=Qt.AlignmentFlag.AlignRight)

        lay.addStretch(1)
        self.tabs.addTab(tab, "Nearest Neighbor")

        btn_browse.clicked.connect(self._browse_nn_src)

    def _browse_nn_src(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir la vidéo source", "", "Vidéos (*.mp4 *.avi *.mov *.mkv);;Tous (*.*)")
        if file:
            self.nn_src_file.setText(file)

    def _create_tab_nn_ske(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        # ============================
        #  SECTION TRAIN
        # ============================
        title_train = QLabel("✨ Entraînement du modèle (Skeleton → Image)")
        title_train.setStyleSheet("font-size: 16px; font-weight: bold; margin: 12px 0;")
        lay.addWidget(title_train)

        # Vidéo target
        row1 = QHBoxLayout()
        self.nn_ske_target = QLineEdit()
        btn_target = QPushButton("Parcourir…")
        row1.addWidget(QLabel("Vidéo TARGET :"))
        row1.addWidget(self.nn_ske_target)
        row1.addWidget(btn_target)
        lay.addLayout(row1)

        # Modèle save
        row2 = QHBoxLayout()
        self.nn_ske_model_save = QLineEdit("data/Dance/myNN_ske.pth")
        btn_model_save = QPushButton("Choisir…")
        row2.addWidget(QLabel("Fichier modèle :"))
        row2.addWidget(self.nn_ske_model_save)
        row2.addWidget(btn_model_save)
        lay.addLayout(row2)

        # Epochs
        row3 = QHBoxLayout()
        self.nn_ske_epochs = QSpinBox()
        self.nn_ske_epochs.setMinimum(1)
        self.nn_ske_epochs.setMaximum(100000)
        self.nn_ske_epochs.setValue(10)
        row3.addWidget(QLabel("Nb epochs :"))
        row3.addWidget(self.nn_ske_epochs)
        lay.addLayout(row3)

        # Bouton train
        self.btn_nn_ske_train = QPushButton("🚀 Entraîner le modèle")
        self.btn_nn_ske_train.setStyleSheet("background-color:#2563eb; font-weight:bold; padding:8px;")
        lay.addWidget(self.btn_nn_ske_train)

        # Separator
        sep = QLabel("")
        sep.setStyleSheet("margin:10px 0; border-bottom: 1px solid #444;")
        lay.addWidget(sep)

        # ============================
        #  SECTION DEMO
        # ============================
        title_demo = QLabel("🎬 Lancer une Démo")
        title_demo.setStyleSheet("font-size: 16px; font-weight: bold; margin: 12px 0;")
        lay.addWidget(title_demo)

        # Modèle pour la démo
        row4 = QHBoxLayout()
        self.nn_ske_demo_model = QLineEdit()
        btn_demo_model = QPushButton("Parcourir modèle…")
        row4.addWidget(QLabel("Modèle :"))
        row4.addWidget(self.nn_ske_demo_model)
        row4.addWidget(btn_demo_model)
        lay.addLayout(row4)

        # Vidéo source
        row5 = QHBoxLayout()
        self.nn_ske_demo_src = QLineEdit()
        btn_demo_src = QPushButton("Vidéo source…")
        row5.addWidget(QLabel("Vidéo SOURCE :"))
        row5.addWidget(self.nn_ske_demo_src)
        row5.addWidget(btn_demo_src)
        lay.addLayout(row5)

        # Bouton démo
        self.btn_nn_ske_demo = QPushButton("▶️ Lancer la Démo NN")
        self.btn_nn_ske_demo.setStyleSheet("background-color:#10b981; font-weight:bold; padding:8px;")
        lay.addWidget(self.btn_nn_ske_demo)

        lay.addStretch(1)
        self.tabs.addTab(tab, "Vanilla NN (Ske→Img)")

        # connect browse buttons
        btn_target.clicked.connect(self._browse_nn_ske_target)
        btn_model_save.clicked.connect(self._browse_nn_ske_model_save)
        btn_demo_model.clicked.connect(self._browse_nn_ske_demo_model)
        btn_demo_src.clicked.connect(self._browse_nn_ske_demo_src)

    def _browse_nn_ske_target(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir la vidéo target", "", "Vidéos (*.mp4 *.avi *.mov *.mkv);;Tous (*.*)")
        if file:
            self.nn_ske_target.setText(file)

    def _browse_nn_ske_model_save(self):
        file, _ = QFileDialog.getSaveFileName(self, "Choisir le fichier modèle", "data/Dance/myNN_ske.pth", "PyTorch model (*.pth);;Tous (*.*)")
        if file:
            self.nn_ske_model_save.setText(file)

    def _browse_nn_ske_demo_model(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir le modèle", "", "PyTorch model (*.pth);;Tous (*.*)")
        if file:
            self.nn_ske_demo_model.setText(file)

    def _browse_nn_ske_demo_src(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir la vidéo source", "", "Vidéos (*.mp4 *.avi *.mov *.mkv);;Tous (*.*)")
        if file:
            self.nn_ske_demo_src.setText(file)

    # =============== Onglet 4 : Vanilla NN (Image-Ske → Image) =========
    def _create_tab_nn_img(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        # ============================
        #  SECTION TRAIN
        # ============================
        title_train = QLabel("✨ Entraînement du modèle (Image-Skeleton → Image)")
        title_train.setStyleSheet("font-size: 16px; font-weight: bold; margin: 12px 0;")
        lay.addWidget(title_train)

        # Vidéo target
        row1 = QHBoxLayout()
        self.nn_img_target = QLineEdit()
        btn_target = QPushButton("Parcourir…")
        row1.addWidget(QLabel("Vidéo TARGET :"))
        row1.addWidget(self.nn_img_target)
        row1.addWidget(btn_target)
        lay.addLayout(row1)

        # Fichier modèle à sauvegarder
        row2 = QHBoxLayout()
        self.nn_img_model_save = QLineEdit("data/Dance/myNN_img.pth")
        btn_model_save = QPushButton("Choisir…")
        row2.addWidget(QLabel("Fichier modèle :"))
        row2.addWidget(self.nn_img_model_save)
        row2.addWidget(btn_model_save)
        lay.addLayout(row2)

        # Epochs
        row3 = QHBoxLayout()
        self.nn_img_epochs = QSpinBox()
        self.nn_img_epochs.setMinimum(1)
        self.nn_img_epochs.setMaximum(200000)
        self.nn_img_epochs.setValue(10)
        row3.addWidget(QLabel("Nb epochs :"))
        row3.addWidget(self.nn_img_epochs)
        lay.addLayout(row3)

        # Bouton entraîner
        self.btn_nn_img_train = QPushButton("🚀 Entraîner NN (Img-Ske → Image)")
        self.btn_nn_img_train.setStyleSheet("background-color:#2563eb; font-weight:bold; padding:8px;")
        lay.addWidget(self.btn_nn_img_train)

        # ============================
        #  SÉPARATEUR
        # ============================
        sep = QLabel("")
        sep.setStyleSheet("margin:10px 0; border-bottom: 1px solid #444;")
        lay.addWidget(sep)

        # ============================
        #  SECTION DÉMO
        # ============================
        title_demo = QLabel("🎬 Lancer une Démo")
        title_demo.setStyleSheet("font-size: 16px; font-weight: bold; margin: 12px 0;")
        lay.addWidget(title_demo)

        # Modèle pour la démo
        row4 = QHBoxLayout()
        self.nn_img_demo_model = QLineEdit()
        btn_demo_model = QPushButton("Parcourir modèle…")
        row4.addWidget(QLabel("Modèle :"))
        row4.addWidget(self.nn_img_demo_model)
        row4.addWidget(btn_demo_model)
        lay.addLayout(row4)

        # Vidéo source
        row5 = QHBoxLayout()
        self.nn_img_demo_src = QLineEdit()
        btn_demo_src = QPushButton("Vidéo source…")
        row5.addWidget(QLabel("Vidéo SOURCE :"))
        row5.addWidget(self.nn_img_demo_src)
        row5.addWidget(btn_demo_src)
        lay.addLayout(row5)

        # Bouton démo
        self.btn_nn_img_demo = QPushButton("▶️ Lancer Démo NN")
        self.btn_nn_img_demo.setStyleSheet("background-color:#10b981; font-weight:bold; padding:8px;")
        lay.addWidget(self.btn_nn_img_demo)

        lay.addStretch(1)
        self.tabs.addTab(tab, "Vanilla NN (Img-Ske→Img)")

        # Browse handlers
        btn_target.clicked.connect(self._browse_nn_img_target)
        btn_model_save.clicked.connect(self._browse_nn_img_model_save)
        btn_demo_model.clicked.connect(self._browse_nn_img_demo_model)
        btn_demo_src.clicked.connect(self._browse_nn_img_demo_src)

    # =============== Onglet GAN (Skeleton → Image) =========
    def _create_tab_gan(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)

        # ============================
        #  SECTION TRAIN
        # ============================
        title_train = QLabel(" Entraînement GAN (Skeleton → Image)")
        title_train.setStyleSheet("font-size: 16px; font-weight: bold; margin: 12px 0;")
        lay.addWidget(title_train)

        # Vidéo target
        row1 = QHBoxLayout()
        self.gan_target = QLineEdit()
        btn_target = QPushButton("Parcourir…")
        row1.addWidget(QLabel("Vidéo TARGET :"))
        row1.addWidget(self.gan_target)
        row1.addWidget(btn_target)
        lay.addLayout(row1)

        # Modèle à sauvegarder
        row2 = QHBoxLayout()
        self.gan_model_save = QLineEdit("data/Dance/myGAN.pth")
        btn_model_save = QPushButton("Choisir…")
        row2.addWidget(QLabel("Fichier modèle :"))
        row2.addWidget(self.gan_model_save)
        row2.addWidget(btn_model_save)
        lay.addLayout(row2)

        # Epochs
        row3 = QHBoxLayout()
        self.gan_epochs = QSpinBox()
        self.gan_epochs.setMinimum(1)
        self.gan_epochs.setMaximum(500000)
        self.gan_epochs.setValue(50)
        row3.addWidget(QLabel("Nb epochs :"))
        row3.addWidget(self.gan_epochs)
        lay.addLayout(row3)

        # Bouton train
        self.btn_gan_train = QPushButton("🚀 Entraîner GAN")
        self.btn_gan_train.setStyleSheet("background-color:#dc2626; font-weight:bold; padding:8px;")
        lay.addWidget(self.btn_gan_train)

        # ============================
        #  SÉPARATEUR
        # ============================
        sep = QLabel("")
        sep.setStyleSheet("margin:10px 0; border-bottom: 1px solid #444;")
        lay.addWidget(sep)

        # ============================
        #  SECTION DÉMO
        # ============================
        title_demo = QLabel("🎬 Démo GAN")
        title_demo.setStyleSheet("font-size: 16px; font-weight: bold; margin: 12px 0;")
        lay.addWidget(title_demo)

        # Modèle GAN
        row4 = QHBoxLayout()
        self.gan_demo_model = QLineEdit()
        btn_demo_model = QPushButton("Parcourir modèle…")
        row4.addWidget(QLabel("Modèle GAN :"))
        row4.addWidget(self.gan_demo_model)
        row4.addWidget(btn_demo_model)
        lay.addLayout(row4)

        # Vidéo source
        row5 = QHBoxLayout()
        self.gan_demo_src = QLineEdit()
        btn_demo_src = QPushButton("Vidéo source…")
        row5.addWidget(QLabel("Vidéo SOURCE :"))
        row5.addWidget(self.gan_demo_src)
        row5.addWidget(btn_demo_src)
        lay.addLayout(row5)

        # Bouton démo
        self.btn_gan_demo = QPushButton("▶️ Lancer Démo GAN")
        self.btn_gan_demo.setStyleSheet("background-color:#10b981; font-weight:bold; padding:8px;")
        lay.addWidget(self.btn_gan_demo)

        lay.addStretch(1)
        self.tabs.addTab(tab, "GAN (Ske→Img)")

        # Browse handlers
        btn_target.clicked.connect(self._browse_gan_target)
        btn_model_save.clicked.connect(self._browse_gan_model_save)
        btn_demo_model.clicked.connect(self._browse_gan_demo_model)
        btn_demo_src.clicked.connect(self._browse_gan_demo_src)

    def _browse_nn_img_target(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir la vidéo target", "", "Vidéos (*.mp4 *.avi *.mov *.mkv);;Tous (*.*)")
        if file:
            self.nn_img_target.setText(file)

    def _browse_nn_img_model_save(self):
        file, _ = QFileDialog.getSaveFileName(self, "Choisir le fichier modèle", "data/Dance/myNN_img.pth", "PyTorch model (*.pth);;Tous (*.*)")
        if file:
            self.nn_img_model_save.setText(file)

    def _browse_nn_img_demo_model(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir le modèle", "", "PyTorch model (*.pth);;Tous (*.*)")
        if file:
            self.nn_img_demo_model.setText(file)

    def _browse_nn_img_demo_src(self):
        file, _ = QFileDialog.getOpenFileName(self, "Choisir la vidéo source", "", "Vidéos (*.mp4 *.avi *.mov *.mkv);;Tous (*.*)")
        if file:
            self.nn_img_demo_src.setText(file)

    # ============================
    #  BROWSE GAN
    # ============================

    def _browse_gan_target(self):
        file, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir vidéo TARGET",
            "",
            "Vidéos (*.mp4 *.avi *.mov)"
        )
        if file:
            self.gan_target.setText(file)

    def _browse_gan_model_save(self):
        file, _ = QFileDialog.getSaveFileName(
            self,
            "Choisir fichier modèle GAN",
            "data/Dance/myGAN.pth",
            "PyTorch model (*.pth)"
        )
        if file:
            self.gan_model_save.setText(file)

    def _browse_gan_demo_model(self):
        file, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir modèle GAN",
            "",
            "PyTorch model (*.pth)"
        )
        if file:
            self.gan_demo_model.setText(file)

    def _browse_gan_demo_src(self):
        file, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir vidéo SOURCE",
            "",
            "Vidéos (*.mp4 *.avi *.mov)"
        )
        if file:
            self.gan_demo_src.setText(file)

    # ----------- Utilitaire vue : ajout de log -------------------------
    def append_log(self, text: str):
        self.log.append(text)
