# main_gui.py
import sys
from PyQt6.QtWidgets import QApplication

from models.app_model import AppModel
from views.main_view import MainWindow
from controllers.controlleur import MainController

try:
    from VideoSkeleton import VideoSkeleton
    from DanceDemo import DanceDemo
    from GenVanillaNN import GenVanillaNN

    from GenVanillaNN import GenNNSke26ToImage, GenNNSkeImToImage
    from GenVanillaNN import ResidualBlock, SEBlock, SpatialSelfAttention
except ImportError as e:
    print(f"Erreur d'importation critique : {e}")
    sys.exit(1)

def main():
    app = QApplication(sys.argv)

    model = AppModel()
    view = MainWindow()
    controller = MainController(model, view)

    view.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
