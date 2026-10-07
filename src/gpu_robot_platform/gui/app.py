"""Launch the minimal native desktop presentation."""

import argparse
import multiprocessing
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parents[3])
    args = parser.parse_args(argv)
    multiprocessing.freeze_support()
    from PySide6.QtWidgets import QApplication
    from gpu_robot_platform.gui.main_window import MainWindow
    app = QApplication(sys.argv[:1])
    app.setApplicationName("GPU Robot Training Presentation")
    window = MainWindow(args.project_root)
    window.show()
    return app.exec()
