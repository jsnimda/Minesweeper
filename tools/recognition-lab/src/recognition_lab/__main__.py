import sys
from PySide6.QtWidgets import QApplication
from .app.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    try:
        return app.exec()
    finally:
        window.close_mss()


if __name__ == '__main__':
    sys.exit(main())
