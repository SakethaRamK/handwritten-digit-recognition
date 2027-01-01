import sys
from PySide6.QtWidgets import QApplication, QWidget, QLabel, QPushButton
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QPainter, QPen, QImage
import numpy as np
from predict_image import predict

class DrawingArea(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setGeometry(60, 65, 280, 280)
        self.image = QImage(28, 28, QImage.Format.Format_Grayscale8)
        self.image.fill(0)
        self.drawing = False
        self.last_point = QPointF()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            x = event.position().x() / 10
            y = event.position().y() / 10
            self.last_point = QPointF(x, y)

    def mouseMoveEvent(self, event):
        if self.drawing:
            x = event.position().x() / 10
            y = event.position().y() / 10
            current_point = QPointF(x, y)
            painter = QPainter(self.image)
            pen = QPen(Qt.GlobalColor.white)
            pen.setWidth(1.5)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(self.last_point, current_point)
            painter.end()
            self.last_point = current_point
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def clear(self):
        self.image.fill(0)
        self.update()

    def get_image(self):
        image = self.image.convertToFormat(QImage.Format.Format_Grayscale8)
        ptr = image.bits()
        arr = np.frombuffer(ptr, dtype=np.uint8)
        arr = arr.reshape(28, 28).copy()
        return arr

    def make_prediction(self):
        image = self.get_image()
        result, confidence = predict(image)
        label.setText(f"Predicted Digit: {result}\nConfidence: {confidence:.2f}%")

app = QApplication(sys.argv)
window = QWidget()
window.setWindowTitle("Handwritten Recognition")
window.setFixedSize(400, 450)

label = QLabel("Draw a number below", window)
label.setGeometry(50, 15, 300, 35)
label.setAlignment(Qt.AlignmentFlag.AlignCenter)

drawing_area = DrawingArea(window)
p = QPushButton("Predict", window)
p.setGeometry(80, 365, 110, 40)
p.clicked.connect(drawing_area.make_prediction)
clear = QPushButton("Clear", window)
clear.setGeometry(210, 365, 110, 40)

clear.clicked.connect(drawing_area.clear)
window.show()
sys.exit(app.exec())
