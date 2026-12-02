"""Render the launch artwork before importing the tracking workspace."""

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QIcon, QLinearGradient, QPainter, QPixmap
from PySide6.QtWidgets import QSplashScreen

from . import APP_ICON, APP_NAME, __version__
from .i18n import tr


_WIDTH, _HEIGHT = 800, 450
_ART = APP_ICON.with_name("splash-city.jpg")


def _font(pixels, weight=QFont.Weight.Normal):
    font = QFont("Segoe UI")
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


def _cover(screen):
    available = screen.availableGeometry()
    scale = min(1., .88 * available.width() / _WIDTH, .88 * available.height() / _HEIGHT)
    ratio = screen.devicePixelRatio()
    cover = QPixmap(max(1, round(_WIDTH * scale * ratio)), max(1, round(_HEIGHT * scale * ratio)))
    cover.setDevicePixelRatio(ratio)
    cover.fill(QColor("#0a111b"))
    with QPainter(cover) as painter:
        painter.scale(scale, scale)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        frame = QRectF(0, 0, _WIDTH, _HEIGHT)
        art = QPixmap(str(_ART))
        if not art.isNull():
            crop = QRectF(art.rect())
            factor = min(crop.width() / _WIDTH, crop.height() / _HEIGHT)
            center = crop.center()
            crop.setSize(frame.size() * factor)
            crop.moveCenter(center)
            painter.drawPixmap(frame, art, crop)
        shade = QLinearGradient(0, 0, _WIDTH, 0)
        shade.setColorAt(0, QColor(8, 14, 24, 148))
        shade.setColorAt(.45, QColor(8, 14, 24, 98))
        shade.setColorAt(.72, QColor(8, 14, 24, 0))
        painter.fillRect(frame, shade)
        footer = QLinearGradient(0, _HEIGHT - 120, 0, _HEIGHT)
        footer.setColorAt(0, QColor(7, 12, 18, 0))
        footer.setColorAt(1, QColor(7, 12, 18, 232))
        painter.fillRect(QRectF(0, _HEIGHT - 120, _WIDTH, 120), footer)
        QIcon(str(APP_ICON)).paint(painter, QRect(39, 33, 42, 42))
    return cover


class StartupSplash(QSplashScreen):
    def __init__(self):
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        super().__init__(screen, _cover(screen))
        self.setWindowTitle(APP_NAME)
        self.setAccessibleName(f"{APP_NAME} {__version__}")
        self.move(screen.availableGeometry().center() - self.rect().center())

    def set_stage(self, message):
        self.setAccessibleDescription(message)
        if not self.message():
            self.show()
        # QSplashScreen.showMessage repaints synchronously, including before app.exec().
        self.showMessage(message)

    def drawContents(self, painter):
        painter.save()
        painter.scale(self.width() / _WIDTH, self.height() / _HEIGHT)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        amber = QColor("#ff922e")
        white = QColor("#f4f6f6")
        left = 42
        descriptor = _font(12, QFont.Weight.DemiBold)
        descriptor.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.8)
        painter.setFont(descriptor)
        painter.fillRect(QRectF(left, 194, 22, 2), amber)
        painter.setPen(QColor("#c5d2df"))
        painter.drawText(QPointF(left + 33, 199), tr("Трекинг 3D-камеры").upper())

        title = _font(64, QFont.Weight.DemiBold)
        title.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -2.5)
        painter.setFont(title)
        x = float(left - 2)
        initials, colon, rest = APP_NAME.partition(":")
        for part, color in ((initials, white), (colon, amber), (rest, white)):
            painter.setPen(color)
            painter.drawText(QPointF(x, 267), part)
            x += painter.fontMetrics().horizontalAdvance(part)

        painter.fillRect(QRectF(left, 389, _WIDTH - 2 * left, 1), QColor(215, 230, 245, 45))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(amber)
        painter.drawEllipse(QPointF(left + 3, 415), 3, 3)
        painter.setFont(_font(14))
        painter.setPen(QColor("#e1e5ea"))
        painter.drawText(QPointF(left + 15, 420), self.message())
        painter.setFont(_font(13, QFont.Weight.DemiBold))
        painter.setPen(QColor("#bac3cf"))
        painter.drawText(QRectF(_WIDTH - 155, 399, 113, 32),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"v{__version__}")
        painter.restore()
