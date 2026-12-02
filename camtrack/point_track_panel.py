from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from .i18n import tr
from .point_tracks import DEFAULT_RADIUS, MAX_RADIUS, MIN_RADIUS


class PointTrackPanel(QWidget):
    def __init__(self):
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(9)
        column.addWidget(QLabel("Пользовательские 2D-точки", objectName="metric", wordWrap=True))
        self.add = QPushButton("Добавить точку", checkable=True, objectName="primary")
        self.place = QPushButton("Поставить на кадре", checkable=True)
        for control in (self.add, self.place):
            column.addWidget(control)
        form = QFormLayout()
        self.tracks = QComboBox()
        self.tracks.setAccessibleName("Выбранная 2D-точка")
        self.tracks.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tracks.setMinimumContentsLength(13)
        self.tracks.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.name = QLineEdit(objectName="pointName")
        self.name.setMaxLength(64)
        self.radius = QSpinBox(minimum=MIN_RADIUS, maximum=MAX_RADIUS, value=DEFAULT_RADIUS,
                               keyboardTracking=False, suffix=" px")
        self.radius.setToolTip("Радиус участка в пикселях исходного кадра")
        form.addRow("Точка", self.tracks)
        form.addRow("Название", self.name)
        form.addRow("Радиус области", self.radius)
        column.addLayout(form)
        self.sample = QLabel("", objectName="muted", wordWrap=True)
        self.sample.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self.sample)
        self.static = QCheckBox("Неподвижная точка для 3D")
        self.static.setToolTip("Отметьте деталь неподвижной части сцены. Её 3D-позиция определяется по рассчитанным кадрам.")
        self.spatial = QLabel("", objectName="muted", wordWrap=True)
        self.spatial.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self.static)
        column.addWidget(self.spatial)

        directions = QHBoxLayout()
        self.backward = QPushButton("◀ Назад")
        self.forward = QPushButton("Вперёд ▶")
        directions.addWidget(self.backward)
        directions.addWidget(self.forward)
        column.addLayout(directions)
        self.both = QPushButton("В обе стороны")
        column.addWidget(self.both)
        self.remove = QPushButton("Удалить 2D-точку…")
        self.export = QPushButton("Экспорт 2D-треков · CSV…")
        column.addWidget(self.remove)
        column.addWidget(self.export)

    @staticmethod
    def display_name(track):
        return track.name or tr("Точка {0}", track.id)

    def update_tracks(self, tracks, selected):
        with QSignalBlocker(self.tracks), QSignalBlocker(self.radius), QSignalBlocker(self.static):
            self.tracks.clear()
            for track in tracks.values():
                self.tracks.addItem(self.display_name(track), track.id)
            self.tracks.setCurrentIndex(self.tracks.findData(selected))
            track = tracks.get(selected)
            text = track.name if track else ""
            if self.name.text() != text:
                self.name.setText(text)
            self.name.setPlaceholderText(tr("Точка {0}", track.id) if track else "")
            self.radius.setValue(track.radius if track else DEFAULT_RADIUS)
            self.static.setChecked(bool(track and track.static))

    def update_frame(self, track, index, bounds, enabled, has_tracks):
        sample = track.samples.get(index) if track else None
        self.add.setEnabled(enabled)
        self.place.setEnabled(enabled and track is not None)
        self.name.setEnabled(enabled and track is not None)
        self.remove.setEnabled(enabled and track is not None)
        self.static.setEnabled(enabled and track is not None)
        self.export.setEnabled(enabled and has_tracks)
        self.tracks.setEnabled(enabled and has_tracks)
        self.radius.setEnabled(enabled)
        if enabled and sample:
            first, last = bounds
            self.backward.setEnabled(first < index <= last)
            self.forward.setEnabled(first <= index < last)
            self.both.setEnabled(first <= index <= last)
        else:
            self.backward.setEnabled(False)
            self.forward.setEnabled(False)
            self.both.setEnabled(False)
        if self.add.isChecked():
            text = tr("Щёлкните по детали в кадре, чтобы добавить точку.")
        elif self.place.isChecked():
            text = tr("Щёлкните по детали, чтобы задать позицию выбранной точки в этом кадре.")
        elif index is None:
            text = tr("Откройте видео или проект, чтобы добавить 2D-точки.")
        elif track is None:
            text = tr("Добавьте точку на контрастной детали и запустите трекинг в выбранном диапазоне.")
        elif sample is None:
            text = tr("Кадр {0} · позиции нет. Нажмите «Поставить на кадре».", index + 1)
        else:
            text = tr("Кадр {0} · X {1:.2f}, Y {2:.2f} px · {3}", index + 1, sample.x, sample.y,
                      tr("задано вручную" if sample.manual else "измерено"))
            text += "\n" + tr("Позиций в треке: {0}", len(track.samples))
        if sample and bounds and not bounds[0] <= index <= bounds[1]:
            text += "\n" + tr("Кадр вне выбранного диапазона трекинга.")
        self.sample.setText(text)
