from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from .i18n import error_text, render_text, tr
from .project import PROJECT_FOLDERS, create_project, project_folder_name


class NewProjectDialog(QDialog):
    def __init__(self, parent: QWidget, default_folder: Path, *, video: Path | None = None,
                 frame_rates=(), requested_fps=None, before_create=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Новый проект"))
        self.setMinimumWidth(525)
        self.project = None
        self.requested_fps = requested_fps
        self.before_create = before_create
        column = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setMaxLength(96)
        if video is not None:
            self.name.setText(video.stem[:96])
            source = QLabel(video.name, objectName="muted", wordWrap=True)
            source.setTextFormat(Qt.TextFormat.PlainText)
            form.addRow(tr("Футаж"), source)
            if frame_rates:
                rates = QComboBox()
                for caption, rate in frame_rates:
                    rates.addItem(tr(caption), rate)
                rates.setCurrentIndex(max(0, rates.findData(requested_fps)))
                self.requested_fps = rates.currentData()
                rates.currentIndexChanged.connect(lambda _: self._choose_rate(rates.currentData()))
                form.addRow(tr("FPS импорта"), rates)
        self.parent_folder = QLineEdit(str(default_folder))
        browse = QPushButton(tr("Обзор…"))
        browse.clicked.connect(self._browse)
        location = QHBoxLayout()
        location.addWidget(self.parent_folder, 1)
        location.addWidget(browse)
        form.addRow(tr("Название проекта"), self.name)
        form.addRow(tr("Расположение"), location)
        column.addLayout(form)
        self.path = QLabel(wordWrap=True, objectName="muted")
        self.path.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self.path)
        column.addWidget(QLabel(tr("Подпапки проекта"), objectName="section"))
        description = QLabel(tr("Можно указать вложенный путь, например media/frames."), objectName="muted", wordWrap=True)
        column.addWidget(description)
        structure = QFormLayout()
        self.folders = {}
        captions = dict(frames="Кадры видео", masks="Маски кадров", work="Рабочие файлы",
                        splats="Сплат-сцены", exports="Файлы экспорта")
        for key, default in PROJECT_FOLDERS.items():
            field = QLineEdit(default)
            self.folders[key] = field
            structure.addRow(tr(captions[key]), field)
        column.addLayout(structure)
        self.issue = QLabel(wordWrap=True, objectName="warning")
        self.issue.setTextFormat(Qt.TextFormat.PlainText)
        self.issue.hide()
        column.addWidget(self.issue)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.create = actions.addButton(tr("Создать проект"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.create.setDefault(True)
        actions.accepted.connect(self._create)
        actions.rejected.connect(self.reject)
        column.addWidget(actions)
        self.name.textChanged.connect(self._update_path)
        self.parent_folder.textChanged.connect(self._update_path)
        self._update_path()
        self.name.setFocus()
        self.name.selectAll()

    def _browse(self):
        selected = QFileDialog.getExistingDirectory(self, tr("Расположение проекта"),
                                                    self.parent_folder.text(),
                                                    QFileDialog.Option.ShowDirsOnly)
        if selected:
            self.parent_folder.setText(selected)

    def _choose_rate(self, rate):
        self.requested_fps = rate

    def _update_path(self):
        title, folder = self.name.text().strip(), self.parent_folder.text().strip()
        self.create.setEnabled(bool(title and folder))
        self.path.setText(str(Path(folder) / project_folder_name(title)) if title and folder else "")

    def _create(self):
        if self.before_create is not None and not self.before_create():
            self.reject()
            return
        try:
            self.project = create_project(Path(self.parent_folder.text().strip()).expanduser(), self.name.text(),
                                          {key: field.text() for key, field in self.folders.items()})
        except (OSError, ValueError) as exc:
            self.issue.setText(render_text(error_text(exc)))
            self.issue.show()
        else:
            self.accept()
