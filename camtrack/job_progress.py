"""Turn worker counters into a progress snapshot without timing unmeasured work."""

from collections import deque
from dataclasses import dataclass
import re
from time import monotonic

from .i18n import Message, tr


_PLANS = {
    "solve_camera": ("sift", "matching", "registration", "solve_tail"),
    "build_splats": ("prepare_splats", "train_splats"),
    "refine_camera": ("render_views", "refine_camera"),
    "reconstruct_mesh": ("render_views", "tsdf"),
    "splat_depth": ("render_views",),
    "planar_tracker": ("planar_tracking",),
    "export_splat_passes": ("render_views",),
    "depth": ("depth_input", "depth_model", "write_depth"),
    "export_camera": ("camera_cloud", "write_frames", "depth_input", "depth_model",
                      "write_depth", "write_mattes", "camera_output"),
}

_LEGACY_KINDS = {
    "Расчёт камеры": "solve_camera",
    "Расчёт превью": "solve_camera",
    "Построение сплат-сцены": "build_splats",
    "Уточнение поз по сплатам": "refine_camera",
    "Превью Z-depth": "depth",
    "Экспорт камеры": "export_camera",
}

_MESSAGE_COUNTS = {
    "Поиск SIFT-точек · кадр {0} из {1}": "sift",
    "Сопоставление · кадр {0} из {1}": "matching",
    "Регистрация COLMAP · {0} / {1}": "registration",
    "Превью · обработано интервалов {0}/{1}": "solve_tail",
    "Подготовка кадров для сплатов · {0}/{1}": "prepare_splats",
    "gsplat · шаг {0}/{1} · {2:,} гауссиан": "train_splats",
    "Spirula · шаг {0}/{1} · {2:,} гауссиан": "train_splats",
    "gsplat · рендер {0}/{1}": "render_views",
    "Рендер проходов из сплатов · {0} / {1}": "render_views",
    "Подготовка ракурсов для меша · {0}/{1}": "render_views",
    "Spirula · реконструкция меша · {0}/{1}": "tsdf",
    "Рендеринг опорных изображений · {0} / {1}": "render_views",
    "Проверка контрольных точек: {0} / {1}": "refine_camera",
    "Маска трекинга · {0} / {1}": "tracking_mask",
    "Трекинг 2D-точки · обработано {0} / {1}": "tracking",
    "Планарный трекинг · {0} / {1}": "planar_tracking",
    "Декодировано кадров · {0} / {1}": "decode",
    "Запись футажа · {0} / {1}": "write_frames",
    "Запись PNG 16 бит · {0} / {1}": "write_frames",
    "Запись Z-depth · {0} / {1}": "write_depth",
    "Кадры с исправленной дисторсией · {0}/{1}": "write_frames",
    "Матте «{0}» · {1} / {2}": "write_mattes",
}

_MESSAGE_STAGES = {
    "Поиск опорных точек SIFT ({0}).": "sift",
    "Сопоставление точек между кадрами.": "matching",
    "Проверяю параллакс между разнесёнными по времени кадрами.": "registration",
    "Восстановление движения камеры и геометрии шота стандартным методом.": "registration",
    "Продольное движение камеры · строю 3D-модель по {0} опорным кадрам.": "registration",
    "Рассчитываю позу каждого кадра по точкам опорной 3D-модели.": "registration",
    "Сопоставляю промежуточные кадры с опорными.": "registration",
    "Строю разреженную опорную модель COLMAP для инициализации.": "registration",
    "Глобальное уточнение поз COLMAP…": "registration",
    "Совместно уточняю оптику, позы и 3D-точки по всему шоту.": "registration",
    "Триангулирую SIFT-точки выбранной детализации.": "registration",
    "Измерение ошибки репроекции в пикселях исходного кадра.": "solve_tail",
    "Измеряю промежуточные позы по оптическому потоку и 3D-точкам.": "solve_tail",
    "Рендеринг опорных изображений для {0} кадров": "render_views",
    "Объединение карт глубины · TSDF": "tsdf",
    "Расчёт карт дисторсии STMap": "write_frames",
    "Расчёт глубины по видео · {0}": "depth_input",
    "Экспорт цветного облака": "camera_cloud",
    "Запись композиции After Effects": "camera_output",
    "Запекание камеры в Blender": "camera_output",
    "Запись сцены Cinema 4D": "camera_output",
}

_REGISTRATION_ATTEMPTS = {
    "Восстановление движения камеры и геометрии шота стандартным методом.",
    "Продольное движение камеры · строю 3D-модель по {0} опорным кадрам.",
    "Рассчитываю позу каждого кадра по точкам опорной 3D-модели.",
}
_RVM_COUNT = re.compile(r"RVM · (CPU|CUDA) · (\d+)\s*/\s*(\d+)")
_WORKER_COUNTS = tuple((stage, re.compile(f"{prefix} (\\d+)\\s*/\\s*(\\d+){suffix}"))
                       for stage, prefix, suffix in (
    ("matte", r"(?:SAM 2\.1(?: Tiny)?|SAM 3\.1) ·", ""),
    ("depth_input", "Video Depth Anything ·", ""),
    ("tsdf", "Open3D · TSDF", ""),
    ("render_views", "Open3D ·", ""),
    ("train_splats", "gsplat · step", r" · .*"),
    ("render_views", "gsplat · render", ""),
))


@dataclass(frozen=True)
class ProgressState:
    percent: int | None
    elapsed: float
    remaining: float | None = None
    stage_only: bool = False
    cancelling: bool = False
    finished: bool = False


class JobProgress:
    def __init__(self, kind=None, *, title=None, clock=monotonic):
        self._clock = clock
        self._started = clock()
        self._finished = None
        self.cancelling = False
        self._samples = deque(maxlen=6)
        self._fraction = None
        self._node_position = None
        self._unmeasured_nodes = 0
        self.start_node(kind or _LEGACY_KINDS.get(title))

    def start_node(self, kind, index=0, total=1):
        if self.cancelling or self._finished is not None or not 0 <= index < total:
            return
        if self._node_position == (index - 1, total):
            # Reading a cached value or building a stream does not measure any work.
            self._unmeasured_nodes += int(not self._has_count)
        else:
            self._unmeasured_nodes = 0
        self._node_position = index, total
        self._index, self._total = index - self._unmeasured_nodes, total - self._unmeasured_nodes
        self._has_count = False
        self._plan = _PLANS.get(kind, ())
        self._phase = None
        self._steps = None
        self._rvm_device = None
        self._samples.clear()
        self._count = self._target = None
        self._measuring = False
        if self._index:
            self._advance(self._index / self._total)

    def _advance(self, fraction):
        self._fraction = max(self._fraction or 0., fraction)

    def _stage(self, phase, *, new_attempt=False):
        if phase != self._phase or new_attempt:
            self._samples.clear()
            self._count = self._target = None
        self._phase = phase
        self._measuring = False
        if phase in self._plan:
            before = self._plan.index(phase)
            if before:
                self._advance((self._index + before / len(self._plan)) / self._total)

    def _observe_count(self, phase, completed, total):
        # COLMAP passes numeric strings, while our frame workers pass integers.
        if not all(type(value) is int or isinstance(value, str) and value.isascii() and value.isdecimal()
                   for value in (completed, total)):
            return
        completed, total = int(completed), int(total)
        if not 0 <= completed <= total or total == 0:
            return
        self._has_count = self._has_count or completed > 0
        self._stage(phase)
        if total != self._target:
            self._samples.clear()
            self._target, self._count = total, None
        if self._count is None or completed > self._count:
            self._count = completed
            if completed:
                self._samples.append((completed, self._clock()))
        self._measuring = True
        plan = self._plan or (phase,)
        if phase in plan:
            fraction = (plan.index(phase) + self._count / total) / len(plan)
            self._advance((self._index + fraction) / self._total)

    def _restart(self):
        self._fraction = self._index / self._total if self._index else None
        self._rvm_device = None
        self._stage(None)

    def observe(self, message):
        if self.cancelling or self._finished is not None:
            return
        if isinstance(message, Message):
            source, values = message.source, message.values
            if source in _MESSAGE_COUNTS:
                fields = values[1:3] if source.startswith("Матте «") else values[:2]
                if len(fields) == 2:
                    self._observe_count(_MESSAGE_COUNTS[source], *fields)
            elif source in _MESSAGE_STAGES:
                self._stage(_MESSAGE_STAGES[source], new_attempt=source in _REGISTRATION_ATTEMPTS)
            elif source == "Обработка на GPU прервалась. Повторяю расчёт на CPU.":
                self._restart()
            elif source == "Обучение сплат-сцены · {0} · {1:,} шагов · {2} кадров" and len(values) >= 2:
                self._steps = values[1]
                self._observe_count("train_splats", 0, self._steps)
            elif source in ("Brush · шаг {0}", "Обучение сплатов · шаг {0}") and self._steps is not None and values:
                self._observe_count("train_splats", values[0], self._steps)
            return
        if not isinstance(message, str):
            return
        message = message.strip()
        if match := _RVM_COUNT.fullmatch(message):
            device, completed, total = match.groups()
            if self._rvm_device is not None and self._rvm_device != device:
                self._restart()
            self._rvm_device = device
            self._observe_count("matte", completed, total)
            return
        for phase, pattern in _WORKER_COUNTS:
            if match := pattern.fullmatch(message):
                self._observe_count(phase, *match.groups())
                return
        if message.startswith("RVM · CUDA → CPU ("):
            self._restart()
        elif message.startswith(("Video Depth Anything · CPU · ", "Video Depth Anything · CUDA · ")):
            self._stage("depth_model")
        elif message.startswith("Open3D · UV "):
            self._stage("tsdf")

    def cancel(self):
        self.cancelling = True

    def finish(self):
        if not self.cancelling:
            self._finished = self._clock()

    def snapshot(self):
        if self._finished is not None:
            return ProgressState(100, self._finished - self._started, finished=True)
        now = self._clock()
        elapsed = now - self._started
        percent = min(99, int(self._fraction * 100 + 1e-8)) if self._fraction is not None else None
        remaining = None
        if not self.cancelling and self._measuring and len(self._samples) >= 2 and self._count < self._target:
            (first, start), (last, end) = self._samples[0], self._samples[-1]
            interval, age = end - start, now - end
            if interval >= .5 and age <= max(8., min(45., 3 * interval / (len(self._samples) - 1))):
                estimate = (self._target - last) * interval / (last - first) - age
                if estimate > 0:
                    remaining = estimate
        # Registration has an unmeasured bundle-adjustment tail and can finish with missing poses.
        stage_only = (self._index < self._total - 1 or bool(self._plan and self._phase != self._plan[-1])
                      or self._phase in ("registration", "tsdf", "write_mattes"))
        return ProgressState(percent, elapsed, remaining, stage_only, self.cancelling)


def _duration(seconds):
    minutes, second = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02d}:{second:02d}" if hours else f"{minute:02d}:{second:02d}"


def progress_caption(state):
    elapsed = _duration(state.elapsed)
    if state.finished:
        return tr("100% · выполнено за {0}", elapsed)
    if state.cancelling:
        return tr("Остановка · прошло {0}", elapsed)
    if state.percent is None:
        return tr("Прошло {0} · оценка времени пока недоступна", elapsed)
    if state.remaining is None:
        return tr("{0}% · прошло {1} · оценка времени пока недоступна", state.percent, elapsed)
    caption = "{0}% · до конца этапа ≈ {1}" if state.stage_only else "{0}% · осталось ≈ {1}"
    return tr(caption, state.percent, _duration(max(1, round(state.remaining))))


def compact_progress_caption(state):
    elapsed = _duration(state.elapsed)
    if state.percent is None:
        return elapsed
    if state.remaining is not None and not state.cancelling:
        return f"{state.percent}% · ≈ {_duration(max(1, round(state.remaining)))}"
    return f"{state.percent}% · {elapsed}"
