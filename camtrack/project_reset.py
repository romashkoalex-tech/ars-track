"""Return a shot to its imported plate while preserving the media and exports."""

from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp

from .i18n import Message
from .node_graph import Graph, Node, save_graph
from .project import MANIFEST, ShotProject, check_cancel, project_asset_path, report, validate_folders


_RESULT_FOLDERS = ("work", "masks", "splats")
_PLATE_FIELDS = ("version", "title", "source", "frames", "fps", "image_size", "folders",
                 "source_timecode", "source_sample_aspect_ratio", "resampled")


def _result_paths(project):
    root = project.directory
    folders = validate_folders(project.data.get("folders"))
    protected = [(root / kind).resolve() for kind in (folders["frames"], folders["exports"], MANIFEST)]
    source = project.data.get("source")
    if isinstance(source, str) and source:
        protected.append(project_asset_path(root, source).resolve())

    paths = [root / folders[kind] for kind in _RESULT_FOLDERS]
    paths.extend(project.solution_path(preview, before_splats=before)
                 for preview in (False, True) for before in (False, True))
    for index, path in enumerate(paths):
        overlaps = any(path.is_relative_to(other) or other.is_relative_to(path)
                       for other in (*protected, *paths[:index]))
        if not path.is_relative_to(root) or path.resolve() != path or overlaps:
            raise ValueError(Message("Нельзя безопасно очистить путь «{0}».", path))
        if path.exists() and path.is_dir() != (index < len(_RESULT_FOLDERS)):
            raise ValueError(Message("Нельзя безопасно очистить путь «{0}».", path))
    return paths


def reset_project_to_footage(project, *, progress=None, cancel=None):
    """Replace only generated results and project edits, with rollback before publication."""
    project = ShotProject.open(project.directory)
    root = project.directory
    paths = _result_paths(project)
    data = {key: project.data[key] for key in _PLATE_FIELDS if key in project.data}
    if len(project.frames) >= 2:
        data["tracking_range"] = [0, len(project.frames) - 1]
    graph = Graph((Node("footage", "footage", 0., 0.),)) if project.frames else Graph()
    check_cancel(cancel)
    stage = Path(mkdtemp(prefix=".ars-reset-", dir=root)).resolve()
    if stage.parent != root:
        raise ValueError(Message("Нельзя безопасно очистить путь «{0}».", stage))

    fresh = ShotProject(stage / "fresh", data)
    previous = stage / "previous"
    moved, installed = [], []
    try:
        previous.mkdir()
        for kind in _RESULT_FOLDERS:
            fresh.subdir(kind).mkdir(parents=True, exist_ok=True)
        fresh.save()
        save_graph(fresh, graph, workflow=True)
        check_cancel(cancel)

        for index, path in enumerate(paths):
            if path.exists():
                backup = previous / str(index)
                path.rename(backup)
                moved.append((path, backup))
        for kind, destination in zip(_RESULT_FOLDERS, paths, strict=False):
            folder = fresh.subdir(kind)
            destination.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(destination)
            installed.append((destination, folder))
        (fresh.directory / MANIFEST).replace(root / MANIFEST)
    except BaseException:
        try:
            for path, backup in reversed(installed):
                path.rename(backup)
            for path, backup in reversed(moved):
                backup.rename(path)
        except OSError as error:
            raise RuntimeError(Message("Не удалось восстановить рабочие файлы. Резервная папка · {0}", stage)) from error
        rmtree(stage, ignore_errors=True)
        raise

    report(progress, Message("Удаление кэша и результатов…"))
    try:
        rmtree(stage)
    except OSError:
        return ShotProject(root, data), stage
    return ShotProject(root, data), None
