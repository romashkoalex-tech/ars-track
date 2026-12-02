"""AR:S_Track scene importer for Cinema 4D Script Manager and c4dpy.

Keep this script next to camera.json. In Script Manager, Execute creates a
separate editable document and saves a new .c4d in the export directory.
Command line: c4dpy import_cinema4d.py camera.json scene.c4d
"""

from fractions import Fraction
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

try:
    import c4d
except ModuleNotFoundError:
    c4d = None


VERTEX = struct.Struct("<3d3B")
TRIANGLE = struct.Struct("<B3i")
LINEAR = tuple(v / 255 / 12.92 if v / 255 <= .04045 else ((v / 255 + .055) / 1.055) ** 2.4
               for v in range(256))


def xyz_cinema(xyz, scale=1):
    """RH Z-up export -> Cinema's LH Y-up world."""
    x, y, z = xyz
    return x * scale, z * scale, y * scale


def camera_basis(pose, scale):
    # Cinema's camera points along +Z and its local +Y points up.
    origin, right, down, forward = (xyz_cinema([pose[i][j] for i in range(3)], scale if j == 3 else 1)
                                    for j in (3, 0, 1, 2))
    return origin, right, tuple(-v for v in down), forward


def read_ply_header(stream):
    def line():
        raw = stream.readline(256)
        if not raw.endswith(b"\n"):
            raise ValueError("Invalid AR:S_Track PLY header.")
        return raw.decode("ascii").strip()

    def element(name):
        row = line().split()
        if len(row) != 3 or row[:2] != ["element", name] or not row[2].isdecimal():
            raise ValueError("Invalid PLY element " + name)
        return int(row[2])

    if line() != "ply" or line() != "format binary_little_endian 1.0":
        raise ValueError("Expected a binary little-endian AR:S_Track PLY.")
    count = element("vertex")
    props = ["double x", "double y", "double z", "uchar red", "uchar green", "uchar blue"]
    if [line() for _ in props] != ["property " + s for s in props]:
        raise ValueError("Unsupported PLY vertex layout.")
    pos = stream.tell()
    faces = 0
    if line() != "end_header":
        stream.seek(pos)
        faces = element("face")
        if line() != "property list uchar int vertex_indices" or line() != "end_header":
            raise ValueError("Unsupported PLY face layout.")
    pos = stream.tell()
    stream.seek(0, os.SEEK_END)
    if stream.tell() - pos != VERTEX.size * count + TRIANGLE.size * faces:
        raise ValueError("Incomplete PLY vertex or triangle data.")
    stream.seek(pos)
    return count, faces


def records(stream, item, count):
    while count:
        block = min(count, 8192)
        yield from item.iter_unpack(stream.read(block * item.size))
        count -= block


def _material(doc, obj, shader, name, luminance=False):
    material = c4d.BaseMaterial(c4d.Mmaterial)
    material.SetName(name)
    material[c4d.MATERIAL_USE_COLOR] = not luminance
    material[c4d.MATERIAL_USE_LUMINANCE] = luminance
    material[c4d.MATERIAL_USE_REFLECTION] = False
    material.InsertShader(shader)
    material[c4d.MATERIAL_LUMINANCE_SHADER if luminance else c4d.MATERIAL_COLOR_SHADER] = shader
    doc.InsertMaterial(material)
    tag = obj.MakeTag(c4d.Ttexture)
    tag[c4d.TEXTURETAG_MATERIAL] = material
    if luminance:
        tag[c4d.TEXTURETAG_PROJECTION] = c4d.TEXTURETAG_PROJECTION_FRONTAL
    material.Message(c4d.MSG_UPDATE)


def _geometry(doc, path, scale, name):
    with path.open("rb") as stream:
        count, faces = read_ply_header(stream)
        obj = c4d.PolygonObject(count, faces)
        obj.SetName(name)
        doc.InsertObject(obj)
        colors = c4d.VertexColorTag(count)
        colors.SetName("Point colors")
        obj.InsertTag(colors)
        colors.SetPerPointMode(True)
        colors[c4d.ID_VERTEXCOLOR_DRAWPOINTS] = not faces
        handle = colors.GetDataAddressW()
        for i, (x, y, z, r, g, b) in enumerate(records(stream, VERTEX, count)):
            if not all(map(math.isfinite, (x, y, z))):
                raise ValueError("Non-finite PLY point.")
            obj.SetPoint(i, c4d.Vector(*xyz_cinema((x, y, z), scale)))
            color = c4d.Vector4d(LINEAR[r], LINEAR[g], LINEAR[b], 1)
            c4d.VertexColorTag.SetPoint(handle, None, None, i, color)
        for i, (size, a, b, c) in enumerate(records(stream, TRIANGLE, faces)):
            if size != 3 or min(a, b, c) < 0 or max(a, b, c) >= count:
                raise ValueError("Invalid PLY triangle indices.")
            # Reflect the winding with the change of world handedness.
            obj.SetPolygon(i, c4d.CPolygon(a, c, b))
    obj.Message(c4d.MSG_UPDATE)
    colors.Message(c4d.MSG_UPDATE)
    if faces:
        shader = c4d.BaseShader(c4d.Xvertexmap)
        shader[c4d.SLA_DIRTY_VMAP_OBJECT] = colors
        _material(doc, obj, shader, "Surface vertex colors")


def _curve(obj, param, component=None, dtype=None):
    if component is None:
        desc = c4d.DescID(c4d.DescLevel(param, dtype or c4d.DTYPE_REAL, 0))
    else:
        desc = c4d.DescID(c4d.DescLevel(param, c4d.DTYPE_VECTOR, 0),
                          c4d.DescLevel(component, c4d.DTYPE_REAL, 0))
    track = c4d.CTrack(obj, desc)
    obj.InsertTrackSorted(track)
    return track.GetCurve()


def _cubes(doc, geometry, scale):
    if not geometry:
        return
    parent = c4d.BaseObject(c4d.Onull)
    boxes_only = all(obj.get("kind", "cube") == "cube" for obj in geometry["objects"])
    parent.SetName("Test cubes" if boxes_only else "Primitives")
    doc.InsertObject(parent)
    for cube in geometry["objects"]:
        vertices = [c4d.Vector(*xyz_cinema(v, scale)) for v in cube.get("vertices", geometry["vertices"])]
        polygons = []
        for polygon in cube.get("faces", geometry["faces"]):
            # The axis swap reflects the local geometry and requires reversed winding.
            face = polygon[::-1]
            if len(face) <= 4:
                polygons.append(c4d.CPolygon(*face) if len(face) == 4 else c4d.CPolygon(*face, face[-1]))
            else:
                polygons.extend(c4d.CPolygon(face[0], face[i - 1], face[i], face[i]) for i in range(2, len(face)))
        obj = c4d.PolygonObject(len(vertices), len(polygons))
        obj.SetName(cube["name"])
        obj.InsertUnderLast(parent)
        obj.SetAllPoints(vertices)
        for i, polygon in enumerate(polygons):
            obj.SetPolygon(i, polygon)
        matrix = cube["matrix"]
        # Change both the local basis and the world basis: B * matrix * inverse(B).
        offset, x, y, z = (c4d.Vector(*xyz_cinema([row[j] for row in matrix[:3]], scale if j == 3 else 1))
                           for j in (3, 0, 2, 1))
        obj.SetMg(c4d.Matrix(offset, x, y, z))
        obj.Message(c4d.MSG_UPDATE)


def _key(curve, when, value):
    key = curve.AddKey(when)["key"]
    key.SetValue(curve, value)
    key.SetInterpolation(curve, c4d.CINTERPOLATION_LINEAR)


def _time(frame, fps):
    seconds = Fraction(frame, 1) / fps
    return c4d.BaseTime(seconds.numerator, seconds.denominator)


def _switch_time(frame, first, fps):
    # Place a discrete change between samples. A renderer rounding a time to
    # the editor's integer-fps grid must not fall on the previous camera cut.
    return _time(frame if frame == first else Fraction(2 * frame - 1, 2), fps)


def _camera(doc, samples, lenses, offset, fps, width, scale, name):
    camera = c4d.BaseObject(c4d.Ocamera)
    camera.SetName(name)
    doc.InsertObject(camera)
    camera[c4d.CAMERAOBJECT_APERTURE] = 36.0
    components = (c4d.VECTOR_X, c4d.VECTOR_Y, c4d.VECTOR_Z)
    curves = [_curve(camera, p, axis) for p in (c4d.ID_BASEOBJECT_REL_POSITION,
                                                 c4d.ID_BASEOBJECT_REL_ROTATION) for axis in components]
    focal = _curve(camera, c4d.CAMERAOBJECT_FOCUS)
    previous = None
    for i, frame in enumerate(samples):
        basis = camera_basis(frame["world_from_camera"], scale)
        origin, right, up, forward = (c4d.Vector(*v) for v in basis)
        matrix = c4d.Matrix(origin, right, up, forward)
        angle = c4d.utils.MatrixToHPB(matrix, c4d.ROTATIONORDER_HPB)
        if previous is not None:
            angle = c4d.utils.GetOptimalAngle(previous, angle, c4d.ROTATIONORDER_HPB)
        previous = angle
        lens = lenses[str(frame["render_camera_id"])]
        mm = 36.0 * lens["params"][0] / width
        if i == 0:
            camera.SetMg(matrix)
            camera[c4d.CAMERAOBJECT_FOCUS] = mm
        when = _time(offset + i, fps)
        values = (origin.x, origin.y, origin.z, angle.x, angle.y, angle.z)
        for curve, value in zip(curves, values):
            _key(curve, when, value)
        _key(focal, when, mm)
    return camera


def _cameras(doc, frames, lenses, first, fps, width, scale):
    def registered(frame):
        key = str(frame.get("render_camera_id"))
        return (frame.get("world_from_camera") is not None and key in lenses
                and str(frame.get("camera_id", key)) == key)

    stage = c4d.BaseObject(c4d.Ostage)
    stage.SetName("Camera cuts")
    doc.InsertObject(stage)
    switches = _curve(stage, c4d.STAGEOBJECT_CLINK, dtype=c4d.DTYPE_BASELISTLINK)
    offset = first
    any_camera = False
    gap_camera = None
    for valid, group in groupby(frames, key=registered):
        segment = list(group)
        span = f"{offset}–{offset + len(segment) - 1}"
        when = _switch_time(offset, first, fps)
        if valid:
            camera = _camera(doc, segment, lenses, offset, fps, width, scale, "Camera " + span)
            any_camera = True
        else:
            c4d.documents.AddMarker(doc, None, _time(offset, fps), "Unsolved frames " + span)
            if gap_camera is None:
                gap_camera = c4d.BaseObject(c4d.Ocamera)
                gap_camera.SetName("Unsolved – background only")
                gap_camera[c4d.CAMERAOBJECT_NEAR_CLIPPING_ENABLE] = True
                gap_camera[c4d.CAMERAOBJECT_NEAR_CLIPPING] = .001
                gap_camera[c4d.CAMERAOBJECT_FAR_CLIPPING_ENABLE] = True
                gap_camera[c4d.CAMERAOBJECT_FAR_CLIPPING] = .002
                doc.InsertObject(gap_camera)
            camera = gap_camera
        key = switches.AddKey(when)["key"]
        key.SetGeData(switches, camera)
        key.SetInterpolation(switches, c4d.CINTERPOLATION_STEP)
        if offset == first:
            stage[c4d.STAGEOBJECT_CLINK] = camera
        offset += len(segment)
    if not any_camera:
        raise ValueError("The selected range has no registered camera.")


def _references(doc, payload, scale):
    picks = (payload.get("scene_alignment") or {}).get("reference_points", {})
    chosen = {int(v) for v in picks.values()}
    chosen.update(int(p["id"]) for p in payload.get("points", []) if p.get("source") == "manual_2d")
    points = sorted(payload.get("points", []), key=lambda p: (
        int(p["id"]) not in chosen, -p.get("track_length", 0), p.get("error_px") or 0, int(p["id"])))
    if not points:
        return
    parent = c4d.BaseObject(c4d.Onull)
    parent.SetName("Tracking references")
    doc.InsertObject(parent)
    for index, point in enumerate(points):
        ident = int(point["id"])
        if index >= 64 and ident not in chosen:
            break
        obj = c4d.BaseObject(c4d.Onull)
        obj.SetName(point.get("name") or ("Anchor " if ident in chosen else "Track ") + str(ident))
        obj.InsertUnderLast(parent)
        obj.SetRelPos(c4d.Vector(*xyz_cinema(point["xyz"], scale)))
        obj[c4d.NULLOBJECT_RADIUS] = scale * .01


def _plate(doc, frames, folder, first, fps):
    names = [f.get("undistorted_file") for f in frames]
    if not all(names) or not all((folder / n).is_file() for n in names):
        return
    paths = [folder / name for name in names]
    # Native Bitmap Shader treats purely numeric filenames as a single still.
    # New exports have a prefix. Older export folders can be opened as well.
    if paths[0].stem.isdecimal() and len(paths) > 1:
        aliases = folder / "c4d_plate"
        aliases.mkdir(exist_ok=True)
        for i, src in enumerate(paths):
            dst = aliases / ("plate_" + src.name)
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
            paths[i] = dst
    first_number = int(re.search(r"\d+$", paths[0].stem).group())
    obj = c4d.BaseObject(c4d.Obackground)
    obj.SetName("Undistorted plate")
    doc.InsertObject(obj)
    bitmap = c4d.BaseShader(c4d.Xbitmap)
    bitmap[c4d.BITMAPSHADER_FILENAME] = os.path.relpath(paths[0], doc.GetDocumentPath())
    _material(doc, obj, bitmap, "Undistorted plate", luminance=True)
    c4d.CallButton(bitmap, c4d.BITMAPSHADER_CALCULATE)
    bitmap[c4d.BITMAPSHADER_TIMING_MODE] = c4d.BITMAPSHADER_TIMING_MODE_SIMPLE
    bitmap[c4d.BITMAPSHADER_TIMING_TIMING] = c4d.BITMAPSHADER_TIMING_TIMING_AREA
    bitmap[c4d.BITMAPSHADER_TIMING_FROM] = first_number
    bitmap[c4d.BITMAPSHADER_TIMING_TO] = first_number + len(frames) - 1
    bitmap[c4d.BITMAPSHADER_TIMING_FPS] = float(fps)
    # The bitmap shader floors its normalized sequence time. Put each source
    # sample in the centre of its frame interval, including NTSC render times.
    half = Fraction(1, 2)
    bitmap[c4d.BITMAPSHADER_TIMING_RANGEFROM] = _time(first - half, fps)
    bitmap[c4d.BITMAPSHADER_TIMING_RANGETO] = _time(first + len(frames) - 1 - half, fps)


def build_scene(camera_json, *, document_folder=None):
    """Create an independent native document without affecting open projects."""
    if c4d is None:
        raise RuntimeError("Run this script in Cinema 4D or c4dpy.")
    path = Path(camera_json).resolve()
    with path.open(encoding="utf-8-sig") as stream:
        payload = json.load(stream)
    frames, fps = payload["frames"], Fraction(payload["fps"])
    first = int((payload.get("tracking_range") or [0])[0])
    width, height = map(int, payload["image_size"])
    if not frames or fps <= 0 or min(width, height) <= 0:
        raise ValueError("Invalid shot dimensions, duration or frame rate.")
    start, end = _time(first, fps), _time(first + len(frames) - 1, fps)
    doc = c4d.documents.BaseDocument()
    doc.SetDocumentPath(str(Path(document_folder).resolve() if document_folder else path.parent))
    doc.SetDocumentName("camera.c4d")
    unit = doc[c4d.DOCUMENT_DOCUNIT]
    unit.SetUnitScale(1.0, c4d.DOCUMENT_UNIT_CM)
    doc[c4d.DOCUMENT_DOCUNIT] = unit
    scale = 100 if payload.get("axes", {}).get("world_scale") == "meters" else 1
    doc.SetFps(max(1, round(fps)))
    doc.SetMaxTime(end)
    doc.SetMinTime(start)
    doc.SetLoopMaxTime(end)
    doc.SetLoopMinTime(start)
    settings = doc.GetActiveRenderData()
    # The portable scene uses Cinema's built-in vertex-color shader and background.
    settings[c4d.RDATA_RENDERENGINE] = c4d.RDATA_RENDERENGINE_STANDARD
    settings[c4d.RDATA_XRES], settings[c4d.RDATA_YRES] = width, height
    settings[c4d.RDATA_PIXELASPECT] = 1.0
    settings[c4d.RDATA_FILMASPECT] = width / height
    if hasattr(c4d, "RDATA_FRAMERATE_SYNC_WITH_PROJECT"):
        settings[c4d.RDATA_FRAMERATE_SYNC_WITH_PROJECT] = False
    settings[c4d.RDATA_FRAMERATE] = float(fps)
    settings[c4d.RDATA_FRAMESEQUENCE] = c4d.RDATA_FRAMESEQUENCE_MANUAL
    settings[c4d.RDATA_FRAMEFROM], settings[c4d.RDATA_FRAMETO] = start, end
    _cameras(doc, frames, payload["render_cameras"], first, fps, width, scale)
    _references(doc, payload, scale)
    _cubes(doc, payload.get("test_cubes"), scale)
    # Earlier standalone exports may still have a colored surface stored beside the camera.
    for kind, name in (("cloud", "Scene points"), ("mesh", "Scene mesh")):
        file = payload.get("artifacts", {}).get(kind)
        if file:
            _geometry(doc, path.parent / file, scale, name)
    _plate(doc, frames, path.parent, first, fps)
    doc.SetTime(start)
    doc.ExecutePasses(None, True, True, True, c4d.BUILDFLAGS_NONE)
    return doc


def export_native(camera_json, output_c4d):
    """Save a new native file, returning its document for optional GUI display."""
    output = Path(output_c4d).resolve()
    if output.exists():
        raise FileExistsError(str(output))
    doc = build_scene(camera_json, document_folder=output.parent)
    # Save alongside the final file so that relative footage paths retain their base.
    fd, staging = tempfile.mkstemp(prefix=".splats-", suffix=".c4d", dir=output.parent)
    os.close(fd)
    try:
        ok = c4d.documents.SaveDocument(doc, staging, c4d.SAVEDOCUMENTFLAGS_DONTADDTORECENTLIST,
                                        c4d.FORMAT_C4DEXPORT)
        if not ok or not os.path.getsize(staging):
            raise OSError("Cinema 4D could not save the scene.")
        os.rename(staging, output)
    finally:
        Path(staging).unlink(missing_ok=True)
    doc.SetDocumentName(output.name)
    doc.SetDocumentPath(str(output.parent))
    return doc


def main():
    if len(sys.argv) >= 3 and sys.argv[-2].lower().endswith(".json") and sys.argv[-1].lower().endswith(".c4d"):
        print("SPLATS_C4D_READY", flush=True)
        export_native(sys.argv[-2], sys.argv[-1])
        return
    script = globals().get("__file__")
    path = (Path(script).resolve().parent if script else Path.cwd()) / "camera.json"
    if not path.is_file():
        selected = c4d.storage.LoadDialog(title="AR:S_Track · camera.json", flags=c4d.FILESELECT_LOAD)
        if not selected:
            return
        path = Path(selected)
    output = path.with_name("camera.c4d")
    index = 2
    while output.exists():
        output = path.with_name(f"camera-{index}.c4d")
        index += 1
    try:
        doc = export_native(path, output)
    except (OSError, ValueError, RuntimeError) as error:
        c4d.gui.MessageDialog(str(error))
        return
    c4d.documents.InsertBaseDocument(doc)
    c4d.documents.SetActiveDocument(doc)
    c4d.EventAdd()


if __name__ == "__main__":
    main()
