"""Build a native tracked scene and bake selected camera, markers and geometry to FBX."""

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import statistics
import sys

import bpy
from mathutils import Matrix, Vector


def _add_reference_points(scene, camera, points, selected_ids):
    if not points:
        return
    collection = bpy.data.collections.new("Tracking_reference")
    scene.collection.children.link(collection)
    coordinates = [Vector(point["xyz"]) for point in points]
    distance = statistics.median((position - camera.location).length for position in coordinates)
    marker_size = max(distance * 0.002, 0.0001)
    for point, position in zip(points, coordinates):
        marker = bpy.data.objects.new(point.get("name") or f"Track_{point['id']:06}", None)
        collection.objects.link(marker)
        marker.location = position
        marker.empty_display_type = "PLAIN_AXES"
        marker.empty_display_size = marker_size
        marker.hide_render = True
        if point["id"] in selected_ids:
            marker.select_set(True)


def _add_background(camera_data, plate, length):
    image = bpy.data.images.load(plate["load"], check_existing=False)
    if length > 1:
        image.source = "SEQUENCE"
    if "relative" in plate:
        image.filepath = plate["relative"]
    camera_data.show_background_images = True
    background = camera_data.background_images.new()
    background.image = image
    background.display_depth = "BACK"
    background.alpha = 1.0
    background.image_user.frame_start = 0
    background.image_user.frame_duration = length
    background.image_user.use_auto_refresh = True
    if length > 1:
        file_number = re.search(r"[0-9]+$", Path(plate["load"]).stem)
        if file_number:
            first_number = int(file_number.group())
            # ImageUser assigns sample 1 to the first frame before applying the offset.
            background.image_user.frame_offset = first_number - 1
            background.image_user.frame_current = first_number


def _add_cloud(file):
    if not file:
        return
    selected = list(bpy.context.selected_objects)
    result = bpy.ops.wm.ply_import(filepath=file, forward_axis="Y", up_axis="Z", import_colors="SRGB",
                                   use_scene_unit=False, merge_verts=False)
    if "FINISHED" not in result:
        raise RuntimeError(f"Could not load the point cloud from {file}.")
    cloud = bpy.context.active_object
    cloud.name = "Scene_points"
    if cloud.data.color_attributes.active_color is None:
        raise RuntimeError(f"Missing vertex colors in {file}.")
    cloud.select_set(True)
    for obj in selected:
        obj.select_set(True)


def _add_cubes(scene, geometry):
    if not geometry:
        return
    boxes_only = all(obj.get("kind", "cube") == "cube" for obj in geometry["objects"])
    collection = bpy.data.collections.new("Test cubes" if boxes_only else "Primitives")
    scene.collection.children.link(collection)
    material = bpy.data.materials.new("Test cube")
    for cube in geometry["objects"]:
        mesh = bpy.data.meshes.new(cube["name"])
        mesh.from_pydata(cube.get("vertices", geometry["vertices"]), [], cube.get("faces", geometry["faces"]))
        mesh.materials.append(material)
        uv = mesh.uv_layers.new(name="UVMap")
        if cube.get("kind", "cube") == "cube":
            for face in mesh.polygons:
                column, row = face.index % 3, face.index // 3
                for loop, (u, v) in zip(face.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
                    uv.uv[loop].vector = ((column + u) / 3., (row + v) / 2.)
        else:
            tiles = math.ceil(math.sqrt(len(mesh.polygons)))
            for face in mesh.polygons:
                origin, end = (mesh.vertices[i].co for i in face.vertices[:2])
                x = (end - origin).normalized()
                y = face.normal.cross(x)
                relative = [mesh.vertices[i].co - origin for i in face.vertices]
                u, v = [p.dot(x) for p in relative], [p.dot(y) for p in relative]
                low_u, low_v = min(u), min(v)
                extent = max(max(u) - low_u, max(v) - low_v, 1e-9)
                col, row = face.index % tiles, face.index // tiles
                for loop, sx, sy in zip(face.loop_indices, u, v):
                    uv.uv[loop].vector = ((col + .03 + .94 * (sx - low_u) / extent) / tiles,
                                          (row + .03 + .94 * (sy - low_v) / extent) / tiles)
        mesh.update()
        obj = bpy.data.objects.new(cube["name"], mesh)
        collection.objects.link(obj)
        obj.matrix_world = Matrix(cube["matrix"])
        obj["tracking_cube_id"] = cube["id"]
        obj.select_set(True)


def _make_scene(job):
    scene = bpy.context.scene
    for item in list(scene.objects):
        bpy.data.objects.remove(item, do_unlink=True)
    for collection in list(scene.collection.children):
        bpy.data.collections.remove(collection)

    width, height = job["image_size"]
    frames = job["frames"]
    fps = Fraction(job["fps"])
    max_fps = bpy.types.RenderSettings.bl_rna.properties["fps"].hard_max
    fps_base_limit = bpy.types.RenderSettings.bl_rna.properties["fps_base"].hard_max
    if fps.numerator <= max_fps and fps.denominator <= fps_base_limit:
        scene.render.fps = fps.numerator
        scene.render.fps_base = fps.denominator
    else:
        scene.render.fps = max(1, round(fps))
        scene.render.fps_base = float(scene.render.fps / fps)
    scene.name = "Camera_track"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.frame_start = 0
    scene.frame_end = len(frames) - 1
    unit = job.get("display_unit")
    scene.unit_settings.system = "METRIC" if unit else "NONE"
    if unit:
        scene.unit_settings.scale_length = 1.
        scene.unit_settings.length_unit = {"mm": "MILLIMETERS", "cm": "CENTIMETERS", "m": "METERS"}[unit]
    scene["tracking_fps"] = str(fps)
    scene["tracking_world_scale"] = "meters" if unit else "arbitrary"
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"

    collection = bpy.data.collections.new("Tracking_camera")
    scene.collection.children.link(collection)
    camera_data = bpy.data.cameras.new("Shot_lens")
    camera = bpy.data.objects.new("Shot_camera", camera_data)
    collection.objects.link(camera)
    scene.camera = camera
    camera.rotation_mode = "QUATERNION"
    camera_data.type = "PERSP"
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = max(36.0, 1.01 * width / min(frame["focal_px"] for frame in frames))
    camera_data.sensor_height = camera_data.sensor_width * height / width
    camera_data.clip_start = 0.001
    camera_data.clip_end = 10000

    basis = Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))
    previous = None
    for frame_number, frame in enumerate(frames):
        matrix = Matrix(frame["c2w"]) @ basis
        camera.location = matrix.to_translation()
        rotation = matrix.to_quaternion()
        if previous is not None:
            rotation.make_compatible(previous)
        camera.rotation_quaternion = rotation
        previous = rotation.copy()
        camera_data.lens = frame["focal_px"] * camera_data.sensor_width / width
        if not math.isclose(
            camera_data.lens * width / camera_data.sensor_width, frame["focal_px"], rel_tol=1e-5
        ):
            raise ValueError("The rectified focal length is outside Blender's camera range.")
        camera.keyframe_insert(data_path="location", frame=frame_number)
        camera.keyframe_insert(data_path="rotation_quaternion", frame=frame_number)
        camera_data.keyframe_insert(data_path="lens", frame=frame_number)

    scene.frame_set(scene.frame_start)
    _add_reference_points(scene, camera, job["points"], set(job.get("reference_ids", [])))
    _add_cloud(job.get("cloud"))
    _add_cubes(scene, job.get("test_cubes"))
    if job["background"]:
        _add_background(camera_data, job["background"], len(frames))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                if job.get("cloud"):
                    area.spaces.active.shading.color_type = "VERTEX"
    bpy.context.view_layer.objects.active = camera
    camera.select_set(True)
    return camera


def main():
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    with job_path.open(encoding="utf-8") as stream:
        job = json.load(stream)
    _make_scene(job)
    if job["blend_file"]:
        result = bpy.ops.wm.save_as_mainfile(
            filepath=job["blend_file"], check_existing=False, relative_remap=False,
        )
        if "FINISHED" not in result:
            raise RuntimeError("The Blender project was not saved.")
    if job["fbx_file"]:
        result = bpy.ops.export_scene.fbx(
            filepath=job["fbx_file"], check_existing=False, use_selection=True,
            object_types={"CAMERA", "EMPTY", "MESH"},
            axis_forward="-Z", axis_up="Y",
            global_scale=1.0, apply_scale_options="FBX_SCALE_UNITS",
            bake_anim=True, bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
            bake_anim_step=1.0, bake_anim_simplify_factor=0.0, use_custom_props=True,
        )
        if "FINISHED" not in result:
            raise RuntimeError("The FBX camera was not saved.")


if __name__ == "__main__":
    main()
