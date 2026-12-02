#target aftereffects
// File > Scripts > Run Script File. Keep the undistorted folder beside this file.
(function () {
    // SHOT_DATA

    var file = new File($.fileName);
    var plate = shot.plate ? new File(file.parent.fsName + "/" + shot.plate) : null;
    if (plate && !plate.exists) {
        throw new Error(shot.missingPlate + "\n" + plate.fsName);
    }

    function setKeys(property, times, values, straightPositionPath) {
        property.setValuesAtTimes(times, values);
        var linear = KeyframeInterpolationType.LINEAR;
        for (var k = 1; k <= property.numKeys; k++) {
            property.setInterpolationTypeAtKey(k, linear, linear);
            // AE also reports Orientation as spatial. Changing its path tangents
            // alters the baked Y/Z angles, so only edit the Position path here.
            if (straightPositionPath) {
                property.setSpatialAutoBezierAtKey(k, false);
                property.setSpatialContinuousAtKey(k, false);
                property.setSpatialTangentsAtKey(k, [0, 0, 0], [0, 0, 0]);
            }
        }
    }

    function addCamera(comp, first, end) {
        var name = "Shot Camera";
        if (first > 0 || end < samples.length) {
            name += " [" + (shot.startFrame + first) + "–" + (shot.startFrame + end - 1) + "]";
        }
        var camera = comp.layers.addCamera(name, [shot.width / 2, shot.height / 2]);
        camera.autoOrient = AutoOrientType.NO_AUTO_ORIENT;
        camera.startTime = 0;
        camera.inPoint = first * comp.frameDuration;
        camera.outPoint = end * comp.frameDuration;

        var times = [], positions = [], orientations = [], zooms = [];
        for (var n = first; n < end; n++) {
            times.push(n * comp.frameDuration);
            positions.push(samples[n].slice(0, 3));
            orientations.push(samples[n].slice(3, 6));
            zooms.push(samples[n][6]);
        }
        var transform = camera.property("ADBE Transform Group");
        setKeys(transform.property("ADBE Position"), times, positions, true);
        setKeys(transform.property("ADBE Orientation"), times, orientations);
        var optics = camera.property("ADBE Camera Options Group");
        setKeys(optics.property("ADBE Camera Zoom"), times, zooms);
        optics.property("ADBE Camera Depth of Field").setValue(0);
        return camera;
    }

    function addMarkers(comp) {
        // Duplicating one native null keeps every landmark independently editable
        // without creating another footage source for every point.
        var template = null;
        for (var n = 0; n < markers.length; n++) {
            var point = markers[n];
            var layer = template ? template.duplicate() : comp.layers.addNull(comp.duration);
            if (!template) {
                template = layer;
                template.threeDLayer = true;
                template.startTime = 0;
                template.inPoint = 0;
                template.outPoint = comp.duration;
                var settings = layer.property("ADBE Transform Group");
                settings.property("ADBE Anchor Point").setValue([layer.width / 2, layer.height / 2, 0]);
                settings.property("ADBE Scale").setValue([12, 12, 12]);
            }
            layer.name = point[3] || (point[2] ? "Anchor " : "Track ") + point[0];
            layer.label = point[2] ? 9 : 14;
            layer.property("ADBE Transform Group").property("ADBE Position").setValue(point[1]);
        }
    }

    function addCubes(comp) {
        for (var i = 0; i < shot.cubes.length; i++) {
            var cube = shot.cubes[i];
            var parent = comp.layers.addNull(comp.duration);
            parent.name = cube.name;
            parent.threeDLayer = true;
            var transform = parent.property("ADBE Transform Group");
            transform.property("ADBE Anchor Point").setValue([0, 0, 0]);
            transform.property("ADBE Position").setValue(cube.position);
            transform.property("ADBE Orientation").setValue(cube.orientation);
            for (var j = 0; j < cube.faces.length; j++) {
                var face = cube.faces[j];
                var layer = comp.layers.addShape();
                layer.name = cube.name + " · " + (j + 1);
                layer.threeDLayer = true;
                layer.setParentWithJump(parent);
                var t = layer.property("ADBE Transform Group");
                t.property("ADBE Anchor Point").setValue([0, 0, 0]);
                t.property("ADBE Position").setValue(face.position);
                t.property("ADBE Orientation").setValue(face.orientation);
                var group = layer.property("ADBE Root Vectors Group").addProperty("ADBE Vector Group");
                var vectors = group.property("ADBE Vectors Group");
                if (face.vertices) {
                    var path = vectors.addProperty("ADBE Vector Shape - Group");
                    var shape = new Shape();
                    shape.vertices = face.vertices;
                    var tangents = [];
                    for (var k = 0; k < face.vertices.length; k++) {
                        tangents.push([0, 0]);
                    }
                    shape.inTangents = tangents;
                    shape.outTangents = tangents;
                    shape.closed = true;
                    path.property("ADBE Vector Shape").setValue(shape);
                } else {
                    var rect = vectors.addProperty("ADBE Vector Shape - Rect");
                    rect.property("ADBE Vector Rect Size").setValue(face.size);
                }
                var fill = vectors.addProperty("ADBE Vector Graphic - Fill");
                fill.property("ADBE Vector Fill Color").setValue([face.shade, face.shade, face.shade, 1]);
            }
        }
    }

    function addPlate(comp, folder) {
        var options = new ImportOptions(plate);
        options.sequence = samples.length > 1;
        var footage = app.project.importFile(options);
        footage.parentFolder = folder;
        footage.name = "Undistorted plate";
        footage.pixelAspect = 1;
        if (samples.length > 1) {
            footage.mainSource.conformFrameRate = comp.frameRate;
            if (Math.round(footage.duration / comp.frameDuration) !== samples.length) {
                throw new Error(shot.wrongDuration);
            }
        }
        var layer = comp.layers.add(footage);
        layer.startTime = 0;
        layer.inPoint = 0;
        layer.outPoint = comp.duration;
        layer.moveToEnd();
    }

    if (!app.project) {
        app.newProject();
    }
    app.beginUndoGroup("AR:S_Track");
    var folder = null;
    try {
        var rate = shot.fpsN / shot.fpsD;
        folder = app.project.items.addFolder(shot.name + " · AR:S_Track");
        var comp = folder.items.addComp(shot.name, shot.width, shot.height, 1, samples.length / rate, rate);
        comp.duration = samples.length * comp.frameDuration;
        if (shot.unitsPerMeter) comp.comment = "AR:S_Track | 1 m = " + shot.unitsPerMeter + " AE units";
        if (typeof comp.displayStartFrame === "number") {
            comp.displayStartFrame = shot.startFrame;
        } else {
            comp.displayStartTime = shot.startFrame * comp.frameDuration;
        }
        comp.time = 0;
        if (plate) {
            addPlate(comp, folder);
        }
        addMarkers(comp);
        addCubes(comp);
        var firstCamera = null;
        for (var first = 0; first < samples.length;) {
            var end = first + 1;
            while (end < samples.length && (samples[end] === null) === (samples[first] === null)) {
                end++;
            }
            if (samples[first] !== null) {
                var camera = addCamera(comp, first, end);
                if (!firstCamera) firstCamera = camera;
            } else if (comp.markerProperty) {
                var gap = new MarkerValue(shot.gapLabel);
                gap.duration = (end - first) * comp.frameDuration;
                comp.markerProperty.setValueAtTime(first * comp.frameDuration, gap);
            }
            first = end;
        }
        if (firstCamera) firstCamera.selected = true;
        comp.openInViewer();
    } catch (err) {
        if (folder) folder.remove();
        throw err;
    } finally {
        app.endUndoGroup();
    }
})();
