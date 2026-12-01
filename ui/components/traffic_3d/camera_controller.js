/**
 * camera_controller.js - Camera configuration, 360-degree OrbitControls, and viewpoint presets.
 * Features:
 * - 360-degree orbit rotation around intersection
 * - Smooth damping and responsive zoom / pan
 * - Safe camera limits (prevent subterranean viewing or losing intersection)
 * - View presets (Isometric, Top-Down, Approach Perspectives)
 * - Animated camera reset mechanism
 */

window.CameraController = (function () {
    const DEFAULT_ISOMETRIC = {
        pos: { x: 55, y: 65, z: 55 },
        target: { x: 0, y: 0, z: 0 },
    };

    const PRESETS = {
        isometric: { pos: { x: 55, y: 65, z: 55 }, target: { x: 0, y: 0, z: 0 } },
        topDown: { pos: { x: 0, y: 110, z: 0.1 }, target: { x: 0, y: 0, z: 0 } },
        north: { pos: { x: 0, y: 22, z: 68 }, target: { x: 0, y: 2, z: 12 } },
        south: { pos: { x: 0, y: 22, z: -68 }, target: { x: 0, y: 2, z: -12 } },
        east: { pos: { x: 68, y: 22, z: 0 }, target: { x: 12, y: 2, z: 0 } },
        west: { pos: { x: -68, y: 22, z: 0 }, target: { x: -12, y: 2, z: 0 } },
    };

    function initCamera(camera, renderer) {
        camera.position.set(DEFAULT_ISOMETRIC.pos.x, DEFAULT_ISOMETRIC.pos.y, DEFAULT_ISOMETRIC.pos.z);
        camera.lookAt(DEFAULT_ISOMETRIC.target.x, DEFAULT_ISOMETRIC.target.y, DEFAULT_ISOMETRIC.target.z);

        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
        controls.screenSpacePanning = true;

        // View bounds
        controls.minDistance = 15.0;
        controls.maxDistance = 350.0;
        controls.maxPolarAngle = Math.PI / 2 - 0.05; // Prevent flipping below ground
        controls.minPolarAngle = 0.05;

        controls.target.set(DEFAULT_ISOMETRIC.target.x, DEFAULT_ISOMETRIC.target.y, DEFAULT_ISOMETRIC.target.z);
        controls.update();

        return controls;
    }

    function setPreset(camera, controls, presetName) {
        const p = PRESETS[presetName] || PRESETS.isometric;
        camera.position.set(p.pos.x, p.pos.y, p.pos.z);
        controls.target.set(p.target.x, p.target.y, p.target.z);
        controls.update();
    }

    function resetCamera(camera, controls) {
        setPreset(camera, controls, "isometric");
    }

    return {
        initCamera: initCamera,
        setPreset: setPreset,
        resetCamera: resetCamera,
        DEFAULT_ISOMETRIC: DEFAULT_ISOMETRIC,
    };
})();
