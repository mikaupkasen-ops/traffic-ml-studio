/**
 * scene.js - Main 3D scene coordinator for Traffic ML Studio.
 * Integrates:
 * - WebGLRenderer with shadows and tone mapping
 * - Realistic environmental sunlight and ambient lighting
 * - Road network assembly
 * - 4-approach traffic light gantries
 * - Vehicle pool rendering and coordinate mapping
 * - Render loop and responsive resize handling
 */

window.Traffic3DScene = (function () {
    let scene, camera, renderer, controls;
    let trafficLights = {};
    let vehicleGroup;
    let isInitialized = false;

    function init(containerElement, initialData) {
        if (!containerElement) return;

        const width = containerElement.clientWidth || 800;
        const height = containerElement.clientHeight || 520;

        // 1. Scene
        scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0f172a); // Slate-900 sky / dark studio background
        scene.fog = new THREE.FogExp2(0x0f172a, 0.005);

        // 2. Camera
        camera = new THREE.PerspectiveCamera(45, width / height, 0.5, 600);

        // 3. Renderer
        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
        renderer.setSize(width, height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.05;
        containerElement.appendChild(renderer.domElement);

        // 4. Camera Controller
        controls = window.CameraController.initCamera(camera, renderer);

        // 5. Environmental Lighting
        setupLighting();

        // 6. Road Network
        const roadMesh = window.RoadBuilder.createRoadMesh();
        scene.add(roadMesh);

        // 7. Traffic Light Gantries (4 approaches)
        setupTrafficLights();

        // 8. Vehicle Group
        vehicleGroup = new THREE.Group();
        vehicleGroup.name = "VehiclePool";
        scene.add(vehicleGroup);

        // 9. Initial Data Render
        if (initialData) {
            updateFrame(initialData);
        }

        // 10. Window Resize Listener
        window.addEventListener("resize", onWindowResize);

        // 11. Start Animation Loop
        isInitialized = true;
        animate();

        return {
            scene: scene,
            camera: camera,
            controls: controls,
            updateFrame: updateFrame,
            resetCamera: () => window.CameraController.resetCamera(camera, controls),
            setPreset: (preset) => window.CameraController.setPreset(camera, controls, preset),
        };
    }

    function setupLighting() {
        // Soft ambient light
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
        scene.add(ambientLight);

        // Hemisphere light (Sky tone vs Ground bounce tone)
        const hemiLight = new THREE.HemisphereLight(0x93c5fd, 0x1e293b, 0.4);
        hemiLight.position.set(0, 50, 0);
        scene.add(hemiLight);

        // Directional Sunlight with Shadows
        const dirLight = new THREE.DirectionalLight(0xfffbeb, 1.2);
        dirLight.position.set(60, 90, 50);
        dirLight.castShadow = true;
        dirLight.shadow.mapSize.width = 2048;
        dirLight.shadow.mapSize.height = 2048;
        dirLight.shadow.camera.near = 10;
        dirLight.shadow.camera.far = 250;
        dirLight.shadow.camera.left = -90;
        dirLight.shadow.camera.right = 90;
        dirLight.shadow.camera.top = 90;
        dirLight.shadow.camera.bottom = -90;
        dirLight.shadow.bias = -0.0005;
        scene.add(dirLight);
    }

    function setupTrafficLights() {
        const halfRoad = window.RoadBuilder.ROAD_HALF_W / 2; // 7.0m
        const gantryOffset = halfRoad + 1.2;

        // North approach (inflow at X < 0, Z > 0, moving towards -Z): Gantry placed at curb
        trafficLights.northbound = window.TrafficLightBuilder.createTrafficLightGantry(
            "Northbound",
            -gantryOffset - 1.2,
            gantryOffset + 1.5,
            0, // Mast arm points +X across the inflow lanes
            "green"
        );
        scene.add(trafficLights.northbound);

        // South approach (inflow at X > 0, Z < 0, moving towards +Z):
        trafficLights.southbound = window.TrafficLightBuilder.createTrafficLightGantry(
            "Southbound",
            gantryOffset + 1.2,
            -gantryOffset - 1.5,
            Math.PI, // Mast arm points -X across inflow lanes
            "green"
        );
        scene.add(trafficLights.southbound);

        // East approach (inflow at Z < 0, X > 0, moving towards -X):
        trafficLights.eastbound = window.TrafficLightBuilder.createTrafficLightGantry(
            "Eastbound",
            gantryOffset + 1.5,
            gantryOffset + 1.2,
            -Math.PI / 2, // Mast arm points across Eastbound inflow
            "red"
        );
        scene.add(trafficLights.eastbound);

        // West approach (inflow at Z > 0, X < 0, moving towards +X):
        trafficLights.westbound = window.TrafficLightBuilder.createTrafficLightGantry(
            "Westbound",
            -gantryOffset - 1.5,
            -gantryOffset - 1.2,
            Math.PI / 2, // Mast arm points across Westbound inflow
            "red"
        );
        scene.add(trafficLights.westbound);
    }

    const VISUAL_STOPLINE_OFFSET = 7.50; // Calibrated visual offset in meters (lead bumper stops 0.25m before 11.00m stopline)

    /**
     * computeCalibratedRenderPosition(simX, simZ, heading, maxOffset)
     * Calculates calibrated 3D world position for vehicles approaching the intersection.
     * Shifts vehicle backwards along -forwardVector while preserving raw simulation data.
     * Smoothly transitions to 0 offset across the intersection box to prevent position jumps.
     *
     * @param {number} simX - Original simulation X coordinate (East-West)
     * @param {number} simZ - Original simulation Z coordinate (South-North)
     * @param {number} heading - Heading angle in degrees (0=N, 90=E, 180=S, 270=W)
     * @param {number} [maxOffset=4.0] - Maximum longitudinal offset in meters
     * @returns {{ posX: number, posZ: number, forwardX: number, forwardZ: number, distToCenter: number, weight: number, effectiveOffset: number }}
     */
    function computeCalibratedRenderPosition(simX, simZ, heading, maxOffset = VISUAL_STOPLINE_OFFSET) {
        const rad = (heading * Math.PI) / 180.0;
        const forwardX = Math.sin(rad);
        const forwardZ = Math.cos(rad);

        // Distance along travel axis towards intersection center (0,0):
        // Positive on inflow approach, zero at center, negative on outflow
        const distToCenter = -(simX * forwardX + simZ * forwardZ);

        // Transition boundaries:
        // distToCenter >= 5.0m: Full offset on inflow approach (lead stopped vehicles at ~6.30m)
        // distToCenter <= -7.0m: Zero offset after vehicle exits the 14x14m intersection box
        // Between -7.0m and 5.0m: Smooth Hermite (smoothstep) transition across intersection
        const dFull = 5.0;
        const dZero = -7.0;

        let weight = 0.0;
        if (distToCenter >= dFull) {
            weight = 1.0;
        } else if (distToCenter <= dZero) {
            weight = 0.0;
        } else {
            const t = (distToCenter - dZero) / (dFull - dZero);
            weight = t * t * (3.0 - 2.0 * t);
        }

        const effectiveOffset = maxOffset * weight;

        return {
            posX: simX - forwardX * effectiveOffset,
            posZ: simZ - forwardZ * effectiveOffset,
            forwardX: forwardX,
            forwardZ: forwardZ,
            distToCenter: distToCenter,
            weight: weight,
            effectiveOffset: effectiveOffset,
        };
    }

    function updateFrame(frameData) {
        if (!frameData) return;

        // 1. Update Traffic Lights
        if (frameData.tl_state) {
            const tl = frameData.tl_state;
            if (trafficLights.northbound && tl.northbound) {
                window.TrafficLightBuilder.setTrafficLightState(trafficLights.northbound, tl.northbound);
            }
            if (trafficLights.southbound && tl.southbound) {
                window.TrafficLightBuilder.setTrafficLightState(trafficLights.southbound, tl.southbound);
            }
            if (trafficLights.eastbound && tl.eastbound) {
                window.TrafficLightBuilder.setTrafficLightState(trafficLights.eastbound, tl.eastbound);
            }
            if (trafficLights.westbound && tl.westbound) {
                window.TrafficLightBuilder.setTrafficLightState(trafficLights.westbound, tl.westbound);
            }
        }

        // 2. Update Vehicles
        // Clear previous vehicle meshes
        while (vehicleGroup.children.length > 0) {
            const obj = vehicleGroup.children[0];
            vehicleGroup.remove(obj);
        }

        const vehicles = frameData.vehicles || [];
        vehicles.forEach(v => {
            const car = window.VehicleBuilder.createCarMesh(v.id, null, v.is_stopped);

            // Calibrated Coordinate Mapping:
            // Apply visual calibration without mutating the original simulation object v
            const calibrated = computeCalibratedRenderPosition(v.x, v.y, v.heading, VISUAL_STOPLINE_OFFSET);
            const rotY = (v.heading * Math.PI) / 180.0;

            car.position.set(calibrated.posX, 0, calibrated.posZ);
            car.rotation.y = rotY;

            // Preserve original simulation metadata on mesh for validation and inspection
            car.userData = {
                id: v.id,
                approach: v.approach,
                rawX: v.x,
                rawY: v.y,
                heading: v.heading,
                speed: v.speed,
                is_stopped: v.is_stopped,
                renderX: calibrated.posX,
                renderZ: calibrated.posZ,
                effectiveOffset: calibrated.effectiveOffset,
            };

            vehicleGroup.add(car);
        });
    }

    function onWindowResize() {
        if (!renderer || !camera) return;
        const container = renderer.domElement.parentElement;
        if (!container) return;

        const w = container.clientWidth || 800;
        const h = container.clientHeight || 520;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
    }

    function animate() {
        requestAnimationFrame(animate);
        if (controls) controls.update();
        if (renderer && scene && camera) {
            renderer.render(scene, camera);
        }
    }

    return {
        init: init,
        updateFrame: updateFrame,
        computeCalibratedRenderPosition: computeCalibratedRenderPosition,
        VISUAL_STOPLINE_OFFSET: VISUAL_STOPLINE_OFFSET,
    };
})();
