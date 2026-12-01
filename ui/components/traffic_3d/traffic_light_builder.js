/**
 * traffic_light_builder.js - Generates realistic 3D traffic light gantries and signals.
 * Features:
 * - Vertical structural steel pole with concrete base
 * - Overhead cantilever mast arm extending over traffic lanes
 * - 3-aspect signal housing with protective sun visors / hoods
 * - High-intensity emissive lenses for Red, Yellow, Green aspects
 * - Dynamic state updates (red/yellow/green activation)
 */

window.TrafficLightBuilder = (function () {
    const POLE_HEIGHT = 5.6;
    const ARM_LENGTH = 4.8;
    const HOUSING_W = 0.5;
    const HOUSING_H = 1.35;
    const HOUSING_D = 0.35;
    const LENS_RADIUS = 0.16;

    // Materials
    const poleMaterial = new THREE.MeshStandardMaterial({
        color: 0x334155, // Slate steel
        roughness: 0.4,
        metalness: 0.7,
    });

    const housingMaterial = new THREE.MeshStandardMaterial({
        color: 0x0f172a, // Matte black housing
        roughness: 0.8,
        metalness: 0.2,
    });

    const visorMaterial = new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        roughness: 0.8,
    });

    // Lens Materials - Dim (Inactive)
    const redDimMat = new THREE.MeshStandardMaterial({ color: 0x330000, roughness: 0.3 });
    const yellowDimMat = new THREE.MeshStandardMaterial({ color: 0x332200, roughness: 0.3 });
    const greenDimMat = new THREE.MeshStandardMaterial({ color: 0x002200, roughness: 0.3 });

    // Lens Materials - Illuminated (Active)
    const redLitMat = new THREE.MeshBasicMaterial({ color: 0xef4444 });
    const yellowLitMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
    const greenLitMat = new THREE.MeshBasicMaterial({ color: 0x22c55e });

    function createTrafficLightGantry(approachName, posX, posZ, rotY, initialState) {
        const gantry = new THREE.Group();
        gantry.name = `TrafficLight_${approachName}`;
        gantry.position.set(posX, 0, posZ);
        gantry.rotation.y = rotY;

        // 1. Concrete Foundation Base
        const baseGeo = new THREE.CylinderGeometry(0.35, 0.4, 0.4, 16);
        const baseMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.8 });
        const base = new THREE.Mesh(baseGeo, baseMat);
        base.position.y = 0.2;
        gantry.add(base);

        // 2. Vertical Pole
        const poleGeo = new THREE.CylinderGeometry(0.12, 0.16, POLE_HEIGHT, 16);
        const pole = new THREE.Mesh(poleGeo, poleMaterial);
        pole.position.y = POLE_HEIGHT / 2;
        pole.castShadow = true;
        gantry.add(pole);

        // 3. Cantilever Overhead Mast Arm (Extends in +X local coordinate)
        const armGeo = new THREE.CylinderGeometry(0.08, 0.1, ARM_LENGTH, 12);
        const mastArm = new THREE.Mesh(armGeo, poleMaterial);
        mastArm.rotation.z = -Math.PI / 2;
        mastArm.position.set(ARM_LENGTH / 2, POLE_HEIGHT - 0.2, 0);
        gantry.add(mastArm);

        // 4. Signal Head Housing (Hangs above lane)
        const headGroup = new THREE.Group();
        headGroup.position.set(ARM_LENGTH * 0.75, POLE_HEIGHT - 0.9, 0);

        const housingGeo = new THREE.BoxGeometry(HOUSING_W, HOUSING_H, HOUSING_D);
        const housing = new THREE.Mesh(housingGeo, housingMaterial);
        housing.castShadow = true;
        headGroup.add(housing);

        // 5. Signal Lenses (Red on top, Yellow in middle, Green at bottom)
        const lensGeo = new THREE.CylinderGeometry(LENS_RADIUS, LENS_RADIUS, 0.08, 16);
        lensGeo.rotateX(Math.PI / 2);

        // Red Lens (Y = +0.38)
        const redLens = new THREE.Mesh(lensGeo, redDimMat);
        redLens.position.set(0, 0.38, HOUSING_D / 2 + 0.02);
        redLens.name = "Lens_Red";
        headGroup.add(redLens);

        // Yellow Lens (Y = 0)
        const yellowLens = new THREE.Mesh(lensGeo, yellowDimMat);
        yellowLens.position.set(0, 0, HOUSING_D / 2 + 0.02);
        yellowLens.name = "Lens_Yellow";
        headGroup.add(yellowLens);

        // Green Lens (Y = -0.38)
        const greenLens = new THREE.Mesh(lensGeo, greenDimMat);
        greenLens.position.set(0, -0.38, HOUSING_D / 2 + 0.02);
        greenLens.name = "Lens_Green";
        headGroup.add(greenLens);

        // 6. Visors / Hoods over lenses
        [-0.38, 0, 0.38].forEach(yPos => {
            const visorGeo = new THREE.CylinderGeometry(LENS_RADIUS * 1.15, LENS_RADIUS * 1.15, 0.18, 16, 1, true, Math.PI, Math.PI);
            visorGeo.rotateZ(Math.PI / 2);
            const visor = new THREE.Mesh(visorGeo, visorMaterial);
            visor.position.set(0, yPos + 0.08, HOUSING_D / 2 + 0.08);
            headGroup.add(visor);
        });

        gantry.add(headGroup);
        gantry.userData = {
            redLens: redLens,
            yellowLens: yellowLens,
            greenLens: greenLens,
            currentState: "red",
        };

        // Apply initial state
        setTrafficLightState(gantry, initialState || "red");

        return gantry;
    }

    function setTrafficLightState(gantry, state) {
        if (!gantry || !gantry.userData) return;
        const u = gantry.userData;
        u.currentState = state;

        if (state === "green") {
            u.redLens.material = redDimMat;
            u.yellowLens.material = yellowDimMat;
            u.greenLens.material = greenLitMat;
        } else if (state === "yellow") {
            u.redLens.material = redDimMat;
            u.yellowLens.material = yellowLitMat;
            u.greenLens.material = greenDimMat;
        } else { // red
            u.redLens.material = redLitMat;
            u.yellowLens.material = yellowDimMat;
            u.greenLens.material = greenDimMat;
        }
    }

    return {
        createTrafficLightGantry: createTrafficLightGantry,
        setTrafficLightState: setTrafficLightState,
    };
})();
