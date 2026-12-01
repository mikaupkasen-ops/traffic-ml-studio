/**
 * vehicle_builder.js - Reusable 3D vehicle models for traffic simulation.
 * Features:
 * - Proportional realistic sedan / SUV proportions (L=4.5m, W=1.9m, H=1.45m)
 * - Chassis / aerodynamic lower body
 * - Cabin with curved roof and tinted glass windshield / windows
 * - 4 detailed wheels (rubber tires with silver hubcaps)
 * - Front headlights (warm white emissive) and rear taillights (red emissive)
 * - Status styling (moving = regular lights, stopped = illuminated brake lights)
 * - Color palette diversification (Navy, Crimson, Emerald, Amber, Silver, Charcoal)
 */

window.VehicleBuilder = (function () {
    const CAR_LENGTH = 4.5;
    const CAR_WIDTH = 1.9;
    const CAR_HEIGHT = 1.45;

    // Palette of realistic car body colors
    const COLOR_PALETTE = [
        0x1d4ed8, // Modern Blue
        0xdc2626, // Crimson Red
        0x059669, // Forest Emerald
        0xd97706, // Amber Gold
        0x475569, // Slate Metallic
        0x0f172a, // Obsidian Black
        0xe2e8f0, // Pearl White
        0x7c3aed, // Royal Violet
    ];

    // Shared Geometries for memory efficiency
    const chassisGeo = new THREE.BoxGeometry(CAR_WIDTH, 0.6, CAR_LENGTH);
    const cabinGeo = new THREE.BoxGeometry(CAR_WIDTH * 0.82, 0.55, CAR_LENGTH * 0.52);
    const windowFrontGeo = new THREE.PlaneGeometry(CAR_WIDTH * 0.78, 0.5);
    const windowRearGeo = new THREE.PlaneGeometry(CAR_WIDTH * 0.78, 0.45);
    const windowSideGeo = new THREE.PlaneGeometry(CAR_LENGTH * 0.48, 0.4);
    const wheelGeo = new THREE.CylinderGeometry(0.35, 0.35, 0.3, 16);
    const rimGeo = new THREE.CylinderGeometry(0.2, 0.2, 0.31, 8);
    const headlightGeo = new THREE.BoxGeometry(0.35, 0.18, 0.1);
    const taillightGeo = new THREE.BoxGeometry(0.35, 0.15, 0.1);

    // Shared Materials
    const glassMaterial = new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        roughness: 0.1,
        metalness: 0.9,
        transparent: true,
        opacity: 0.85,
    });

    const tireMaterial = new THREE.MeshStandardMaterial({
        color: 0x111827,
        roughness: 0.9,
    });

    const rimMaterial = new THREE.MeshStandardMaterial({
        color: 0xcbd5e1,
        metalness: 0.8,
        roughness: 0.2,
    });

    const headlightActiveMat = new THREE.MeshBasicMaterial({
        color: 0xfef08a,
    });

    const taillightBrakeMat = new THREE.MeshBasicMaterial({
        color: 0xef4444,
    });

    const taillightNormalMat = new THREE.MeshStandardMaterial({
        color: 0x7f1d1d,
        roughness: 0.5,
    });

    function getDeterministicColor(id) {
        let hash = 0;
        const str = String(id);
        for (let i = 0; i < str.length; i++) {
            hash = str.charCodeAt(i) + ((hash << 5) - hash);
        }
        const index = Math.abs(hash) % COLOR_PALETTE.length;
        return COLOR_PALETTE[index];
    }

    function createCarMesh(id, colorHex, isStopped) {
        const car = new THREE.Group();
        car.name = `Car_${id}`;

        const bodyColor = colorHex || getDeterministicColor(id);
        const bodyMat = new THREE.MeshStandardMaterial({
            color: bodyColor,
            metalness: 0.6,
            roughness: 0.3,
        });

        // 1. Lower Chassis
        const chassis = new THREE.Mesh(chassisGeo, bodyMat);
        chassis.position.y = 0.55;
        chassis.castShadow = true;
        chassis.receiveShadow = true;
        car.add(chassis);

        // 2. Cabin Roof
        const cabin = new THREE.Mesh(cabinGeo, bodyMat);
        cabin.position.set(0, 1.08, -0.15);
        cabin.castShadow = true;
        car.add(cabin);

        // 3. Windshield (Front Window - angled)
        const frontWindshield = new THREE.Mesh(windowFrontGeo, glassMaterial);
        frontWindshield.position.set(0, 1.05, CAR_LENGTH * 0.26 * 0.52 + 0.1);
        frontWindshield.rotation.x = -Math.PI / 4.5;
        car.add(frontWindshield);

        // 4. Rear Window (angled)
        const rearWindshield = new THREE.Mesh(windowRearGeo, glassMaterial);
        rearWindshield.position.set(0, 1.05, -(CAR_LENGTH * 0.52 * 0.5) - 0.25);
        rearWindshield.rotation.x = Math.PI / 4.0;
        car.add(rearWindshield);

        // 5. Side Windows
        const leftWindow = new THREE.Mesh(windowSideGeo, glassMaterial);
        leftWindow.position.set(-CAR_WIDTH * 0.415, 1.08, -0.15);
        leftWindow.rotation.y = -Math.PI / 2;
        car.add(leftWindow);

        const rightWindow = new THREE.Mesh(windowSideGeo, glassMaterial);
        rightWindow.position.set(CAR_WIDTH * 0.415, 1.08, -0.15);
        rightWindow.rotation.y = Math.PI / 2;
        car.add(rightWindow);

        // 6. Wheels (4x)
        const wheelPositions = [
            { x: -CAR_WIDTH * 0.48, y: 0.35, z: CAR_LENGTH * 0.3 },   // Front Left
            { x: CAR_WIDTH * 0.48, y: 0.35, z: CAR_LENGTH * 0.3 },    // Front Right
            { x: -CAR_WIDTH * 0.48, y: 0.35, z: -CAR_LENGTH * 0.3 },  // Rear Left
            { x: CAR_WIDTH * 0.48, y: 0.35, z: -CAR_LENGTH * 0.3 },   // Rear Right
        ];

        wheelPositions.forEach(wp => {
            const wheel = new THREE.Mesh(wheelGeo, tireMaterial);
            wheel.rotation.z = Math.PI / 2;
            wheel.position.set(wp.x, wp.y, wp.z);
            wheel.castShadow = true;

            const rim = new THREE.Mesh(rimGeo, rimMaterial);
            wheel.add(rim);

            car.add(wheel);
        });

        // 7. Headlights (Front at +Z)
        const hlLeft = new THREE.Mesh(headlightGeo, headlightActiveMat);
        hlLeft.position.set(-CAR_WIDTH * 0.35, 0.65, CAR_LENGTH * 0.5 + 0.02);
        car.add(hlLeft);

        const hlRight = new THREE.Mesh(headlightGeo, headlightActiveMat);
        hlRight.position.set(CAR_WIDTH * 0.35, 0.65, CAR_LENGTH * 0.5 + 0.02);
        car.add(hlRight);

        // 8. Taillights (Rear at -Z)
        const tlMat = isStopped ? taillightBrakeMat : taillightNormalMat;
        const tlLeft = new THREE.Mesh(taillightGeo, tlMat);
        tlLeft.position.set(-CAR_WIDTH * 0.35, 0.65, -CAR_LENGTH * 0.5 - 0.02);
        tlLeft.name = "TaillightLeft";
        car.add(tlLeft);

        const tlRight = new THREE.Mesh(taillightGeo, tlMat);
        tlRight.position.set(CAR_WIDTH * 0.35, 0.65, -CAR_LENGTH * 0.5 - 0.02);
        tlRight.name = "TaillightRight";
        car.add(tlRight);

        // Subtle stopped status indicator marker if in queue
        if (isStopped) {
            const stopIndicatorGeo = new THREE.RingGeometry(0.3, 0.45, 16);
            const stopIndicatorMat = new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide });
            const stopRing = new THREE.Mesh(stopIndicatorGeo, stopIndicatorMat);
            stopRing.rotation.x = -Math.PI / 2;
            stopRing.position.set(0, 2.2, 0);
            stopRing.name = "StopRing";
            car.add(stopRing);
        }

        return car;
    }

    return {
        createCarMesh: createCarMesh,
        getDeterministicColor: getDeterministicColor,
    };
})();
