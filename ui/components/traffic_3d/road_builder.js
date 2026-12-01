/**
 * road_builder.js - Generates realistic 3D road network for 4-way signalized intersection.
 * Features:
 * - Asphalt surface with realistic texture and roughness
 * - Center junction box
 * - 4 approaches (North, South, East, West) with 2 inflow and 2 outflow lanes (4 lanes total per road)
 * - Yellow median dividers
 * - Dashed white lane dividers
 * - Solid white stop lines
 * - Pedestrian crosswalks (zebra crossings)
 * - Concrete sidewalks, curbs, and surrounding green terrain
 */

window.RoadBuilder = (function () {
    const ROAD_HALF_W = 14.0; // 4 lanes * 3.5m = 14m total road width
    const ARM_LENGTH = 220.0; // Visual length of each road arm in meters (covers full 200m queue + buffer)
    const LANE_W = 3.5;

    // Materials
    const asphaltMaterial = new THREE.MeshStandardMaterial({
        color: 0x242830,
        roughness: 0.85,
        metalness: 0.1,
    });

    const junctionMaterial = new THREE.MeshStandardMaterial({
        color: 0x1e2229,
        roughness: 0.8,
        metalness: 0.1,
    });

    const curbMaterial = new THREE.MeshStandardMaterial({
        color: 0x94a3b8,
        roughness: 0.6,
    });

    const grassMaterial = new THREE.MeshStandardMaterial({
        color: 0x2d3a2e,
        roughness: 0.95,
        metalness: 0.0,
    });

    const whiteLineMaterial = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        side: THREE.DoubleSide,
    });

    const yellowLineMaterial = new THREE.MeshBasicMaterial({
        color: 0xf59e0b,
        side: THREE.DoubleSide,
    });

    function createRoadMesh() {
        const group = new THREE.Group();
        group.name = "RoadNetwork";

        // 1. Terrain Grass Ground Plane
        const groundGeo = new THREE.PlaneGeometry(600, 600);
        const ground = new THREE.Mesh(groundGeo, grassMaterial);
        ground.rotation.x = -Math.PI / 2;
        ground.position.y = -0.05;
        ground.receiveShadow = true;
        group.add(ground);

        // 2. North-South Road Corridor
        const nsGeo = new THREE.PlaneGeometry(ROAD_HALF_W, ARM_LENGTH * 2);
        const nsRoad = new THREE.Mesh(nsGeo, asphaltMaterial);
        nsRoad.rotation.x = -Math.PI / 2;
        nsRoad.position.y = 0.0;
        nsRoad.receiveShadow = true;
        group.add(nsRoad);

        // 3. East-West Road Corridor
        const ewGeo = new THREE.PlaneGeometry(ARM_LENGTH * 2, ROAD_HALF_W);
        const ewRoad = new THREE.Mesh(ewGeo, asphaltMaterial);
        ewRoad.rotation.x = -Math.PI / 2;
        ewRoad.position.y = 0.0;
        ewRoad.receiveShadow = true;
        group.add(ewRoad);

        // 4. Center Junction Box
        const centerGeo = new THREE.PlaneGeometry(ROAD_HALF_W, ROAD_HALF_W);
        const centerRoad = new THREE.Mesh(centerGeo, junctionMaterial);
        centerRoad.rotation.x = -Math.PI / 2;
        centerRoad.position.y = 0.01;
        centerRoad.receiveShadow = true;
        group.add(centerRoad);

        // 5. Sidewalks / Curbs (4 Corner L-Shapes)
        const cornerOffset = ROAD_HALF_W / 2;
        const cornerSize = (ARM_LENGTH - cornerOffset);
        const curbHeight = 0.22;
        const curbWidth = 3.0;

        // Sidewalk boxes in 4 quadrants
        const quadrants = [
            { x: cornerOffset + cornerSize / 2, z: cornerOffset + cornerSize / 2 },
            { x: -cornerOffset - cornerSize / 2, z: cornerOffset + cornerSize / 2 },
            { x: cornerOffset + cornerSize / 2, z: -cornerOffset - cornerSize / 2 },
            { x: -cornerOffset - cornerSize / 2, z: -cornerOffset - cornerSize / 2 },
        ];

        quadrants.forEach(q => {
            const sidewalkGeo = new THREE.BoxGeometry(cornerSize, curbHeight, cornerSize);
            const sidewalk = new THREE.Mesh(sidewalkGeo, curbMaterial);
            sidewalk.position.set(q.x, curbHeight / 2, q.z);
            sidewalk.receiveShadow = true;
            group.add(sidewalk);
        });

        // 6. Yellow Median Dividers (Solid double line effect)
        addMedianDividers(group);

        // 7. White Lane Dashes
        addLaneDashes(group);

        // 8. Solid Stop Lines
        addStopLines(group);

        // 9. Pedestrian Crosswalks (Zebra crossings)
        addCrosswalks(group);

        return group;
    }

    function addMedianDividers(group) {
        const halfRoad = ROAD_HALF_W / 2;
        const armLen = ARM_LENGTH - halfRoad;
        const lineWidth = 0.25;

        // North median
        createRectLine(group, lineWidth, armLen, 0, (halfRoad + ARM_LENGTH) / 2, yellowLineMaterial, true);
        // South median
        createRectLine(group, lineWidth, armLen, 0, -(halfRoad + ARM_LENGTH) / 2, yellowLineMaterial, true);
        // East median
        createRectLine(group, armLen, lineWidth, (halfRoad + ARM_LENGTH) / 2, 0, yellowLineMaterial, false);
        // West median
        createRectLine(group, armLen, lineWidth, -(halfRoad + ARM_LENGTH) / 2, 0, yellowLineMaterial, false);
    }

    function addLaneDashes(group) {
        const halfRoad = ROAD_HALF_W / 2;
        const dashLen = 3.0;
        const gapLen = 3.0;
        const dashW = 0.18;
        const startD = halfRoad + 4.0;
        const endD = ARM_LENGTH;

        // North dashes: at x = -LANE_W (inflow divider) and x = +LANE_W (outflow divider)
        for (let z = startD; z < endD; z += dashLen + gapLen) {
            createRectLine(group, dashW, dashLen, -LANE_W, z + dashLen / 2, whiteLineMaterial, true);
            createRectLine(group, dashW, dashLen, LANE_W, z + dashLen / 2, whiteLineMaterial, true);

            createRectLine(group, dashW, dashLen, -LANE_W, -z - dashLen / 2, whiteLineMaterial, true);
            createRectLine(group, dashW, dashLen, LANE_W, -z - dashLen / 2, whiteLineMaterial, true);
        }

        // East/West dashes: at z = -LANE_W and z = +LANE_W
        for (let x = startD; x < endD; x += dashLen + gapLen) {
            createRectLine(group, dashLen, dashW, x + dashLen / 2, -LANE_W, whiteLineMaterial, false);
            createRectLine(group, dashLen, dashW, x + dashLen / 2, LANE_W, whiteLineMaterial, false);

            createRectLine(group, dashLen, dashW, -x - dashLen / 2, -LANE_W, whiteLineMaterial, false);
            createRectLine(group, dashLen, dashW, -x - dashLen / 2, LANE_W, whiteLineMaterial, false);
        }
    }

    function addStopLines(group) {
        const halfRoad = ROAD_HALF_W / 2;
        const stopWidth = halfRoad; // Covers the 2 inflow lanes
        const stopThick = 0.6;
        const stopOffset = 11.00; // Positioned before zebra cross (rentang [10.70, 11.30]m)

        // North inflow: lanes at x < 0, z = +stopOffset
        createRectLine(group, stopWidth, stopThick, -halfRoad / 2, stopOffset, whiteLineMaterial, false);
        // South inflow: lanes at x > 0, z = -stopOffset
        createRectLine(group, stopWidth, stopThick, halfRoad / 2, -stopOffset, whiteLineMaterial, false);
        // East inflow: lanes at z > 0, x = +stopOffset
        createRectLine(group, stopThick, stopWidth, stopOffset, halfRoad / 2, whiteLineMaterial, false);
        // West inflow: lanes at z < 0, x = -stopOffset
        createRectLine(group, stopThick, stopWidth, -stopOffset, -halfRoad / 2, whiteLineMaterial, false);
    }

    function addCrosswalks(group) {
        const halfRoad = ROAD_HALF_W / 2;
        const stripeW = 0.5;
        const stripeL = 2.8; // Zebra stripe length 2.80m (rentang [7.40, 10.20]m)
        const stripeGap = 0.45;
        const dist = 8.80; // Zebra cross center at 8.80m (between junction box 7.0m and stop line 11.0m)

        // North crosswalk stripes
        for (let x = -halfRoad + 0.5; x <= halfRoad - 0.5; x += stripeW + stripeGap) {
            createRectLine(group, stripeW, stripeL, x, dist, whiteLineMaterial, true);
            createRectLine(group, stripeW, stripeL, x, -dist, whiteLineMaterial, true);
        }

        // East/West crosswalk stripes
        for (let z = -halfRoad + 0.5; z <= halfRoad - 0.5; z += stripeW + stripeGap) {
            createRectLine(group, stripeL, stripeW, dist, z, whiteLineMaterial, false);
            createRectLine(group, stripeL, stripeW, -dist, z, whiteLineMaterial, false);
        }
    }

    function createRectLine(group, width, length, posX, posZ, material, isZAligned) {
        const geo = new THREE.PlaneGeometry(width, length);
        const mesh = new THREE.Mesh(geo, material);
        mesh.rotation.x = -Math.PI / 2;
        mesh.position.set(posX, 0.02, posZ);
        group.add(mesh);
    }

    return {
        createRoadMesh: createRoadMesh,
        ROAD_HALF_W: ROAD_HALF_W,
        LANE_W: LANE_W,
    };
})();
