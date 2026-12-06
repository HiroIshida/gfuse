"""Panda link1/link5: five-joint FK and 4 x 12 sphere tests, expressed directly in gfuse.

Inputs are cos(q1/2), sin(q1/2), ..., cos(q5/2), sin(q5/2).
Panda parameters come from KavrakiLab/vamp v0.6.4 (Apache-2.0).
"""

import math

import gfuse
from gfuse import linalg

Point = tuple[float, float, float]
Rotation = tuple[float, float, float, float]
Sphere = tuple[float, float, float, float]

H = math.sqrt(0.5)
ORIGINS: tuple[tuple[Point, Rotation], ...] = (
    ((0, 0, 0.333), (0, 0, 0, 1)),
    ((0, 0, 0), (-H, 0, 0, H)),
    ((0, -0.316, 0), (H, 0, 0, H)),
    ((0.0825, 0, 0), (H, 0, 0, H)),
    ((-0.0825, 0.384, 0), (-H, 0, 0, H)),
)
SPHERES_A: tuple[Sphere, ...] = (
    (0, -0.08, 0, 0.06),
    (0, -0.03, 0, 0.06),
    (0, 0, -0.12, 0.06),
    (0, 0, -0.17, 0.06),
)
SPHERES_B: tuple[Sphere, ...] = (
    (0, 0.055, 0, 0.06),
    (0, 0.075, 0, 0.06),
    (0, 0, -0.22, 0.06),
    (0, 0.05, -0.18, 0.05),
    (0.01, 0.08, -0.14, 0.025),
    (0.01, 0.085, -0.11, 0.025),
    (0.01, 0.09, -0.08, 0.025),
    (0.01, 0.095, -0.05, 0.025),
    (-0.01, 0.08, -0.14, 0.025),
    (-0.01, 0.085, -0.11, 0.025),
    (-0.01, 0.09, -0.08, 0.025),
    (-0.01, 0.095, -0.05, 0.025),
)


def compile_leaf() -> gfuse.Program:
    dag = gfuse.Dag()
    angles = [(dag.input(), dag.input()) for _ in ORIGINS]
    zero, one = dag.constant(0), dag.constant(1)
    position = (zero, zero, zero)
    rotation = (zero, zero, zero, one)
    poses = []
    for (offset, orientation), (cosine, sine) in zip(ORIGINS, angles):
        shifted = linalg.quaternion_rotate(dag, rotation, point(dag, offset))
        position = tuple3([dag.add(position[i], shifted[i]) for i in range(3)])
        qx, qy, qz, qw = [dag.constant(value) for value in orientation]
        rotation = linalg.quaternion_mul(dag, rotation, (qx, qy, qz, qw))
        rotation = linalg.quaternion_mul(dag, rotation, (zero, zero, sine, cosine))
        poses.append((position, rotation))

    groups = []
    for (translation, q), spheres in ((poses[0], SPHERES_A), (poses[4], SPHERES_B)):
        matrix = linalg.quaternion_matrix(dag, q)
        centers = []
        for x, y, z, radius in spheres:
            rotated = linalg.matvec(dag, matrix, point(dag, (x, y, z)))
            center = tuple3([dag.add(translation[i], rotated[i]) for i in range(3)])
            centers.append((center, dag.constant(radius)))
        groups.append(centers)

    conditions = []
    for a, ra in groups[0]:
        hits = []
        for b, rb in groups[1]:
            dx, dy, dz = [dag.sub(b[i], a[i]) for i in range(3)]
            squared_distance = dag.add(dag.add(dag.mul(dx, dx), dag.mul(dy, dy)), dag.mul(dz, dz))
            combined_radius = dag.add(ra, rb)
            hits.append(dag.less_equal(squared_distance, dag.mul(combined_radius, combined_radius)))
        hit = hits[0]
        for other in hits[1:]:
            hit = dag.logical_or(hit, other)
        conditions.append(hit)
    return gfuse.compile_any(dag, conditions)


def point(dag: gfuse.Dag, value: Point) -> linalg.Vector3:
    return dag.constant(value[0]), dag.constant(value[1]), dag.constant(value[2])


def tuple3(values: list[gfuse.Value]) -> linalg.Vector3:
    return values[0], values[1], values[2]
