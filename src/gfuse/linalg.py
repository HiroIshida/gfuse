"""FP32 DAG expressions. Quaternions are (x, y, z, w); rotations assume unit quaternions.

Matrices contain rows and act on column vectors. quaternion_mul(a, b) applies b first.
"""

from gfuse import Dag, Value

Vector3 = tuple[Value, Value, Value]
Quaternion = tuple[Value, Value, Value, Value]
Matrix3 = tuple[Vector3, Vector3, Vector3]


def cross(dag: Dag, a: Vector3, b: Vector3) -> Vector3:
    values = [
        dag.sub(dag.mul(a[j], b[k]), dag.mul(a[k], b[j])) for j, k in ((1, 2), (2, 0), (0, 1))
    ]
    return values[0], values[1], values[2]


def quaternion_mul(dag: Dag, a: Quaternion, b: Quaternion) -> Quaternion:
    product = cross(dag, (a[0], a[1], a[2]), (b[0], b[1], b[2]))
    xyz = [dag.add(dag.add(dag.mul(a[3], b[i]), dag.mul(b[3], a[i])), product[i]) for i in range(3)]
    dot = dag.add(dag.add(dag.mul(a[0], b[0]), dag.mul(a[1], b[1])), dag.mul(a[2], b[2]))
    return xyz[0], xyz[1], xyz[2], dag.sub(dag.mul(a[3], b[3]), dot)


def quaternion_rotate(dag: Dag, q: Quaternion, v: Vector3) -> Vector3:
    imaginary = (q[0], q[1], q[2])
    product = cross(dag, imaginary, v)
    two = dag.constant(2)
    twice = (dag.mul(two, product[0]), dag.mul(two, product[1]), dag.mul(two, product[2]))
    correction = cross(dag, imaginary, twice)
    result = [dag.add(dag.add(v[i], dag.mul(q[3], twice[i])), correction[i]) for i in range(3)]
    return result[0], result[1], result[2]


def quaternion_matrix(dag: Dag, q: Quaternion) -> Matrix3:
    one, two = dag.constant(1), dag.constant(2)
    xx, yy, zz, xy, xz, yz, wx, wy, wz = [
        dag.mul(two, dag.mul(q[a], q[b]))
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 0), (3, 1), (3, 2))
    ]
    return (
        (dag.sub(one, dag.add(yy, zz)), dag.sub(xy, wz), dag.add(xz, wy)),
        (dag.add(xy, wz), dag.sub(one, dag.add(xx, zz)), dag.sub(yz, wx)),
        (dag.sub(xz, wy), dag.add(yz, wx), dag.sub(one, dag.add(xx, yy))),
    )


def matvec(dag: Dag, matrix: Matrix3, v: Vector3) -> Vector3:
    result = [
        dag.add(dag.add(dag.mul(row[0], v[0]), dag.mul(row[1], v[1])), dag.mul(row[2], v[2]))
        for row in matrix
    ]
    return result[0], result[1], result[2]
