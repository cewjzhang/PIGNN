from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class StructureData:
    name: str
    task: str
    coords: np.ndarray
    raw_coords: np.ndarray
    edges: np.ndarray
    member_types: np.ndarray
    C: np.ndarray
    L0: np.ndarray
    L_star: float
    F_star: float

    N0: Optional[np.ndarray] = None
    EA: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    frame_nodes: Optional[Tuple[int, int, int]] = None


def build_connectivity_matrix(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    b = len(edges)
    C = np.zeros((b, n_nodes), dtype=np.float64)
    for k, (u, v) in enumerate(edges):
        i, j = (u, v) if u < v else (v, u)
        C[k, i] = 1.0
        C[k, j] = -1.0
    return C


def canonicalize_edges(edges: List[Tuple[int, int]], sort_endpoints: bool = True) -> np.ndarray:
    if sort_endpoints:
        arr = np.array([(min(u, v), max(u, v)) for u, v in edges], dtype=np.int64)
    else:
        arr = np.array(edges, dtype=np.int64)
    return arr


def build_force_finding_grid(
    grid_size: int = 3,
    irregular: bool = False,
    member_order: str = "struts_cables_grouped",
    sort_endpoints: bool = True,
) -> StructureData:
    N = grid_size
    coords_list: List[Tuple[float, float, float]] = []
    node_idx: Dict[Tuple[str, int, int], int] = {}


    for i in range(N + 1):
        for j in range(N + 1):
            node_idx[("B", i, j)] = len(coords_list)
            coords_list.append((2.0 * i, 2.0 * j, 0.0))


    for i in range(N + 1):
        for j in range(N):
            node_idx[("P", i, j)] = len(coords_list)
            coords_list.append((2.0 * i, 2.0 * j + 1.0, 1.0))


    for i in range(N):
        for j in range(N + 1):
            node_idx[("Q", i, j)] = len(coords_list)
            coords_list.append((2.0 * i + 1.0, 2.0 * j, 1.0))

    coords = np.array(coords_list, dtype=np.float64)

    if irregular:
        if N == 3:

            perturbations = {
                ("P", 0, 0): (-0.6, 1.0, 1.2),
                ("Q", 2, 0): (5.0, -0.8, 1.0),
                ("P", 0, 2): (-0.6, 5.0, 0.8),
                ("Q", 2, 3): (5.0, 7.2, 1.0),
            }
            for key, new_xyz in perturbations.items():
                coords[node_idx[key]] = np.array(new_xyz, dtype=np.float64)
        elif N == 1:


            center = coords.mean(axis=0, keepdims=True)
            xc = coords - center
            c_proj = np.array([0.08, -0.06, 0.18], dtype=np.float64)
            coords = center + xc / (1.0 + xc @ c_proj)[:, None]
        else:

            perturbations = {
                ("P", 0, 0): (-0.6, 1.0, 1.2),
                ("Q", N - 1, 0): (2.0 * (N - 1) + 1.0, -0.8, 1.0),
                ("P", 0, N - 1): (-0.6, 2.0 * (N - 1) + 1.0, 0.8),
                ("Q", N - 1, N): (2.0 * (N - 1) + 1.0, 2.0 * N + 1.2, 1.0),
            }
            for key, new_xyz in perturbations.items():
                if key in node_idx:
                    coords[node_idx[key]] = np.array(new_xyz, dtype=np.float64)


    cables_B_bnd_x: List[Tuple[int, int]] = []
    cables_B_int_x: List[Tuple[int, int]] = []
    cables_B_bnd_y: List[Tuple[int, int]] = []
    cables_B_int_y: List[Tuple[int, int]] = []
    cables_B: List[Tuple[int, int]] = []
    for i in range(N):
        for j in range(N + 1):
            e = (node_idx[("B", i, j)], node_idx[("B", i + 1, j)])
            cables_B.append(e)
            if j in (0, N):
                cables_B_bnd_x.append(e)
            else:
                cables_B_int_x.append(e)
    for i in range(N + 1):
        for j in range(N):
            e = (node_idx[("B", i, j)], node_idx[("B", i, j + 1)])
            cables_B.append(e)
            if i in (0, N):
                cables_B_bnd_y.append(e)
            else:
                cables_B_int_y.append(e)
    cables_B_int = cables_B_int_x + cables_B_int_y
    cables_B_bnd = cables_B_bnd_x + cables_B_bnd_y
    cables_B_boundary_interior = cables_B_bnd + cables_B_int


    cables_U: List[Tuple[int, int]] = []
    for i in range(N):
        for j in range(N):
            p_ij = node_idx[("P", i, j)]
            p_i1j = node_idx[("P", i + 1, j)]
            q_ij = node_idx[("Q", i, j)]
            q_ij1 = node_idx[("Q", i, j + 1)]
            cables_U.extend([
                (p_ij, q_ij),
                (p_ij, q_ij1),
                (q_ij1, p_i1j),
                (q_ij, p_i1j),
            ])


    cables_BU: List[Tuple[int, int]] = []
    for i in range(N):
        for j in range(N):
            b_ij = node_idx[("B", i, j)]
            b_i1j = node_idx[("B", i + 1, j)]
            b_ij1 = node_idx[("B", i, j + 1)]
            b_i1j1 = node_idx[("B", i + 1, j + 1)]
            p_ij = node_idx[("P", i, j)]
            p_i1j = node_idx[("P", i + 1, j)]
            q_ij = node_idx[("Q", i, j)]
            q_ij1 = node_idx[("Q", i, j + 1)]
            cables_BU.extend([
                (b_ij, p_ij),
                (b_ij1, q_ij1),
                (b_i1j1, p_i1j),
                (b_i1j, q_ij),
            ])


    struts: List[Tuple[int, int]] = []
    for i in range(N):
        for j in range(N):
            b_ij = node_idx[("B", i, j)]
            b_i1j = node_idx[("B", i + 1, j)]
            b_ij1 = node_idx[("B", i, j + 1)]
            b_i1j1 = node_idx[("B", i + 1, j + 1)]
            p_ij = node_idx[("P", i, j)]
            p_i1j = node_idx[("P", i + 1, j)]
            q_ij = node_idx[("Q", i, j)]
            q_ij1 = node_idx[("Q", i, j + 1)]
            struts.extend([
                (b_ij, q_ij1),
                (b_ij1, p_i1j),
                (b_i1j1, q_ij),
                (b_i1j, p_ij),
            ])

    if member_order == "struts_cables_grouped":

        all_edges = struts + cables_BU + cables_U + cables_B_int + cables_B_bnd
        types = [-1] * len(struts) + [1] * (len(cables_BU) + len(cables_U) + len(cables_B_int) + len(cables_B_bnd))
    elif member_order == "boundary_interior":
        all_edges = cables_B_boundary_interior + cables_U + cables_BU + struts
        types = [1] * (len(cables_B_boundary_interior) + len(cables_U) + len(cables_BU)) + [-1] * len(struts)
    elif member_order == "group":
        all_edges = cables_B + cables_U + cables_BU + struts
        types = [1] * (len(cables_B) + len(cables_U) + len(cables_BU)) + [-1] * len(struts)
    elif member_order == "struts_first":
        all_edges = struts + cables_B + cables_U + cables_BU
        types = [-1] * len(struts) + [1] * (len(cables_B) + len(cables_U) + len(cables_BU))
    elif member_order == "sorted_endpoints":
        tagged = (
            [(min(u, v), max(u, v), 1) for u, v in (cables_B + cables_U + cables_BU)]
            + [(min(u, v), max(u, v), -1) for u, v in struts]
        )
        tagged.sort(key=lambda x: (x[0], x[1]))
        all_edges = [(u, v) for u, v, _ in tagged]
        types = [t for _, _, t in tagged]
    else:
        raise ValueError(f"Unknown member_order: {member_order}")

    edges_arr = canonicalize_edges(all_edges, sort_endpoints=sort_endpoints)
    types_arr = np.array(types, dtype=np.int64)
    n_nodes = coords.shape[0]
    C = build_connectivity_matrix(n_nodes, edges_arr)

    dX = C @ coords
    L0 = np.linalg.norm(dX, axis=1)
    L_star = float(np.sqrt(np.mean(L0 ** 2)))
    F_star = L_star

    label = f"{'Irregular' if irregular else 'Regular'} {N}x{N}"
    return StructureData(
        name=label,
        task="force",
        coords=coords.copy(),
        raw_coords=coords.copy(),
        edges=edges_arr,
        member_types=types_arr,
        C=C,
        L0=L0,
        L_star=L_star,
        F_star=F_star,
    )


def align_to_canonical_frame(
    coords: np.ndarray, idx1: int = 0, idx2: int = 1, idx4: int = 3
) -> np.ndarray:
    p1 = coords[idx1]
    shifted = coords - p1

    v12 = shifted[idx2]
    ex = v12 / np.linalg.norm(v12)

    v14 = shifted[idx4]
    v14_perp = v14 - np.dot(v14, ex) * ex
    ey = v14_perp / np.linalg.norm(v14_perp)

    ez = np.cross(ex, ey)
    ez = ez / np.linalg.norm(ez)


    R = np.vstack([ex, ey, ez])
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)

    aligned = shifted @ R.T

    aligned[idx1, :] = 0.0
    aligned[idx2, 1:] = 0.0
    aligned[idx4, 2] = 0.0
    assert aligned[idx2, 0] > 0.0 and aligned[idx4, 1] > 0.0
    return aligned


def build_form_finding_structure(
    kind: str = "tower",
    n_units: int = 10,
    sort_endpoints: bool = True,
) -> StructureData:
    assert kind in ("tower", "arch")
    T = n_units
    n_rings = 2 * T
    n_nodes = 4 * n_rings

    def node_id(r: int, a: int) -> int:
        return 4 * r + (a % 4)

    raw_coords = np.zeros((n_nodes, 3), dtype=np.float64)

    if kind == "tower":

        z_centers = np.zeros(n_rings, dtype=np.float64)
        for t in range(T):
            z_centers[2 * t] = 0.0 if t == 0 else 15.0 * t - 1.5
            z_centers[2 * t + 1] = 15.0 * T if t == T - 1 else 15.0 * t + 16.5

        for t in range(T):
            for offset, phase_add in ((0, 0.0), (1, 90.0)):
                r = 2 * t + offset
                psi = 45.0 * t + phase_add
                for a in range(4):
                    phi = np.deg2rad(psi - 90.0 * a)
                    raw_coords[node_id(r, a)] = np.array([
                        10.0 * np.cos(phi),
                        10.0 * np.sin(phi),
                        z_centers[r],
                    ])
    else:

        theta_centers = np.zeros(n_rings, dtype=np.float64)
        for t in range(T):
            theta_centers[2 * t] = 0.0 if t == 0 else 18.0 * t - 1.8
            theta_centers[2 * t + 1] = 18.0 * T if t == T - 1 else 18.0 * t + 19.8

        ex_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for t in range(T):
            for offset, phase_add in ((0, 0.0), (1, 90.0)):
                r = 2 * t + offset
                psi = 45.0 * t + phase_add
                theta = np.deg2rad(theta_centers[r])
                center = np.array([0.0, 75.0 * np.cos(theta), 75.0 * np.sin(theta)])
                er_vec = np.array([0.0, np.cos(theta), np.sin(theta)])
                for a in range(4):
                    phi = np.deg2rad(psi - 90.0 * a)
                    raw_coords[node_id(r, a)] = center + 10.0 * (
                        np.cos(phi) * ex_vec + np.sin(phi) * er_vec
                    )


    struts: List[Tuple[int, int]] = []
    for t in range(T):
        for a in range(4):
            struts.append((node_id(2 * t, a), node_id(2 * t + 1, a)))


    cables_h: List[Tuple[int, int]] = []
    for a in range(4):
        cables_h.append((node_id(0, a), node_id(0, a + 1)))
    for a in range(4):
        cables_h.append((node_id(n_rings - 1, a), node_id(n_rings - 1, a + 1)))


    cables_v: List[Tuple[int, int]] = []
    for t in range(T):
        for a in range(4):
            cables_v.append((node_id(2 * t, a), node_id(2 * t + 1, a + 1)))


    cables_s: List[Tuple[int, int]] = []
    for t in range(T - 1):
        for a in range(4):
            cables_s.append((node_id(2 * t + 1, a), node_id(2 * t + 2, a)))
            cables_s.append((node_id(2 * t + 1, a), node_id(2 * t + 2, a - 1)))


    cables_d: List[Tuple[int, int]] = []
    for r in range(n_rings - 2):
        for a in range(4):
            cables_d.append((node_id(r, a), node_id(r + 2, a)))

    cables = cables_h + cables_v + cables_s + cables_d
    all_edges = cables + struts
    types = [1] * len(cables) + [-1] * len(struts)

    edges_arr = canonicalize_edges(all_edges, sort_endpoints=sort_endpoints)
    types_arr = np.array(types, dtype=np.int64)
    C = build_connectivity_matrix(n_nodes, edges_arr)


    coords = align_to_canonical_frame(raw_coords, 0, 1, 3)


    mask = np.ones((n_nodes, 3), dtype=np.float64)
    mask[0, :] = 0.0
    mask[1, 1:] = 0.0
    mask[3, 2] = 0.0


    N0 = np.where(types_arr == 1, 3.0, -1.0).astype(np.float64)
    EA = np.where(types_arr == 1, 10.0, 100.0).astype(np.float64)

    dX = C @ coords
    L0 = np.linalg.norm(dX, axis=1)
    L_star = float(np.sqrt(np.mean(L0 ** 2)))
    F_star = float(np.sqrt(np.mean(N0 ** 2)))

    label = f"{kind.capitalize()} {T} unit{'s' if T > 1 else ''}"
    return StructureData(
        name=label,
        task="form",
        coords=coords,
        raw_coords=raw_coords,
        edges=edges_arr,
        member_types=types_arr,
        C=C,
        L0=L0,
        L_star=L_star,
        F_star=F_star,
        N0=N0,
        EA=EA,
        mask=mask,
        frame_nodes=(0, 1, 3),
    )


def normalize_coordinates(
    coords: np.ndarray, mode: str = "mean_max_span"
) -> np.ndarray:
    if mode == "mean_max_span":
        center = coords.mean(axis=0, keepdims=True)
        span = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
        return (coords - center) / max(1.0, span)
    elif mode == "bbox_half_span":
        cmin = coords.min(axis=0, keepdims=True)
        cmax = coords.max(axis=0, keepdims=True)
        center = 0.5 * (cmin + cmax)
        span = 0.5 * float(np.max(cmax - cmin))
        return (coords - center) / max(span, 1e-12)
    elif mode == "bbox_full_span":
        cmin = coords.min(axis=0, keepdims=True)
        cmax = coords.max(axis=0, keepdims=True)
        center = 0.5 * (cmin + cmax)
        span = float(np.max(cmax - cmin))
        return (coords - center) / max(span, 1e-12)
    elif mode == "mean_max_radius":
        center = coords.mean(axis=0, keepdims=True)
        centered = coords - center
        span = float(np.max(np.linalg.norm(centered, axis=1)))
        return centered / max(span, 1e-12)
    elif mode == "mean_max_abs":
        center = coords.mean(axis=0, keepdims=True)
        centered = coords - center
        span = float(np.max(np.abs(centered)))
        return centered / max(span, 1e-12)
    elif mode == "per_axis_bbox":
        cmin = coords.min(axis=0, keepdims=True)
        cmax = coords.max(axis=0, keepdims=True)
        center = 0.5 * (cmin + cmax)
        span = np.maximum(0.5 * (cmax - cmin), 1e-12)
        return (coords - center) / span
    elif mode == "zscore_axis":
        center = coords.mean(axis=0, keepdims=True)
        span = np.maximum(coords.std(axis=0, keepdims=True), 1e-12)
        return (coords - center) / span
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")
