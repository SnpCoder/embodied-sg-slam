"""Online 2D occupancy mapping, Frontier exploration, and A* path planning in SLAM world (x, z)."""

from __future__ import annotations

import heapq
from collections import deque

import numpy as np


# Grid cell states
UNKNOWN = -1
FREE = 0
OCCUPIED = 1


class FrontierPlanner:
    """Maintains a live 2D occupancy grid in SLAM (x, z) plane, extracts frontiers, and plans A* paths."""

    def __init__(
        self,
        res_m: float = 0.10,
        size_m: float = 24.0,
        robot_radius_m: float = 0.25,
        max_range_m: float = 4.0,
    ):
        self.res = res_m
        self.grid_n = int(round(size_m / res_m))
        self.half_n = self.grid_n // 2
        self.inflate_cells = max(1, int(np.ceil(robot_radius_m / res_m)))
        self.max_range = max_range_m

        self.grid = np.full((self.grid_n, self.grid_n), UNKNOWN, dtype=np.int8)
        self.obs_scans: list[tuple[np.ndarray, np.ndarray]] = []  # [(T_wc, pts_cam_scan)]

    def world_to_cell(self, x: float, z: float) -> tuple[int, int]:
        gx = int(np.floor(x / self.res)) + self.half_n
        gz = int(np.floor(z / self.res)) + self.half_n
        return gx, gz

    def cell_to_world(self, gx: int, gz: int) -> tuple[float, float]:
        x = (gx - self.half_n + 0.5) * self.res
        z = (gz - self.half_n + 0.5) * self.res
        return float(x), float(z)

    def _in_bounds(self, gx: int, gz: int) -> bool:
        return 0 <= gx < self.grid_n and 0 <= gz < self.grid_n

    def _bresenham_free(self, x0: int, z0: int, x1: int, z1: int, mark_end_occupied: bool) -> None:
        dx = abs(x1 - x0)
        dz = abs(z1 - z0)
        sx = 1 if x0 < x1 else -1
        sz = 1 if z0 < z1 else -1
        err = dx - dz
        cx, cz = x0, z0
        while True:
            if not self._in_bounds(cx, cz):
                break
            if cx == x1 and cz == z1:
                if mark_end_occupied:
                    self.grid[cz, cx] = OCCUPIED
                elif self.grid[cz, cx] != OCCUPIED:
                    self.grid[cz, cx] = FREE
                break
            if self.grid[cz, cx] != OCCUPIED:
                self.grid[cz, cx] = FREE
            e2 = 2 * err
            if e2 > -dz:
                err -= dz
                cx += sx
            if e2 < dx:
                err += dx
                cz += sz

    def update_from_depth(
        self,
        T_wc: np.ndarray,
        depth_m: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        record_scan: bool = True,
    ) -> None:
        """Project horizontal band depth scan into SLAM (x, z) occupancy grid."""
        h, w = depth_m.shape
        # Sample middle horizontal band (avoids floor & ceiling)
        row_lo = max(0, h // 2 - 48)
        row_hi = min(h, h // 2 + 24)
        band = depth_m[row_lo:row_hi, ::4]
        valid = (band >= 0.25) & (band <= 4.5)

        pts_cam = []
        xs_u = np.arange(0, w, 4)
        for col_idx, u in enumerate(xs_u):
            col_d = band[:, col_idx]
            col_v = valid[:, col_idx]
            if not col_v.any():
                # Free space ray up to max_range along optical axis ray
                dir_x = (u - cx) / fx
                norm_xz = float(np.hypot(dir_x, 1.0))
                d_free = min(2.8, self.max_range) / norm_xz
                pts_cam.append((dir_x * d_free, 0.0, d_free, False))
                continue
            rows_valid = np.nonzero(col_v)[0] + row_lo
            ds = col_d[col_v]
            min_i = int(np.argmin(ds))
            d_hit = float(ds[min_i])
            v_hit = float(rows_valid[min_i])
            x_c = (u - cx) / fx * d_hit
            y_c = (v_hit - cy) / fy * d_hit
            is_occ = d_hit < 3.6
            pts_cam.append((x_c, y_c, d_hit, is_occ))

        if record_scan:
            self.obs_scans.append((T_wc.copy(), np.asarray(pts_cam, dtype=np.float64)))
        self._integrate_scan(T_wc, np.asarray(pts_cam, dtype=np.float64))

    def _integrate_scan(self, T_wc: np.ndarray, scan: np.ndarray) -> None:
        cam_x, cam_z = float(T_wc[0, 3]), float(T_wc[2, 3])
        gx0, gz0 = self.world_to_cell(cam_x, cam_z)
        if not self._in_bounds(gx0, gz0):
            return
        R = T_wc[:3, :3]
        t = T_wc[:3, 3]
        for x_c, y_c, z_c, is_occ_raw in scan:
            p_w = R @ np.array([x_c, y_c, z_c]) + t
            # In SLAM frame aligned near start: y_w > 0.65 is floor, y_w < -0.60 is ceiling
            mark_occ = bool(is_occ_raw > 0.5) and (-0.60 <= p_w[1] <= 0.65)
            gx1, gz1 = self.world_to_cell(float(p_w[0]), float(p_w[2]))
            self._bresenham_free(gx0, gz0, gx1, gz1, mark_end_occupied=mark_occ)
        self.grid[gz0, gx0] = FREE

    def rebuild(self, updated_poses_per_scan: list[np.ndarray]) -> None:
        self.grid.fill(UNKNOWN)
        for T_wc, (_old_T, scan) in zip(updated_poses_per_scan, self.obs_scans):
            self._integrate_scan(T_wc, scan)

    def _inflated_blocked_mask(self, robot_cell: tuple[int, int]) -> np.ndarray:
        occ = self.grid == OCCUPIED
        # Fast square dilation using slicing
        r = self.inflate_cells
        blocked = occ.copy()
        for dz in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dz * dz > r * r:
                    continue
                src_z = slice(max(0, -dz), self.grid_n - max(0, dz))
                dst_z = slice(max(0, dz), self.grid_n - max(0, -dz))
                src_x = slice(max(0, -dx), self.grid_n - max(0, dx))
                dst_x = slice(max(0, dx), self.grid_n - max(0, -dx))
                blocked[dst_z, dst_x] |= occ[src_z, src_x]
        # Never trap robot's own current cell
        rx, rz = robot_cell
        if self._in_bounds(rx, rz):
            blocked[rz, rx] = False
        return blocked

    def find_frontiers(self, robot_x: float, robot_z: float) -> list[tuple[float, float, int]]:
        """Return list of frontier cluster centroids [(wx, wz, size_cells)] sorted by utility."""
        rx, rz = self.world_to_cell(robot_x, robot_z)
        blocked = self._inflated_blocked_mask((rx, rz))
        free_mask = (self.grid == FREE) & (~blocked)
        unk_mask = self.grid == UNKNOWN

        # A frontier cell is a free cell adjacent to at least one unknown cell
        is_frontier = np.zeros_like(free_mask)
        is_frontier[1:-1, 1:-1] = free_mask[1:-1, 1:-1] & (
            unk_mask[:-2, 1:-1] | unk_mask[2:, 1:-1] | unk_mask[1:-1, :-2] | unk_mask[1:-1, 2:]
        )

        pts = np.argwhere(is_frontier)  # (N, 2) -> (gz, gx)
        if len(pts) == 0:
            return []

        visited = np.zeros_like(is_frontier)
        clusters: list[tuple[float, float, int, float]] = []
        for gz0, gx0 in pts:
            if visited[gz0, gx0]:
                continue
            q = deque([(int(gz0), int(gx0))])
            visited[gz0, gx0] = True
            members = []
            while q:
                cz, cx = q.popleft()
                members.append((cx, cz))
                for dz in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nz, nx = cz + dz, cx + dx
                        if 0 <= nz < self.grid_n and 0 <= nx < self.grid_n:
                            if is_frontier[nz, nx] and not visited[nz, nx]:
                                visited[nz, nx] = True
                                q.append((nz, nx))
            if len(members) < 3:
                continue
            arr = np.asarray(members, dtype=np.float64)
            mx, mz = float(arr[:, 0].mean()), float(arr[:, 1].mean())
            # Snap to closest valid free cell in cluster
            dists_c = np.hypot(arr[:, 0] - mx, arr[:, 1] - mz)
            best_m = members[int(np.argmin(dists_c))]
            wx, wz = self.cell_to_world(best_m[0], best_m[1])
            travel_d = float(np.hypot(wx - robot_x, wz - robot_z))
            if travel_d < 0.35:
                continue
            score = len(members) / (travel_d + 0.6)
            clusters.append((wx, wz, len(members), score))

        clusters.sort(key=lambda item: -item[3])
        return [(wx, wz, sz) for wx, wz, sz, _ in clusters]

    def plan_astar(
        self,
        start_x: float,
        start_z: float,
        goal_x: float,
        goal_z: float,
        allow_unknown: bool = False,
    ) -> list[tuple[float, float]]:
        """Plan 8-connected A* path from start to goal (or nearest navigable cell to goal)."""
        sx, sz = self.world_to_cell(start_x, start_z)
        gx, gz = self.world_to_cell(goal_x, goal_z)
        if not self._in_bounds(sx, sz) or not self._in_bounds(gx, gz):
            return []

        blocked = self._inflated_blocked_mask((sx, sz))
        traversable = ~blocked
        if not allow_unknown:
            traversable &= self.grid == FREE
        traversable[sz, sx] = True

        # If goal cell is blocked/unknown, snap goal to nearest traversable cell within 1.5m
        if not traversable[gz, gx]:
            cand_pts = np.argwhere(traversable)
            if len(cand_pts) == 0:
                return []
            dists = np.hypot(cand_pts[:, 1] - gx, cand_pts[:, 0] - gz)
            best_i = int(np.argmin(dists))
            if dists[best_i] * self.res > 1.8:
                return []
            gz, gx = int(cand_pts[best_i, 0]), int(cand_pts[best_i, 1])

        pq: list[tuple[float, float, int, int]] = []
        heapq.heappush(pq, (float(np.hypot(gx - sx, gz - sz)), 0.0, sx, sz))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_cost: dict[tuple[int, int], float] = {(sx, sz): 0.0}
        moves = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 1.414),
            (-1, 1, 1.414),
            (1, -1, 1.414),
            (1, 1, 1.414),
        ]

        found = False
        while pq:
            _f, g, cx, cz = heapq.heappop(pq)
            if (cx, cz) == (gx, gz):
                found = True
                break
            if g > g_cost.get((cx, cz), float("inf")) + 1e-6:
                continue
            for dx, dz, step_c in moves:
                nx, nz = cx + dx, cz + dz
                if not self._in_bounds(nx, nz) or not traversable[nz, nx]:
                    continue
                ng = g + step_c
                if ng < g_cost.get((nx, nz), float("inf")):
                    g_cost[(nx, nz)] = ng
                    h = float(np.hypot(gx - nx, gz - nz))
                    heapq.heappush(pq, (ng + h, ng, nx, nz))
                    came_from[(nx, nz)] = (cx, cz)

        if not found:
            return []

        path_cells = []
        cur = (gx, gz)
        while cur != (sx, sz):
            path_cells.append(cur)
            cur = came_from[cur]
        path_cells.reverse()
        return [self.cell_to_world(px, pz) for px, pz in path_cells]

    def coverage_m2(self) -> float:
        return float((self.grid == FREE).sum()) * (self.res * self.res)
