"""Unit tests for 2D Occupancy Grid, Frontier extraction, and A* collision-free navigation."""

import numpy as np

from embodied_sg_slam.embodied.planner import FREE, OCCUPIED, FrontierPlanner


def test_frontier_and_astar_obstacle_avoidance():
    planner = FrontierPlanner(res_m=0.10, size_m=10.0, robot_radius_m=0.20)
    # Carve a 4m x 3m explored free room
    x0, z0 = planner.world_to_cell(-1.5, -1.5)
    x1, z1 = planner.world_to_cell(2.5, 1.5)
    planner.grid[z0:z1, x0:x1] = FREE

    # Place a horizontal obstacle wall across z=0.0 from x=-0.8 to x=1.2
    wx0, wz = planner.world_to_cell(-0.8, 0.0)
    wx1, _ = planner.world_to_cell(1.2, 0.0)
    planner.grid[wz, wx0:wx1] = OCCUPIED

    # Frontiers should exist on the boundary with UNKNOWN cells
    frontiers = planner.find_frontiers(0.0, -1.0)
    assert len(frontiers) > 0

    # A* from (0.0, -1.0) to (0.0, +1.0) must route around wall (no cell hits OCCUPIED)
    path = planner.plan_astar(0.0, -1.0, 0.0, 1.0)
    assert len(path) > 10
    for px, pz in path:
        gx, gz = planner.world_to_cell(px, pz)
        assert planner.grid[gz, gx] != OCCUPIED
    # Confirm path went outside x in [-0.8, 1.2] around z=0
    mid_xs = [px for px, pz in path if abs(pz) < 0.25]
    assert any(px < -0.7 or px > 1.1 for px in mid_xs)
