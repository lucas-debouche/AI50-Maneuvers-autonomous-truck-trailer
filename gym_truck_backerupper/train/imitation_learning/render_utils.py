import math
import pygame

W, H = 900, 900
SCALE = 11.0
HITCH_GAP = 0.45

def world_to_screen(x, y, cam_x, cam_y):
    sx = int(W / 2 + (x - cam_x) * SCALE)
    sy = int(H / 2 - (y - cam_y) * SCALE)
    return sx, sy


def draw_body(surface, x, y, rear, front, width, angle, color, cam_x, cam_y):
    """Draw a vehicle body in the heading frame: rear < 0 < front along x."""
    c, s = math.cos(angle), math.sin(angle)
    hy = width * 0.5
    local = [(rear, -hy), (front, -hy), (front, hy), (rear, hy)]
    pts = []
    for lx, ly in local:
        wx = x + lx * c - ly * s
        wy = y + lx * s + ly * c
        pts.append(world_to_screen(wx, wy, cam_x, cam_y))
    pygame.draw.polygon(surface, color, pts)
    pygame.draw.polygon(surface, (20, 20, 20), pts, 2)





def draw_hitch_link(
    surface, x1, y1, psi1, x2, y2, psi2, L2, cam_x, cam_y
):
    """Draw the hitch joint in the gap between trailer front and tractor rear."""
    c2, s2 = math.cos(psi2), math.sin(psi2)
    c1, s1 = math.cos(psi1), math.sin(psi1)
    # Hitch is at the trailer front attachment (equals tractor ref when h=0)
    hx = x2 + L2 * c2
    hy = y2 + L2 * s2
    trailer_front = (x2 + (L2 - HITCH_GAP) * c2, y2 + (L2 - HITCH_GAP) * s2)
    tractor_rear = (x1 + HITCH_GAP * c1, y1 + HITCH_GAP * s1)
    pts = [
        world_to_screen(*trailer_front, cam_x, cam_y),
        world_to_screen(hx, hy, cam_x, cam_y),
        world_to_screen(*tractor_rear, cam_x, cam_y),
    ]
    pygame.draw.lines(surface, (230, 230, 230), False, pts, 3)
    pygame.draw.circle(surface, (230, 230, 230), world_to_screen(hx, hy, cam_x, cam_y), 4)


def draw_path(surface, track, cam_x, cam_y):
    if track is None or len(track) < 2:
        return
    step = max(1, len(track) // 500)
    pts = [world_to_screen(p[0], p[1], cam_x, cam_y) for p in track[::step]]
    if len(pts) > 1:
        pygame.draw.lines(surface, (80, 160, 255), False, pts, 3)


def draw_dock(surface, sim, cam_x, cam_y):
    if not hasattr(sim, "dock_x"):
        return
    pts = [world_to_screen(x, y, cam_x, cam_y) for x, y in zip(sim.dock_x, sim.dock_y)]
    if len(pts) > 1:
        pygame.draw.lines(surface, (220, 60, 60), False, pts, 4)