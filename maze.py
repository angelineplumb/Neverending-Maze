import os
import sys
import random
import pygame
import math
from pygame.locals import *
from mpi4py import MPI
import time
from collections import deque

#maze generation
class Cell:
    #walls
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.walls = [True, True, True, True]
        self.visited = False

def index(x, y, w, h):
    if x < 0 or y < 0 or x >= w or y >= h:
        return None
    return y * w + x

def maze_generate(width_cells, height_cells):
    grid = [Cell(x, y) for y in range(height_cells) for x in range(width_cells)]
    stack = []

    start_idx = 0
    grid[start_idx].visited = True
    current_idx = start_idx

    while True:
        cx = grid[current_idx].x
        cy = grid[current_idx].y
        #find unvisited neighbours
        neighbors = []
        #N,E,S,W
        neigh_coords = [(0,-1), (1,0), (0,1), (-1,0)]
        for i, (dx,dy) in enumerate(neigh_coords):
            nx, ny = cx+dx, cy+dy
            ni = index(nx, ny, width_cells, height_cells)
            if ni is not None and not grid[ni].visited:
                neighbors.append((i, ni))

        if neighbors:
            #pick random neighbor
            dir_i, ni = random.choice(neighbors)
            #remove walls between current and ni
            grid[current_idx].walls[dir_i] = False
            opposite = (dir_i + 2) % 4
            grid[ni].walls[opposite] = False
            #push current
            stack.append(current_idx)
            #move to neighbor
            grid[ni].visited = True
            current_idx = ni
        elif stack:
            current_idx = stack.pop()
        else:
            break

    #clear visited flags for reuse
    for c in grid:
        c.visited = False

    return grid

def bfs_path(grid, w, h, start, goal):
    """Return a shortest path list of (cx,cy) from start to goal."""
    sx, sy = start
    gx, gy = goal

    start_i = index(sx, sy, w, h)
    goal_i = index(gx, gy, w, h)
    if start_i is None or goal_i is None:
        return []

    q = deque([start_i])
    came_from = {start_i: None}

    #N,E,S,W cell deltas
    dirs = [(0,-1),(1,0),(0,1),(-1,0)]

    while q:
        cur = q.popleft()
        if cur == goal_i:
            break

        cx = grid[cur].x
        cy = grid[cur].y

        for d,(dx,dy) in enumerate(dirs):
            if grid[cur].walls[d]:
                continue  #there's a wall, can't move
            nx, ny = cx+dx, cy+dy
            ni = index(nx, ny, w, h)
            if ni is not None and ni not in came_from:
                came_from[ni] = cur
                q.append(ni)

    #reconstruct the path
    if goal_i not in came_from:
        return []  #unreachable

    path = []
    cur = goal_i
    while cur is not None:
        path.append((grid[cur].x, grid[cur].y))
        cur = came_from[cur]

    return list(reversed(path))

#walker that follows available corridors
class Wanderer:
    def __init__(self, start_cx, start_cy, path, goal_cx, goal_cy):
        self.cx = start_cx
        self.cy = start_cy
        self.path = path
        self.path_index = 0
        self.move_interval = 0.12
        self.last_move = time.time()
        self.goal_cx = goal_cx
        self.goal_cy = goal_cy

    def update(self):
        now = time.time()
        if now - self.last_move < self.move_interval:
            return
        self.last_move = now

        #Step along path
        if self.path_index < len(self.path) - 1:
            self.path_index += 1
            self.cx, self.cy = self.path[self.path_index]

    def at_goal(self):
        return self.path_index >= len(self.path) - 1

class RainDrop:
    def __init__(self, universe_width, universe_height):
        self.universe_width = universe_width
        self.universe_height = universe_height
        self.reset()

    def reset(self):
        self.x = random.randint(0, self.universe_width)
        self.y = random.randint(-200, 0)   #start above the screen
        self.speed_x = random.uniform(-3, 3)   #optional sideways drift
        self.speed_y = random.uniform(15, 30)  #downward speed
        self.length = random.randint(15, 40)
        self.thickness = 1

    def update(self):
        self.x += self.speed_x
        self.y += self.speed_y
        if self.y > self.universe_height:
            self.reset()

    def draw(self, screen, offset_x, offset_y):
        sx = self.x - offset_x
        sy = self.y - offset_y

        #draw only if visible
        if 0 <= sx < width and -50 <= sy < height:
            ex = sx + self.speed_x * 2      #streak direction
            ey = sy + self.speed_y * 0.5

            pygame.draw.line(screen, (115,112,101),
                            (sx, sy), (ex, ey),
                            self.thickness)

class ConfettiPiece:
    def __init__(self, universe_width, universe_height):
        self.universe_width = universe_width
        self.universe_height = universe_height
        self.reset()

    def reset(self):
        self.x = random.randint(0, self.universe_width)
        self.y = random.randint(-200, 0)
        self.speed_y = random.uniform(5, 15)
        self.speed_x = random.uniform(-5, 5)
        self.size = random.randint(3, 7)
        self.color = (
            random.randint(100,255),
            random.randint(100,255),
            random.randint(100,255)
        )

    def update(self):
        self.x += self.speed_x
        self.y += self.speed_y
        if self.y > self.universe_height:
            self.reset()

    def draw(self, screen, offset_x, offset_y):
        sx = self.x - offset_x
        sy = self.y - offset_y
        if 0 <= sx < width and 0 <= sy < height:
            pygame.draw.rect(screen, self.color,
                             (sx, sy, self.size, self.size))

#MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

#set window position
os.environ['SDL_VIDEO_WINDOW_POS'] = "0,0"
#get this display
os.environ['DISPLAY'] = ':0.0'
#with caffeine installed (sudo apt install caffeine) we can wake the screen
#os.system('caffeinate sleep 1') # passes caffeinate out to shell to wake screensaver 

if size != 4:
    if rank == 0:
        print("This program expects exactly 4 MPI ranks.")
        print("Run with: mpiexec -n 4 python3 maze.py")
    sys.exit(1)

#Pygame
pygame.init()
pygame.display.init()
pygame.mouse.set_visible(False)
clock = pygame.time.Clock()

#get the screen hight and width
disp_info = pygame.display.Info()
width = disp_info.current_w
height = disp_info.current_h
screen_size = (width,height)
universe_size = (width*2, height*2)
screen = pygame.display.set_mode(screen_size, pygame.NOFRAME)

#universe is 2x2 screens
universe_w = width * 2
universe_h = height * 2
    
#read the image on every task
img = pygame.image.load('dirt.png')
#obtain the width and height of the selected file
w = img.get_rect().width
h = img.get_rect().height

#stores the values of half the width and height
#used for window size and position
halfWidth = int(w/2)
halfHeight = int(h/2)
size=(halfWidth, halfHeight)

#set window position based on rank
#Rect selects image segment origin and size
if comm.rank == 0:
    os.environ['SDL_VIDEO_WINDOW_POS'] = "100,100"
    rect = pygame.Rect(0,0,halfWidth,halfHeight)
elif comm.rank == 1:
    os.environ['SDL_VIDEO_WINDOW_POS'] = str(halfWidth+120) + ",00"
    rect = pygame.Rect(halfWidth, 0, halfWidth, halfHeight)
elif comm.rank == 2:
    os.environ['SDL_VIDEO_WINDOW_POS'] = "100," + str(halfHeight+120)
    rect = pygame.Rect(0, halfHeight, halfWidth, halfHeight)
else:
    os.environ['SDL_VIDEO_WINDOW_POS'] = str(halfWidth+120) + "," + str(halfHeight+120)
    rect = pygame.Rect(halfWidth, halfHeight, halfWidth, halfHeight)

#compute quadrant rect for blitting (not using an image - we render maze)
#assign offsets for each rank (which part of universe they display)
if rank == 0:
    offset_x, offset_y = -20, 0
elif rank == 1:
    offset_x, offset_y = width - 20, 0
elif rank == 2:
    offset_x, offset_y = -20, height
else:
    offset_x, offset_y = width - 20, height

NUM_RAIN = 600      #or more for heavier rain
rain = []

for _ in range(NUM_RAIN):
    rain.append(RainDrop(universe_w, universe_h))

#sync all ranks so they have identical raindrops
rain = comm.bcast(rain, root=0)
    

#Maze parameters
#choose cell size so maze has reasonable density on combined universe
CELL_SIZE = 100  # pixels per cell
MAZE_W = universe_w // CELL_SIZE
MAZE_H = universe_h // CELL_SIZE

#ensure at least 5x5
MAZE_W = max(5, MAZE_W)
MAZE_H = max(5, MAZE_H)

maze_grid = None
wanderer = None

#rank 0 generates the maze and initial wanderer
if rank == 0:
    random.seed(42)  #change/remove for varied mazes
    maze_grid = maze_generate(MAZE_W, MAZE_H)
    #place wanderer at center cell
    start_cx = MAZE_W // 2
    start_cy = MAZE_H // 2
    start_cx = MAZE_W // 2
    start_cy = MAZE_H // 2

    #goal: far corner, or random far cell
    goal_cx = random.randint(0, MAZE_W - 1)
    goal_cy = random.randint(0, MAZE_H - 1)

    #compute the path using BFS
    path = bfs_path(maze_grid, MAZE_W, MAZE_H, (start_cx, start_cy), (goal_cx, goal_cy))

    #fallback so the agent never gets stuck
    if not path:
        path = [(start_cx,start_cy)]

    wanderer = Wanderer(start_cx, start_cy, path, goal_cx, goal_cy)

#Broadcast maze and wanderer object (mpi4py will pickle)
maze_grid = comm.bcast(maze_grid, root=0)
wanderer = comm.bcast(wanderer, root=0)

#helper to draw a cell (with offset)
def draw_cell(screen, cell, ox, oy, cell_size):
    xpix = cell.x * cell_size - ox
    ypix = cell.y * cell_size - oy
    x0 = int(xpix)
    y0 = int(ypix)
    cs = int(cell_size)
    #draw floor
    #pygame.draw.rect(screen, (18, 18, 28), (x0, y0, cs, cs))
    #wall thickness
    t = max(2, cell_size // 3)
    #N wall
    if cell.walls[0]:
        pygame.draw.line(screen, (0,20,0), (x0, y0), (x0+cs, y0), t)
    #E wall
    if cell.walls[1]:
        pygame.draw.line(screen, (0, 20,0), (x0+cs, y0), (x0+cs, y0+cs), t)
    #S wall
    if cell.walls[2]:
        pygame.draw.line(screen, (0, 20,0), (x0, y0+cs), (x0+cs, y0+cs), t)
    #W wall
    if cell.walls[3]:
        pygame.draw.line(screen, (0,20,0), (x0, y0), (x0, y0+cs), t)

#render loop
running = True
frame = 0
last_move_time = time.time()
move_interval = 0.25  #wanderer movement interval in seconds

maze_change_interval = 5  # econds
last_maze_change = time.time()

state = "walking"
celebration_start = 0
celebration_duration = 2
#confetti = [ConfettiPiece(universe_w, universe_h) for _ in range(300)]

wanderer_color = (0, 0, 50)       # blue-ish
goal_visible = True


while running:

    #handle quit events locally (press any key or mouse click or close)
    for ev in pygame.event.get():
        if ev.type == QUIT:
            running = False
        elif ev.type in (KEYDOWN, MOUSEBUTTONDOWN):
            running = False

    if time.time() - last_maze_change > maze_change_interval and rank == 0:
        print("Regenerating maze...")
        maze_grid = maze_generate(MAZE_W, MAZE_H)

        #Pick a fresh random goal
        new_goal_x = random.randint(0, MAZE_W - 1)
        new_goal_y = random.randint(0, MAZE_H - 1)
        wanderer.goal_cx = new_goal_x
        wanderer.goal_cy = new_goal_y

        #Recompute path from current wanderer position
        new_path = bfs_path(
            maze_grid, MAZE_W, MAZE_H,
            (wanderer.cx, wanderer.cy),
            (new_goal_x, new_goal_y)
        )
        if not new_path:
            new_path = [(wanderer.cx, wanderer.cy)]

        wanderer.path = new_path
        wanderer.path_index = 0

        last_maze_change = time.time()

    #All ranks recieved updated maze
    maze_grid = comm.bcast(maze_grid, root=0)
    #Rank 0 updates wanderer movement and broadcasts updated wanderer
    if rank == 0:
        if state == "walking":
            wanderer.update()  #wanderer moves
            wanderer_color = (0, 0, 50)
            goal_visible = True

            if wanderer.at_goal():
                state = "pause1"
                pause_start = time.time()
                wanderer_color = (0, 255, 0)
                goal_visible = False

        elif state == "pause1":
            #first pause: wanderer green, rain stopped
            wanderer_color = (0, 255, 0)
            goal_visible = False

            if time.time() - pause_start > 3:  #3-second pause
                state = "pause2"
                pause_start2 = time.time()  #start second pause
                #here rain starts falling again

        elif state == "pause2":
            #second pause: wanderer green, rain moving
            for drop in rain:
                drop.update()  #update rain but not wanderer
            goal_visible = True
            if time.time() - pause_start2 > 1:
                wanderer_color = (0, 0, 50)

            if time.time() - pause_start2 > 2:  #second 3-second pause
                #pick new goal and compute path
                new_goal_x = random.randint(0, MAZE_W - 1)
                new_goal_y = random.randint(0, MAZE_H - 1)
                wanderer.goal_cx = new_goal_x
                wanderer.goal_cy = new_goal_y

                new_path = bfs_path(
                    maze_grid, MAZE_W, MAZE_H,
                    (wanderer.cx, wanderer.cy),
                    (new_goal_x, new_goal_y)
                )
                if not new_path:
                    new_path = [(wanderer.cx, wanderer.cy)]

                wanderer.path = new_path
                wanderer.path_index = 0

                state = "walking"

        #2. Always update rain FIRST
        for drop in rain:
            drop.update()

        #3. Now boradcast updated data
        wanderer_color = comm.bcast(wanderer_color, root=0)
        goal_visible = comm.bcast(goal_visible, root=0)
        wanderer = comm.bcast(wanderer, root=0)
        #confetti = comm.bcast(confetti, root=0)
        rain = comm.bcast(rain, root=0)
        state = comm.bcast(state, root=0)

    else:
        wanderer_color = comm.bcast(None, root=0)
        goal_visible = comm.bcast(None, root=0)
        wanderer = comm.bcast(None, root=0)
        #confetti = comm.bcast(None, root=0)
        rain = comm.bcast(None, root=0)
        state = comm.bcast(None, root=0)
    screen.blit(img, (0, 0), rect)


    #compute range of cells to draw for this quadrant (to optimize)
    #cell indices covering area [offset_x, offset_x+width) and [offset_y, offset_y+height)
    left_cell = max(0, offset_x // CELL_SIZE)
    top_cell = max(0, offset_y // CELL_SIZE)
    right_cell = min(MAZE_W, (offset_x + width) // CELL_SIZE + 1)
    bottom_cell = min(MAZE_H, (offset_y + height) // CELL_SIZE + 1)

    #draw visible cells
    for y in range(top_cell, bottom_cell):
        for x in range(left_cell, right_cell):
            i = index(x, y, MAZE_W, MAZE_H)
            if i is None:
                continue
            draw_cell(screen, maze_grid[i], offset_x, offset_y, CELL_SIZE)

    #ddraw wanderer (as a colored circle) in the correct place if inside this quadrant
    wx = wanderer.cx * CELL_SIZE + CELL_SIZE // 2
    wy = wanderer.cy * CELL_SIZE + CELL_SIZE // 2
    if offset_x <= wx < offset_x + width and offset_y <= wy < offset_y + height:
        sx = wx - offset_x
        sy = wy - offset_y
        pygame.draw.circle(screen, wanderer_color, (int(sx), int(sy)), max(4, CELL_SIZE//4))
    gx = wanderer.goal_cx * CELL_SIZE + CELL_SIZE // 2
    gy = wanderer.goal_cy * CELL_SIZE + CELL_SIZE // 2
    if goal_visible and offset_x <= gx < offset_x + width and offset_y <= gy < offset_y + height:
    #draw goal face...
        sx = gx - offset_x
        sy = gy - offset_y
        radius = max(4, CELL_SIZE//4)

        #sun rays
        num_rays = 12          #number of triangles around the sun
        ray_length = radius + 8 #distance from center

        for i in range(num_rays):
            angle = 2 * math.pi * i / num_rays
            #tip of the triangle
            tip_x = sx + ray_length * math.cos(angle)
            tip_y = sy + ray_length * math.sin(angle)
            #base points
            base_angle1 = angle + 0.2
            base_angle2 = angle - 0.2
            base1_x = sx + radius * math.cos(base_angle1)
            base1_y = sy + radius * math.sin(base_angle1)
            base2_x = sx + radius * math.cos(base_angle2)
            base2_y = sy + radius * math.sin(base_angle2)

            pygame.draw.polygon(screen, (255, 255, 0),
                                [(tip_x, tip_y), (base1_x, base1_y), (base2_x, base2_y)])

        #main face circle
        pygame.draw.circle(screen, (255, 255, 0), (sx, sy), radius)   # yellow face border

        #eyes
        eye_radius = radius // 5
        pygame.draw.circle(screen, (0, 0, 0), (sx - radius//3, sy - radius//4), eye_radius)
        pygame.draw.circle(screen, (0, 0, 0), (sx + radius//3, sy - radius//4), eye_radius)

        #smile
        smile_rect = pygame.Rect(sx - radius//2, sy - radius//6, radius, radius // 1.2)
        pygame.draw.arc(screen, (0, 0, 0), smile_rect, math.pi - math.pi/8, math.pi/8, 3)


    
    if state in ("walking", "pause2"):
        for drop in rain:
            drop.draw(screen, offset_x, offset_y)
    #elif state == "celebrating":
        #for piece in confetti:
            #piece.draw(screen, offset_x, offset_y)


    pygame.display.flip()
    clock.tick(60)
    frame += 1

#cleanup
pygame.quit()
