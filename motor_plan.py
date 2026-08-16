import cv2
import numpy as np
import time
import pygame
import multiprocessing as mp

from MDP_Mul_Process import MDP_MUL_PROCE

# ================== 初始化 ==================
WINDOW_W, WINDOW_H = 1280, 900
GAME_Y = 500
SPAWN_INTERVAL = 1.5
TRI_SPEED = 6
PRESS_TH = 0.03
CAM_W, CAM_H = 640, 360
CAM_X, CAM_Y = (WINDOW_W - CAM_W) // 2, 20

# ================== 狀態 ==================
score = 0
last_spawn_time = 0
last_result = None
running = True
combo = 0
max_combo = 0

STAGE1_SPEED = 1.5  # 第一輪速度
STAGE2_SPEED = 1.3  # 第二輪速度

STAGE_REST_TIME = 3.0  # 關卡切換休息秒數

# ================== 手部判斷 ==================
PRESS_DY = 0.02      # 超低門檻
EXTEND_RATIO = 0.85 # 不要求完全伸直

def hand_pressed(lm):
    dy = lm[8][1] - lm[6][1]
    return dy > PRESS_DY

# ================== 遊戲物件 ==================
class Triangle:
    def __init__(self, side, direction):
        self.side = side
        self.direction = direction
        self.x = WINDOW_W // 2
        self.y = GAME_Y
        self.size = 35
        self.hit = False
        self.hit_time = 0
        self.remove_flag = False

    def update(self):
        if not self.hit:
            self.x += -TRI_SPEED if self.side == "left" else TRI_SPEED
        if self.hit and time.time() - self.hit_time > 0.15:
            self.remove_flag = True

    def draw(self, surf):
        s = self.size
        if self.direction == "up":
            pts = [(self.x, self.y - s),
                   (self.x - s, self.y + s),
                   (self.x + s, self.y + s)]
            color = (255, 0, 0)
        else:
            pts = [(self.x, self.y + s),
                   (self.x - s, self.y - s),
                   (self.x + s, self.y - s)]
            color = (0, 0, 255)
        if self.hit:
            color = (255, 255, 0)
        pygame.draw.polygon(surf, color, pts)

class Paddle:
    def __init__(self, x, side):
        self.x = x
        self.side = side
        self.y = GAME_Y + 120
        self.w = 40
        self.h = 100
        self.pressed = False

    def draw(self, surf):
        base_y = self.y
        base_rect = pygame.Rect(self.x - self.w // 2, base_y - self.h, self.w, self.h)
        pygame.draw.rect(surf, (180, 180, 180), base_rect)

        angle = 0
        if self.pressed:
            angle = 50 if self.side == "left" else -50

        top_surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        top_surf.fill((0, 255, 0))
        rotated = pygame.transform.rotate(top_surf, angle)
        r_rect = rotated.get_rect()
        r_rect.midbottom = (self.x, base_y - self.h)
        surf.blit(rotated, r_rect)

class Button:
    def __init__(self, x, y, w, h, text):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text

    def draw(self, surf, font):
        pygame.draw.rect(surf, (50, 200, 50), self.rect, border_radius=8)
        pygame.draw.rect(surf, (255, 255, 255), self.rect, 2, border_radius=8)
        txt = font.render(self.text, True, (0, 0, 0))
        surf.blit(txt, txt.get_rect(center=self.rect.center))

    def is_clicked(self, pos):
        return self.rect.collidepoint(pos)

def play_intro_video(screen, video_path):
    cap = cv2.VideoCapture(video_path)
    clock = pygame.time.Clock()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cap.release()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                cap.release()
                return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (WINDOW_W, WINDOW_H))
        surf = pygame.image.frombuffer(frame.tobytes(), (WINDOW_W, WINDOW_H), "RGB")
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(30)
    cap.release()

# ================== 主程式 ==================
def main():
    global score, last_spawn_time, last_result, running, combo, max_combo

    pygame.init()
    pygame.mixer.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Game2")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 36)

    game_state = "start"  # start / play / gameover

    start_btn = Button(WINDOW_W // 2 - 120, WINDOW_H // 2 + 80, 240, 60, "START")
    restart_btn = Button(WINDOW_W // 2 - 120, WINDOW_H // 2 + 120, 240, 60, "RESTART")

    game_mode = "practice"
    practice_duration = 30  # 練習秒數

    play_intro_video(screen, "video/IMG_3672.MOV")
    play_intro_video(screen, "video/IMG_3672.MOV")

    hit_sound = pygame.mixer.Sound("sound/correct.wav")

    cap = cv2.VideoCapture(0)

    mdpp = MDP_MUL_PROCE(MODEL_ROOT_PATH=r".\model", process_nums=2)
    mdpp.hands_init()
    mdpp.start_worker()

    left_paddle = Paddle(120, "right")
    right_paddle = Paddle(WINDOW_W - 120, "left")
    triangles = []

    game_start_time = time.time()
    last_spawn_time = game_start_time

    stage_score = 0
    freeze_until = 0
    stage_speed_round = 1  # 第一輪速度

    running = True

    while running:

        if game_state == "start":
            screen.fill((20, 20, 20))
            title = font.render("HAND MOTION GAME", True, (255, 255, 255))
            screen.blit(title, title.get_rect(center=(WINDOW_W // 2, WINDOW_H // 2 - 80)))

            start_btn.draw(screen, font)
            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if start_btn.is_clicked(event.pos):
                        # 初始化遊戲
                        score = 0
                        combo = 0
                        max_combo = 0
                        triangles.clear()
                        game_mode = "practice"
                        stage_score = 0
                        stage_speed_round = 1
                        game_start_time = time.time()
                        last_spawn_time = game_start_time
                        game_state = "play"
            continue
        clock.tick(60)
        spawn_interval = SPAWN_INTERVAL  # 預設值

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)

        # 傳給手部偵測
        idx = mdpp.image_input(frame)
        if idx is not None:
            processed_frames = mdpp.get_processed_frame_nums()
            if processed_frames > 0:
                last_result = mdpp.get_result(processed_frames - 1)

        left_paddle.pressed = False
        right_paddle.pressed = False

        if last_result and "hand_landmarks" in last_result:
            h, w = frame.shape[:2]
            for hand in last_result["hand_landmarks"]:
                lm = hand["landmarks"]
                tp = hand["type"].lower()
                if hand_pressed(lm):
                    if tp.startswith("left"):
                        right_paddle.pressed = True
                    else:
                        left_paddle.pressed = True
                lm_px = [(int(x * w), int(y * h)) for x, y, *_ in lm]
                color = (0, 255, 0) if tp.startswith("left") else (255, 0, 0)
                for x, y in lm_px:
                    cv2.circle(frame, (x, y), 4, color, -1)

        cam_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam_rgb = cv2.resize(cam_rgb, (CAM_W, CAM_H))
        cam_surf = pygame.image.frombuffer(cam_rgb.tobytes(), (CAM_W, CAM_H), "RGB")

        screen.fill((30, 30, 30))
        screen.blit(cam_surf, (CAM_X, CAM_Y))
        pygame.draw.rect(screen, (200, 200, 200), (CAM_X, CAM_Y, CAM_W, CAM_H), 2)

        now = time.time()
        game_time = now - game_start_time

        # ===== mode 切換 =====
        if game_mode == "practice" and game_time > practice_duration:
            game_mode = "game"
            score = 0
            combo = 0
            max_combo = 0
            triangles.clear()
            game_start_time = time.time()
            last_spawn_time = game_start_time
            stage_score = 0

        # ===== 生成三角形 =====
        if game_mode == "practice":
            t = game_time
            if now - last_spawn_time > SPAWN_INTERVAL:
                if t < 10:
                    triangles.append(Triangle("left", "down"))
                    triangles.append(Triangle("right", "down"))
                elif t < 20:
                    idx = int(t // SPAWN_INTERVAL)
                    is_blue = (idx % 2 == 0)
                    d = "down" if is_blue else "up"
                    triangles.append(Triangle("left", d))
                    triangles.append(Triangle("right", d))
                else:
                    idx = int(t // SPAWN_INTERVAL)
                    if idx % 2 == 0:
                        triangles.append(Triangle("left", "down"))
                        triangles.append(Triangle("right", "up"))
                    else:
                        triangles.append(Triangle("left", "up"))
                        triangles.append(Triangle("right", "down"))
                last_spawn_time = now

        elif game_mode == "game" and now >= freeze_until:
            # 正式模式以分數決定小階段
            if stage_score < 20:
                phase = 0  # 全藍
            elif stage_score < 40:
                phase = 1  # 藍紅同步
            else:
                phase = 2  # 左右對拍

            spawn_interval = STAGE1_SPEED if stage_speed_round == 1 else STAGE2_SPEED

            if now - last_spawn_time > spawn_interval:
                if phase == 0:
                    triangles.append(Triangle("left", "down"))
                    triangles.append(Triangle("right", "down"))
                elif phase == 1:
                    is_blue = (int(game_time // SPAWN_INTERVAL) % 2 == 0)
                    d = "down" if is_blue else "up"
                    triangles.append(Triangle("left", d))
                    triangles.append(Triangle("right", d))
                else:
                    if int(game_time // SPAWN_INTERVAL) % 2 == 0:
                        triangles.append(Triangle("left", "down"))
                        triangles.append(Triangle("right", "up"))
                    else:
                        triangles.append(Triangle("left", "up"))
                        triangles.append(Triangle("right", "down"))
                last_spawn_time = now

        # ===== 更新三角形 =====
        hit_zone = 150
        for tri in triangles[:]:
            tri.update()
            tri.draw(screen)
            if tri.hit:
                continue
            in_zone = ((tri.side == "left" and tri.x < hit_zone) or
                       (tri.side == "right" and tri.x > WINDOW_W - hit_zone))
            if not in_zone:
                continue
            paddle = left_paddle if tri.side == "left" else right_paddle
            pressed = paddle.pressed
            if tri.direction == "down":
                if pressed:
                    score += 1
                    stage_score += 1
                    combo += 1
                    max_combo = max(max_combo, combo)
                    hit_sound.play()
                    tri.hit = True
                    tri.hit_time = time.time()
                else:
                    combo = 0
                    tri.remove_flag = True
            else:
                if pressed:
                    score -= 1
                    stage_score -= 1
                    combo = 0
                tri.remove_flag = True

        triangles = [tri for tri in triangles if not tri.remove_flag]

        left_paddle.draw(screen)
        right_paddle.draw(screen)


        # ===== 顯示 =====
        score_surf = font.render(f"Score: {score}", True, (255, 255, 255))
        screen.blit(score_surf, (20, 20))
        mode_text = "PRACTICE" if game_mode == "practice" else "GAME"
        mode_surf = font.render(mode_text, True, (255, 200, 0))
        screen.blit(mode_surf, (WINDOW_W - 200, 20))
        speed_surf = font.render(f"Speed: {spawn_interval:.2f}s", True, (255, 255, 255))
        screen.blit(speed_surf, (WINDOW_W - 200, 60))

        # ===== 正式模式輪次判斷 =====
        if game_mode == "game" and stage_score >= 60:
            stage_speed_round += 1

            if stage_speed_round > 2:
                game_state = "gameover"
            else:
                stage_score = 0
                game_start_time = now
                last_spawn_time = now

        # ================= GAME OVER 畫面 =================
        if game_state == "gameover":
            screen.fill((10, 10, 10))
            over = font.render("GAME OVER", True, (255, 50, 50))
            screen.blit(over, over.get_rect(center=(WINDOW_W // 2, WINDOW_H // 2 - 100)))

            final = font.render(f"Final Score: {score}", True, (255, 255, 255))
            screen.blit(final, final.get_rect(center=(WINDOW_W // 2, WINDOW_H // 2 - 30)))

            best = font.render(f"Max Combo: {max_combo}", True, (255, 255, 0))
            screen.blit(best, best.get_rect(center=(WINDOW_W // 2, WINDOW_H // 2 + 20)))

            restart_btn.draw(screen, font)
            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if restart_btn.is_clicked(event.pos):
                        game_state = "start"
            continue

        pygame.display.flip()

    # ===== 清理 =====
    cap.release()
    mdpp.clear()
    cv2.destroyAllWindows()
    pygame.quit()

if __name__ == "__main__":
    mp.freeze_support()
    main()




