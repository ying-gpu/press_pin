import multiprocessing as mp
import threading
import cv2
import mediapipe as mp_global
import tkinter as tk
import time
from mediapipe.python.solutions import hands as mp_hand
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk
import pygame
import numpy as np
import sys
import os

pygame.mixer.init()

# region global變量

global frame_no     
global score
global status
global time_out, last_play_time
global tip_x, tip_y, tip_p, tip_p0
global clap_no, clap
global begin, begin_time
global dis_fingers
global level
global level_text
global thumb_flip_state

thumb_flip_state = 0
level_text = "_0"
level = 0
dis_fingers=0
time_out=0
begin=0
begin_time=0 
clap_no=0
clap=0
score=0
item=4
tip_x = np.zeros((10, item))
tip_y = np.zeros((10, item))
array = np.zeros(10)
array1 = np.zeros(10)
rep=3
tip_p = np.zeros((10, rep))
last_play_time=0
frame_no=0

status=-1    #-1是遊戲開始前    0是出題了    1是有抓到筆       2是成功了 ...
# endregion

def dis(k1, k2):      #兩點距離函數
    d=pow(((k1[1]-k2[1])*(k1[1]-k2[1])+(k1[0]-k2[0])*(k1[0]-k2[0])), .5)
    return d

def mp_worker(input_q, output_q, model_path):
    """
    input_q: receives (frame_id, rgb_numpy)
    output_q: puts serialized dict
    """
    try:
        # 用子 process 的 mediapipe (import 名稱與主進程不同名以免混淆)
        BaseOptions = mp_global.tasks.BaseOptions
        HandLandmarker = mp_global.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp_global.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp_global.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=2
        )

        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                item = input_q.get()
                if item is None:
                    # 終止訊號
                    break
                frame_id, rgb = item
                try:
                    mp_image = mp_global.Image(image_format=mp_global.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect(mp_image)

                    serial = {"frame": frame_id, "handedness": [], "landmarks": []}
                    # serial handedness
                    for cat in result.handedness:
                        try:
                            serial["handedness"].append(str(cat[0].category_name))
                        except:
                            serial["handedness"].append("Unknown")
                    # serial landmarks
                    for lh in result.hand_landmarks:
                        pts = []
                        for lm in lh:
                            # normalized coordinates
                            pts.append((float(lm.x), float(lm.y)))
                        serial["landmarks"].append(pts)

                    output_q.put(serial)
                except Exception as e:
                    # 出錯時回傳空結果（以避免阻塞）
                    output_q.put({"frame": frame_id, "handedness": [], "landmarks": []})
    except Exception as e:
        # 初始化失敗，將錯誤字串回傳以便主程式偵測
        output_q.put({"frame": -1, "error": str(e)})

# ---------------------------
# 主程式會使用這個變數接收最新的偵測結果
# ---------------------------
latest_result = None
latest_result_lock = threading.Lock()

# result listener thread: 不斷從 output_q 拿結果，更新 latest_result
def result_listener(output_q, stop_event):
    global latest_result
    while not stop_event.is_set():
        try:
            res = output_q.get(timeout=0.1)
        except Exception:
            continue
        if res is None:
            continue
        # 若是 error 訊息，也放到 latest_result 讓主程式可偵測
        with latest_result_lock:
            latest_result = res

def mainwindow():
    start = time.time()
    global score
    global time_out, last_play_time
    global frame_no
    global clap_no, clap
    global status
    global begin, begin_time
    global dis_fingers
    global latest_result
    global level
    global level_text
    global thumb_flip_state

    # region 讀影像

    frame_no = frame_no + 1

    ret, frame = cap.read()

    if not ret:
        print("攝影機讀取失敗")
        window.after(10, mainwindow)
        return

    #把 RGB 影像送到 input_q
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        if not input_q.full():
            # 傳拷貝以避免共享記憶體問題
            input_q.put((frame_no, rgb_frame.copy()))
    except Exception as e:
        # 若 queue 發生問題，繼續執行（不阻擋 GUI）
        print("input_q.put 錯誤:", e)

    # endregion

    if status==-1 and time_out==1 and score>0:
        score=score-1
        if score==0:
            time_out=0
            begin=0
            clap_no=0
    if status==-1 and clap_no>=2:
        score=score+1
        if score>5:
            clap_no=0
            status=0
            begin_time=time.time()
            begin=1
            score=6

    target_path='.\pic\p'+str(score)+ level_text+'.png'
    #region show 動畫
    try:
        frame1 = Image.open(target_path)
        imgtk1 = ImageTk.PhotoImage(image=frame1)  # 將PIL影像轉換為Tkinter的PhotoImage
        video1.imgtk1 = imgtk1
        video1.configure(image=imgtk1)
    except Exception as e:
        # 若找不到圖片，忽略
        pass

    use_result = None
    with latest_result_lock:
        if latest_result is not None:
            use_result = latest_result.copy() if isinstance(latest_result, dict) else latest_result
    #endregion

    #region 若 worker 回傳錯誤訊息（key "error"），印出並視為無偵測
    if isinstance(use_result, dict) and use_result.get("error"):
        print("Worker error:", use_result.get("error"))
        use_result = None
    #endregion

    #region mediappipe???
    if use_result and len(use_result.get("landmarks", [])) > 0:
        frame.flags.writeable = False
        frame = cv2.flip(frame, 1)

        try:
            hand_info = []
            hand_value_x = []
            hand_value_y = []

            for i, pts in enumerate(use_result["landmarks"]):
                # pts: list of (x,y) normalized floats
                hd = use_result["handedness"][i] if i < len(use_result.get("handedness", [])) else "Right"
                hand_info.append(hd)
                # protect indices if malformed
                def safe_get(idx):
                    if idx < len(pts):
                        return pts[idx][0], pts[idx][1]
                    else:
                        return 0.0, 0.0
                tx, ty = safe_get(4)
                ix, iy = safe_get(8)
                mx, my = safe_get(12)
                rx, ry = safe_get(16)
                lx, ly = safe_get(20)
                hand_value_x.append({"thumb":tx, "index":ix, "middle":mx, "ring":rx,"little":lx})
                hand_value_y.append({"thumb":ty, "index":iy, "middle":my, "ring":ry,"little":ly})

            if len(set(hand_info)) == 2:
                for i, h in enumerate(hand_info):
                    if h == "Right":
                        tip_x[4, 0] = hand_value_x[i]["thumb"]
                        tip_x[3, 0] = hand_value_x[i]["index"]
                        tip_x[2, 0]  = hand_value_x[i]["middle"]
                        tip_x[1, 0] = hand_value_x[i]["ring"]
                        tip_x[0, 0] = hand_value_x[i]["little"]
                        tip_y[4, 0] = hand_value_y[i]["thumb"]
                        tip_y[3, 0] = hand_value_y[i]["index"]
                        tip_y[2, 0]  = hand_value_y[i]["middle"]
                        tip_y[1, 0] = hand_value_y[i]["ring"]
                        tip_y[0, 0] = hand_value_y[i]["little"]
                    elif h == "Left":
                        tip_x[5, 0] = hand_value_x[i]["thumb"]
                        tip_x[6, 0] = hand_value_x[i]["index"]
                        tip_x[7, 0] = hand_value_x[i]["middle"]
                        tip_x[8, 0] = hand_value_x[i]["ring"]
                        tip_x[9, 0] = hand_value_x[i]["little"]
                        tip_y[5, 0] = hand_value_y[i]["thumb"]
                        tip_y[6, 0] = hand_value_y[i]["index"]
                        tip_y[7, 0] = hand_value_y[i]["middle"]
                        tip_y[8, 0] = hand_value_y[i]["ring"]
                        tip_y[9, 0] = hand_value_y[i]["little"]

                if status==1 and score>=10 and (tip_y[3, 0]-tip_y[4, 0])<0.1 and score<13:  
                    score=score+1
                if status==1 and score==9 and (tip_y[3, 0]-tip_y[4, 0])>.15:
                    score=score+1
                if level == 0 and status==1 and score>=6 and score<9 and (tip_y[0, 0]<tip_y[4, 0]):
                    score=score+1
                if level == 1 and status == 1 and score >= 6 and score < 9:
                    thumb_dir = tip_y[4,0] - tip_y[2,0]
                    # 等待拇指「向上」
                    if thumb_flip_state == 0:
                            if thumb_dir < -0.05:   # 閾值可調
                                thumb_flip_state = 1
                    # 已向上，等待「向下」
                    elif thumb_flip_state == 1:
                        if thumb_dir > 0.05:
                            score += 1
                            thumb_flip_state = 0

                if status==0:
                    if (time.time()-begin_time)>100 and begin==1:
                        time_out=1
                        status=-1
                    #是否抓筆
                    dis_fingers=0   
                    if tip_y[0, 0]<tip_y[4, 0]:
                        status=1
                        score=6

                dis_sum=0
                for i in range(5):
                    dis_sum=dis_sum+abs(tip_x[i, 0]-tip_x[i+5, 0])

                if dis_sum<1 and clap==0:
                    clap_no=clap_no+1
                    clap=1
                else:
                    clap=0

                t=score
                displace=str(t)
                try:
                    label02_var.set(displace)
                except:
                    pass

                time_now=time.time()

                
                if score==13:
                    score=0
                    status=-1
                    dis_sum=0
                    level +=1
                    clap_no=0
                    if level == 1:
                        level_text = "_1"
                    if level > 1:
                        level = 1

            # show camera frame (RGB)
            frame2 = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame2)
            imgtk = ImageTk.PhotoImage(image=img)
            video.imgtk = imgtk
            video.configure(image=imgtk)

        except Exception as e:
            print("無法獲取關鍵點", e)
    else:
        # 未偵測到手或沒有結果
        # 把 camera 畫面更新到 GUI（翻轉以符合原本畫面）
        try:
            frame2 = cv2.flip(frame, 1)
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
            img2 = Image.fromarray(frame2)
            imgtk2 = ImageTk.PhotoImage(image=img2)
            video.imgtk = imgtk2
            video.configure(image=imgtk2)
        except:
            print('Not detected')
            pass

    #endregion

    window.after(1, mainwindow)  # 繼續呼叫

#region 安全關閉：會把 None 傳給 input_q，停止 thread 與 process
def on_closing():
    try:
        stop_event.set()
    except:
        pass
    try:
        if input_q:
            input_q.put(None)
    except:
        pass
    try:
        time.sleep(0.1)
        if worker_proc.is_alive():
            worker_proc.terminate()
            worker_proc.join(timeout=1)
    except Exception as e:
        print('結束 worker 時發生錯誤', e)
    try:
        cap.release()
    except:
        pass
    try:
        window.destroy()
    except:
        pass
    # 不呼叫 sys.exit() 讓 Python 正常結束
#endregion

#region 主程式啟動（放在 main guard）
if __name__ == "__main__":
    # 在 Windows 上使用 spawn 開啟 process 較安全
    try:
        mp.set_start_method('spawn', force=False)
    except Exception:
        pass

    # camera 初始化
    cap = cv2.VideoCapture(0)

    # model 路徑（請確保 hand_landmarker.task 在同一資料夾）
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print("警告: 找不到模型檔 hand_landmarker.task，請確認檔案位置。")

    # 建立 queues 與 process
    input_q = mp.Queue(maxsize=2)
    output_q = mp.Queue(maxsize=4)
    worker_proc = mp.Process(target=mp_worker, args=(input_q, output_q, model_path), daemon=True)
    worker_proc.start()

    # threading: 啟動 listener thread (daemon)
    stop_event = threading.Event()
    listener = threading.Thread(target=result_listener, args=(output_q, stop_event), daemon=True)
    listener.start()
#endregion

    # region 初始化 GUI
    pnf=''
    global ratio_max
    global ratio_min
    global ratio_max_30
    global ratio_min_30
    ratio_max_30=0
    ratio_min_30=9999
    ratio_max=0
    ratio_min=9999

    window = tk.Tk()
    window.title('GUI')
    window.geometry('1920x1080+0+0')
    window.resizable(False, False)

    video = tk.Label(window, width=640, height=480)
    video = tk.Label(window, width=1024, height=768)
    video.place(x = 448, y = 380)

    video1 = tk.Label(window, width=1416, height=900)
    video1.place(x = 252, y = 20)

    label02_var = tk.StringVar()
    label02_var.set("0")
    label02 = tk.Label(window, textvariable = label02_var, font = ('Arial', 30))
    label02.place(x=920+460, y=650)

    test1 = tk.Button(text="Start Button",command=mainwindow)
    test1.place(x = 120, y = 800)

    window.protocol("WM_DELETE_WINDOW", on_closing)
    window.mainloop()
    # endregion

    #region 結束後清理
    try:
        stop_event.set()
    except:
        pass
    try:
        input_q.put(None)
    except:
        pass
    try:
        worker_proc.join(timeout=1)
    except:
        pass
    try:
        cap.release()
    except:
        pass
    # endregion