#!/usr/bin/env python3
"""只读网页：实时查看 3 个相机画面和双臂关节状态。不发布任何话题，不会让机械臂动。

运行（系统 ROS2，不进 conda）：
  source /opt/ros/humble/setup.bash
  python3 camera_webui.py [--port 8765] [--fps 5] [--host 0.0.0.0]
浏览器打开 http://<这台机器的 IP>:8765 （本机 http://127.0.0.1:8765）
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState

CAMS = ("left", "middle", "right")

PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboSyn 相机</title>
<style>
:root{--bg:#111;--fg:#eee;--mut:#999;--card:#1c1c1c;--warn:#f0a020}
body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
header{padding:10px 16px;display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
h1{font-size:17px;margin:0}.mut{color:var(--mut)}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;padding:0 16px}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border-radius:8px;padding:8px}
.card img{width:100%;display:block;border-radius:4px;background:#000;aspect-ratio:4/3;object-fit:contain}
.cap{display:flex;justify-content:space-between;margin-top:6px}
table{border-collapse:collapse;margin:12px 16px;font-variant-numeric:tabular-nums}
td,th{padding:3px 10px;text-align:right;border-bottom:1px solid #333}th{color:var(--mut);font-weight:500}
td:first-child,th:first-child{text-align:left}.stale{color:var(--warn)}
</style></head><body>
<header><h1>RoboSyn 相机（只读）</h1><span class="mut">左腕 · 中间（模型的顶部相机）· 右腕</span></header>
<div class="grid">
""" + "".join(f"""<div class="card"><img src="/stream/{c}" alt="{c}">
<div class="cap"><b>{n}</b><span class="mut" id="info_{c}">…</span></div></div>
""" for c, n in zip(CAMS, ("左腕 left", "中间 middle", "右腕 right"))) + """</div>
<table id="js"><tr><th></th><th>j1</th><th>j2</th><th>j3</th><th>j4</th><th>j5</th><th>j6</th><th>夹爪 m</th><th>更新</th></tr>
<tr id="L"><td>左臂</td></tr><tr id="R"><td>右臂</td></tr></table>
<script>
async function tick(){
  try{
    const s=await (await fetch('/state')).json();
    for(const c of ["left","middle","right"]){
      const i=s.cams[c], el=document.getElementById('info_'+c);
      if(!i){el.textContent='没有画面';el.className='stale';continue}
      el.textContent=`${i.w}x${i.h} · ${i.fps.toFixed(1)} fps · ${i.age.toFixed(1)} s 前`;
      el.className=i.age>1?'stale':'mut';
    }
    for(const [id,k] of [["L","left"],["R","right"]]){
      const a=s.arms[k], row=document.getElementById(id);
      row.innerHTML='<td>'+(id=="L"?"左臂":"右臂")+'</td>'+(a?a.pos.map((v,j)=>'<td>'+v.toFixed(j==6?4:3)+'</td>').join('')
        +'<td class="'+(a.age>1?'stale':'mut')+'">'+a.age.toFixed(1)+' s</td>':'<td colspan=8 class="stale">没有数据</td>');
    }
  }catch(e){}
}
setInterval(tick,500);tick();
</script></body></html>"""


class Hub(Node):
    def __init__(self, fps, quality):
        super().__init__("robosyn_camera_webui")
        self.bridge = CvBridge()
        self.period = 1.0 / fps
        self.quality = quality
        self.lock = threading.Lock()
        self.jpeg = {}
        self.cam = {}
        self.arm = {}
        for c in CAMS:
            self.create_subscription(Image, f"/dualpiper/{c}_camera/color/image_raw",
                                     lambda m, c=c: self.on_img(m, c), 1)
        for k in ("left", "right"):
            self.create_subscription(JointState, f"/joint_states_{k}", lambda m, k=k: self.on_js(m, k), 1)

    def on_img(self, msg, c):
        now = time.time()
        info = self.cam.get(c, {"t": 0, "n": 0, "t0": now})
        info["n"] += 1
        if now - info.get("t_enc", 0) >= self.period:
            img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                with self.lock:
                    self.jpeg[c] = buf.tobytes()
                info["t_enc"] = now
            info["w"], info["h"] = msg.width, msg.height
        info["t"] = now
        self.cam[c] = info

    def on_js(self, msg, k):
        self.arm[k] = {"pos": [float(x) for x in msg.position[:7]], "t": time.time()}

    def state(self):
        now = time.time()
        cams = {}
        for c, i in self.cam.items():
            span = max(now - i["t0"], 1e-3)
            cams[c] = {"w": i.get("w", 0), "h": i.get("h", 0), "fps": i["n"] / span, "age": now - i["t"]}
        arms = {k: {"pos": a["pos"], "age": now - a["t"]} for k, a in self.arm.items()}
        return {"cams": cams, "arms": arms}


def make_handler(hub, fps):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/state":
                body = json.dumps(hub.state()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/stream/") and self.path[8:] in CAMS:
                c = self.path[8:]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                try:
                    while True:
                        with hub.lock:
                            j = hub.jpeg.get(c)
                        if j is not None and j is not last:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                            last = j
                        time.sleep(1.0 / fps)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fps", type=float, default=5.0, help="网页刷新帧率（降低可省网络带宽）")
    ap.add_argument("--quality", type=int, default=70)
    a = ap.parse_args()
    rclpy.init()
    hub = Hub(a.fps, a.quality)
    threading.Thread(target=rclpy.spin, args=(hub,), daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(hub, a.fps))
    srv.daemon_threads = True
    print(f"camera web UI on http://{a.host}:{a.port}  (fps {a.fps})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        hub.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
