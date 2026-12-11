"""把实验目录里的 raw_<cam>.avi（MJPEG）转成 <cam>.mp4（H.264，手机浏览器可直接播放）。
在 pi0.5 环境运行（需要 PyAV 的 libx264）：python transcode.py <实验目录>
转码成功后删除 raw_<cam>.avi（同内容的中间文件）。"""
import glob, os, sys
import av

d = sys.argv[1]
bad = []
for raw in sorted(glob.glob(os.path.join(d, "raw_*.avi"))):
    cam = os.path.basename(raw)[4:-4]
    out = os.path.join(d, f"{cam}.mp4")
    tmp = out + ".part.mp4"
    try:
        src = av.open(raw)
        vs = src.streams.video[0]
        dst = av.open(tmp, "w", options={"movflags": "faststart"})
        st = dst.add_stream("libx264", rate=10)
        st.width, st.height, st.pix_fmt = vs.codec_context.width, vs.codec_context.height, "yuv420p"
        st.options = {"crf": "28", "preset": "veryfast"}
        n = 0
        for fr in src.decode(vs):
            fr = fr.reformat(format="yuv420p")
            fr.pts = None
            for pk in st.encode(fr):
                dst.mux(pk)
            n += 1
        for pk in st.encode():
            dst.mux(pk)
        dst.close(); src.close()
        os.replace(tmp, out)
        os.remove(raw)
        print(cam, n, "frames ->", out)
    except Exception as e:
        bad.append(f"{cam}: {e}")
if bad:
    print("FAILED", bad); sys.exit(1)
