"""
FairStrike - src/camera/camera_probe.py
STANDALONE camera root-cause probe. It imports NOTHING from the FairStrike project, so it cannot be
affected by FairStrike code. It runs the same raw OpenCV test in different situations and prints a table:

  A  fresh process, main thread,   MSMF hardware transforms OFF   (same as the one-liner that worked)
  B  fresh process, worker thread, MSMF hardware transforms OFF
  C  fresh process, main thread,   OpenCV default environment
  D  THIS process (inside Streamlit when run with streamlit), index only
  E  THIS process, but camera 0 is opened and released first (like the FairStrike scan)

Comparing the rows shows whether the failure comes from the thread, the environment variable, the
Streamlit process itself, or the order of opening cameras.

Usage (Windows, project root, .venv active, Windows Camera app closed, DroidCam client connected):
  python src/camera/camera_probe.py --index 1
  python -m streamlit run src/camera/camera_probe.py

It only opens/reads/releases cameras and lists running process names (read-only). No network access,
no downloads, no credentials. This diagnostic is separate from the main application pipeline.
"""

import json
import os
import sys
import threading
import time

HW_VARIABLE = "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"


def _arg(name, default=None):
    if name in sys.argv:
        position = sys.argv.index(name)
        if position + 1 < len(sys.argv):
            return sys.argv[position + 1]
    return default


# The environment variable must be set BEFORE OpenCV is imported.
if "--raw" in sys.argv:
    if _arg("--hw", "0") == "unset":
        os.environ.pop(HW_VARIABLE, None)
    else:
        os.environ[HW_VARIABLE] = _arg("--hw", "0")
else:
    os.environ.setdefault(HW_VARIABLE, "0")  # same as FairStrike does


BACKENDS = {"msmf": "CAP_MSMF", "directshow": "CAP_DSHOW", "default": "CAP_ANY"}


def raw_probe(index, backend_name, open_zero_first=False, attempts=15, delay=0.2):
    """Open a camera, read frames, release. Returns a dict (never raises)."""
    import cv2

    api = getattr(cv2, BACKENDS[backend_name])
    result = {
        "opened": False, "first_read": False, "frame": False, "shape": "-", "reads": 0, "seconds": 0.0,
        "thread": threading.current_thread().name, "hw_env": os.environ.get(HW_VARIABLE), "cv2": cv2.__version__,
        "error": "",
    }
    started = time.perf_counter()
    try:
        if open_zero_first:
            zero = cv2.VideoCapture(0, api)
            zero.read()
            zero.release()
        capture = cv2.VideoCapture(index, api)
        try:
            result["opened"] = bool(capture.isOpened())
            if result["opened"]:
                for number in range(1, attempts + 1):
                    ok, frame = capture.read()
                    result["reads"] = number
                    if number == 1:
                        result["first_read"] = bool(ok)
                    if ok and frame is not None and frame.size:
                        result["frame"], result["shape"] = True, "x".join(str(v) for v in frame.shape[1::-1])
                        break
                    time.sleep(delay)
        finally:
            capture.release()
    except Exception as error:  # report the exact exception type and text
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def _in_thread(function, *args):
    holder = {}
    worker = threading.Thread(target=lambda: holder.update(function(*args)), name="worker-thread")
    worker.start()
    worker.join()
    return holder


def run_child(index, backend, hw, thread=False, zero_first=False):
    """Run raw_probe in a FRESH python process and capture its JSON result and OpenCV messages (stderr)."""
    import subprocess

    command = [sys.executable, os.path.abspath(__file__), "--raw", "--index", str(index),
               "--backend", backend, "--hw", hw]
    if thread:
        command.append("--thread")
    if zero_first:
        command.append("--zero-first")
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=90)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}, ""
    try:
        data = json.loads(done.stdout.strip().splitlines()[-1])
    except Exception:
        data = {"error": "No result from child process: " + done.stdout.strip()[-200:]}
    return data, done.stderr.strip()


def collect_rows(index, backend):
    rows = []
    for label, kwargs in (
        ("A fresh process, main thread, HW transforms off", dict(hw="0")),
        ("B fresh process, worker thread, HW transforms off", dict(hw="0", thread=True)),
        ("C fresh process, main thread, default environment", dict(hw="unset")),
    ):
        data, messages = run_child(index, backend, **kwargs)
        rows.append((label, data, messages))
    for label, zero_first in (("D THIS process, index only", False), ("E THIS process, camera 0 opened first", True)):
        rows.append((label, raw_probe(index, backend, zero_first), "(OpenCV messages of this process appear in the terminal)"))
    return rows


def verdict(rows):
    ok = {label[0]: bool(data.get("frame")) for label, data, _ in rows}
    if ok.get("A") and not ok.get("D"):
        reason = ("The camera works in a FRESH process but NOT inside this process. "
                  "The problem is the long-running process state, not the camera or the driver.")
        if ok.get("A") and not ok.get("B"):
            reason = "A works but B (worker thread) fails: the problem is camera access from a non-main thread."
        return reason
    if not ok.get("A") and not ok.get("C"):
        return "No row received a frame: the device is busy, disconnected or the phone app is not streaming."
    if ok.get("D") and not ok.get("E"):
        return "Opening camera 0 first breaks camera 1 in this process: the scan order matters."
    if all(ok.values()):
        return "Every row received a frame. The probe itself is fine, so the FairStrike app logic must be compared (send its files)."
    return "Mixed result. Compare the rows: " + ", ".join(f"{k}={'frame' if v else 'no frame'}" for k, v in ok.items())


def other_processes():
    """Read-only list of running processes that could hold a camera (Windows 'tasklist')."""
    if os.name != "nt":
        return ["(process list is only available on Windows)"]
    import subprocess

    try:
        text = subprocess.run(["tasklist"], capture_output=True, text=True, timeout=20).stdout
    except Exception as error:
        return [f"tasklist failed: {type(error).__name__}"]
    keys = ("python", "droidcam", "windowscamera", "obs", "teams", "zoom", "skype", "camera")
    return [line.split()[0] + " " + line.split()[1] for line in text.splitlines()[3:]
            if line.strip() and any(k in line.lower() for k in keys)]


def format_rows(rows):
    lines = []
    for label, data, messages in rows:
        lines.append(f"{label}\n    opened={data.get('opened')} first_read={data.get('first_read')} "
                     f"frame={data.get('frame')} size={data.get('shape')} reads={data.get('reads')} "
                     f"seconds={data.get('seconds')} thread={data.get('thread')} hw_env={data.get('hw_env')}")
        if data.get("error"):
            lines.append(f"    error: {data['error']}")
        if messages:
            lines.append("    OpenCV messages: " + messages.replace("\n", " | ")[:600])
    return "\n".join(lines)


def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="Camera probe", layout="wide")
    st.title("FairStrike camera probe (standalone)")
    st.caption("Close the Windows Camera app first. Rows A-C run in fresh processes, D-E run inside THIS Streamlit process.")
    index = int(st.number_input("Camera index", 0, 10, 1))
    backend = st.selectbox("Backend", list(BACKENDS), index=0)
    if st.button("Run probe"):
        with st.spinner("Running the probe (can take up to a minute)..."):
            rows = collect_rows(index, backend)
        st.table([{"Row": label, "Opened": d.get("opened"), "First read": d.get("first_read"), "Frame": d.get("frame"),
                   "Size": d.get("shape"), "Reads": d.get("reads"), "Seconds": d.get("seconds"),
                   "Thread": d.get("thread"), "Error": d.get("error", "")} for label, d, _ in rows])
        for label, _, messages in rows[:3]:
            if messages:
                st.code(f"{label}\n{messages}")
        st.info(verdict(rows))
        st.write("Running processes that could hold a camera (a listed app is only a possible holder):")
        st.code("\n".join(other_processes()) or "none found")


def main():
    if "--raw" in sys.argv:
        function = raw_probe
        args = (int(_arg("--index", "1")), _arg("--backend", "msmf"), "--zero-first" in sys.argv)
        print(json.dumps(_in_thread(function, *args) if "--thread" in sys.argv else function(*args)))
        return
    index, backend = int(_arg("--index", "1")), _arg("--backend", "msmf")
    rows = collect_rows(index, backend)
    print(f"Camera probe: index {index}, backend {backend}\n")
    print(format_rows(rows))
    print("\nVERDICT:", verdict(rows))
    print("\nProcesses that could hold a camera (possible holders only):")
    print("\n".join(other_processes()) or "none found")


_inside_streamlit = False
if "streamlit" in sys.modules and "--raw" not in sys.argv:  # already imported only when started by Streamlit
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        _inside_streamlit = get_script_run_ctx() is not None
    except Exception:
        _inside_streamlit = False

if _inside_streamlit:
    run_streamlit()
elif __name__ == "__main__":
    main()
