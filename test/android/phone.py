"""Exercise an offline file in an isolated 4, 6 or 8 GiB Android virtual device.

The Downloads folder, Wi-Fi and airplane-mode settings here are those of a
named disposable AVD only. USB handsets and personal profiles are off limits.
"""
from pathlib import Path
import os,json,re,subprocess as sp,sys,time,signal,hashlib
import xml.etree.ElementTree as ET
root=Path(__file__).resolve().parents[2]
os.chdir(root)
dest=root/".cache/android"
dest.mkdir(parents=True,exist_ok=True)
assert Path(os.environ["ANDROID_AVD_HOME"]).resolve()==(dest/"avd").resolve()
assert os.environ["ANDROID_SERIAL"]=="emulator-5574"
size=os.environ.get("PICO_MODEL","4B")
assert size in ("4B","9B")
proof=json.loads((root/".cache"/size/"integrity.json").read_bytes())
original=root/"dist"/proof["file"]
assert original.name==f"Pico-Pro-{size}.html"
mode=sys.argv[1] if len(sys.argv)>1 else "local"
assert mode=="local"
def run(args,timeout=24,**kw):
    return sp.check_output(args,timeout=timeout,**kw)
def adb(*args,timeout=24,binary=False):
    data=run(["adb","-P","5057","-s","emulator-5574",*args],timeout=timeout)
    return data if binary else data.decode().strip()
def shell(*args,**kw):return adb("shell",*args,**kw)
def capture(stem):
    (dest/(stem+".png")).write_bytes(adb("exec-out","screencap","-p",binary=True))
def view(stem):
    s=adb("exec-out","uiautomator","dump","/dev/tty",timeout=15)
    xml=s[s.index("<?xml"):s.index("</hierarchy>")+12]
    (dest/(stem+".xml")).write_text(xml)
    return [n.attrib for n in ET.fromstring(xml).iter("node")]
def named(rows,pattern):
    return next((r for r in rows if re.fullmatch(pattern,r.get("text",""),re.I) or re.fullmatch(pattern,r.get("content-desc",""),re.I)),None)
def tap(row):
    assert row and row["enabled"]=="true"
    a,b,c,d=map(int,re.findall(r"\d+",row["bounds"]))
    assert 0<=(a+c)//2<1080 and 0<=(b+d)//2<2400
    print("Selected",row.get("text") or row["content-desc"],flush=True)
    shell("input","tap",str((a+c)//2),str((b+d)//2))
def require_device():
    name=adb("emu","avd","name").splitlines()[0].strip()
    if name!="PicoProPixel":raise RuntimeError("Not the disposable Pixel test device")
def local():
    require_device()
    shell("cmd","connectivity","airplane-mode","enable")
    shell("svc","wifi","disable")
    assert shell("settings","get","global","airplane_mode_on")=="1"
    assert not adb("reverse","--list")
    print("Guest airplane mode",shell("cmd","connectivity","airplane-mode"),"Wi-Fi",shell("cmd","wifi","status").splitlines()[0],flush=True)
    target="/sdcard/Download/"+original.name
    # A previous test may have transferred the entire multi-gigabyte file.
    # Reuse it only on the owned AVD and only after checking its full digest.
    existing=shell("if test -f "+target+"; then stat -c %s "+target+"; fi")
    if existing==str(proof["fileBytes"]) and shell("sha256sum",target,timeout=150).split()[0]==proof["fileSHA256"]:
        print("Reusing the verified local AVD file",original.name,flush=True)
    else:
        adb("push","-Z",str(original),target,timeout=300)
    assert shell("sha256sum",target,timeout=150).split()[0]==proof["fileSHA256"]
    print("Device file hash verified",proof["fileSHA256"],flush=True)
    sp.run(["bash","test/android/browser.sh","local"],check=True,timeout=60)
    # Use the system document browser, which grants the one-file read permission.
    time.sleep(2)
    first=view("first")
    decline=named(first,"No thanks")
    if decline and decline["package"]=="com.android.chrome":
        tap(decline)
        assert not named(view("dismissed"),"No thanks")
    print(shell("am","start","-W","-a","android.intent.action.VIEW","-d",
                "content://com.android.externalstorage.documents/document/primary%3ADownload",
                "-t","vnd.android.document/directory")[:300],flush=True)
    rows=view("files")
    file=named(rows,re.escape(original.stem)+r"(\.html)?")
    if not file:
        downloads=named(rows,"Downloads?")
        if downloads:
            tap(downloads);rows=view("downloads");file=named(rows,re.escape(original.stem)+r"(\.html)?")
    capture("files")
    if not file:raise RuntimeError("No matching file displayed. Inspect files.xml.")
    open_in_chrome(file)
    sp.run(["node","test/android/disk.mjs",".cache/android/local-"+size],check=True,timeout=440)
    capture("local-reply")
    require_device()
    assert shell("settings","get","global","airplane_mode_on")=="1"
def open_in_chrome(file):
    tap(file)
    rows=view("open")
    capture("open")
    # Chrome may already be the default handler on subsequent cold boots.
    if not any(r["package"]=="com.android.chrome" for r in rows):
        if not named(rows,"Open with Chrome"):
            chrome=named(rows,"Chrome")
            if not chrome:raise RuntimeError("No Chrome choice in the file chooser.")
            tap(chrome);rows=view("choice")
        once=named(rows,"Just once|Only once")
        if once:tap(once)
def interrupted(*_):raise SystemExit(143)
signal.signal(signal.SIGTERM,interrupted)
with (dest/"boot.log").open("w") as log:
    # Finish starting the private server before the first boot-status poll.
    sp.run(["adb","-P","5057","start-server"],check=True,timeout=12)
    proc=sp.Popen(["bash","test/android/boot.sh"],stdout=log,stderr=sp.STDOUT)
    own=False
    try:
        # Wait only for this AVD, with a bounded boot and an early exit on failure.
        for i in range(90):
            if proc.poll() is not None:raise RuntimeError("AVD exited. Check boot.log.")
            try:
                if shell("getprop","sys.boot_completed",timeout=4)=="1":break
            except (sp.CalledProcessError,sp.TimeoutExpired):pass
            time.sleep(1)
        else:raise TimeoutError("Android boot did not complete")
        require_device();own=True
        details=dict(configuredMiB=int(os.getenv("PICO_GUEST_MIB","4096")),android=shell("getprop","ro.build.version.release"),
                     api=shell("getprop","ro.build.version.sdk"),
                     resolution=shell("wm","size"),density=shell("wm","density"),
                     memory=shell("cat","/proc/meminfo").splitlines()[0],
                     abi=shell("getprop","ro.product.cpu.abi"),
                     chrome=next(s.strip() for s in shell("dumpsys","package","com.android.chrome").splitlines() if "versionName=" in s))
        (dest/"device.json").write_text(json.dumps(details,indent=2)+"\n")
        print(details,flush=True)
        assert "1080x2400" in details["resolution"]
        local()
    except Exception:
        if own:
            try:capture("halted")
            except Exception:pass
        raise
    finally:
        if own and proc.poll() is None:
            try:
                require_device()
                adb("emu","kill",timeout=12)
            except Exception:pass
        if proc.poll() is None:
            if not own:proc.terminate()
            try:proc.wait(timeout=4)
            except sp.TimeoutExpired:
                proc.terminate();proc.wait(timeout=4)
        sp.run(["adb","-P","5057","kill-server"],timeout=10)

