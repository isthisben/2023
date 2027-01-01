"""Run one Python test per isolated WebAssembly instance, with no guest
network or host environment. Only a read-only copy of the bundled Python
standard library is visible to the guest. Never execute completions on the host.
"""
import hashlib
from pathlib import Path, PurePosixPath
import json
import re
import sys
import threading
import time
import urllib.request
from zipfile import ZipFile
import wasmtime as wasm

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/".cache"
URL = "https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.3/python-3.15.3-wasi_sdk-33.zip"
DIGEST = "5c16423350e8ea3fc91d197ba17a3bff79e3ff17e4378c8e47f8f69be277ae09"
FUEL = 5_000_000_000
TIMEOUT = 8.0
LIMIT = 192 << 20

def runtime():
    CACHE.mkdir(exist_ok=True)
    file=CACHE/"python-wasi.zip"
    if not file.exists():
        with urllib.request.urlopen(URL,timeout=90) as r:
            data=r.read(32<<20)
        if hashlib.sha256(data).hexdigest()!=DIGEST:
            raise ValueError("Invalid CPython WASI archive")
        file.write_bytes(data)
    if hashlib.sha256(file.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Incorrect CPython WASI checksum")
    return file


def code_only(text):
    """The first fenced block, or the bare response. Never edit the code."""
    opening=re.compile(r"(?m)^[ \t]*\x60{3}([^\x60\r\n]*)\r?\n")
    closing=re.compile(r"(?m)^[ \t]*\x60{3}[ \t]*\r?$")
    pos=0
    while fence:=opening.search(text,pos):
        end=closing.search(text,fence.end())
        if fence[1].strip().lower() in ("python","py","python3",""):
            return text[fence.end():end.start() if end else len(text)]
        if not end:break
        pos=end.end()
    return text


class PythonWASI:
    def __init__(self):
        cfg=wasm.Config()
        cfg.consume_fuel=True
        cfg.epoch_interruption=True
        cfg.parallel_compilation=False
        self.engine=wasm.Engine(cfg)
        # One fresh, private standard-library tree per grading session.
        import tempfile
        self.tmp=tempfile.TemporaryDirectory(dir=CACHE)
        self.lib=Path(self.tmp.name)
        with ZipFile(runtime()) as archive:
            for name in archive.namelist():
                if not name.startswith("lib/python3.15/") or not name.endswith(".py"):
                    continue
                path=PurePosixPath(name)
                assert ".." not in path.parts and not path.is_absolute()
                dest=self.lib/path
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(archive.read(name))
            self.module=wasm.Module(self.engine,archive.read("python.wasm"))
        self.linker=wasm.Linker(self.engine)
        self.linker.define_wasi()

    def close(self):
        self.linker.close()
        self.module.close()
        self.engine.close()
        self.tmp.cleanup()

    def run(self,program):
        if len(program.encode("utf-8"))>120000:
            return dict(passed=False,kind="overlong")
        store=wasm.Store(self.engine)
        store.set_limits(memory_size=LIMIT,instances=2,memories=1,tables=10,table_elements=100000)
        store.set_fuel(FUEL)
        store.set_epoch_deadline(1)
        wasi=wasm.WasiConfig()
        wasi.preopen_dir(str(self.lib),"/py",fs_mutable=False)
        wasi.argv=["python","-S","-B","-P","-X","utf8","-c",program]
        wasi.env=[("PYTHONHOME","/py"),("PYTHONHASHSEED","0")]
        out,err=bytearray(),bytearray()
        def receiver(target,chunk):
            if len(target)+len(chunk)>32768:
                return -1
            target.extend(chunk)
            return len(chunk)
        wasi.stdout_custom=lambda data:receiver(out,data)
        wasi.stderr_custom=lambda data:receiver(err,data)
        store.set_wasi(wasi)
        started=time.monotonic()
        timer=threading.Timer(TIMEOUT,self.engine.increment_epoch)
        timer.daemon=True
        timer.start()
        passed=False
        try:
            guest=self.linker.instantiate(store,self.module)
            try:
                guest.exports(store)["_start"](store)
                code=0
            except wasm.ExitTrap as exc:
                code=exc.code
            passed=code==0 and out.rstrip().endswith(b"__PICO_CHECK_COMPLETE__")
            kind="pass" if passed else "failed"
            if not passed:
                for category in ("AssertionError","SyntaxError","NameError","AttributeError","TypeError",
                                 "IndentationError","ValueError","ImportError","IndexError","MemoryError",
                                 "RecursionError","ModuleNotFoundError","KeyError","ZeroDivisionError"):
                    if category.encode() in err:
                        kind=category
                        break
        except wasm.Trap as exc:
            kind="limit" if exc.trap_code in (wasm.TrapCode.OUT_OF_FUEL,wasm.TrapCode.INTERRUPT) else "trap"
        finally:
            timer.cancel()
            timer.join()
            used=FUEL-store.get_fuel()
            store.close()
        return dict(passed=passed,kind=kind,fuel=used,seconds=round(time.monotonic()-started,4),
                    diagnostic=err[-700:].decode("utf-8","replace") if err else "")

    def test(self,task,completion):
        # The original prompt supplies the signature, docstring and helpers.
        # A complete implementation can redefine the stub, while an indented
        # body can continue it. Tests run only after the candidate was loaded.
        source=task["prompt"]+completion+"\n"
        assert task["entry_point"].isidentifier()
        program=("env={}\n" +
            f"exec(compile({source!r},'candidate.py','exec'),env)\n" +
            f"exec(compile({task['test']!r},'checks.py','exec'),env)\n" +
            f"env['check'](env[{task['entry_point']!r}])\n" +
            "print('__PICO_CHECK_COMPLETE__')\n")
        return self.run(program)


if __name__=="__main__":
    from datasets import dataset
    rows=dataset("human-test")
    assert len(rows)==164
    runner=PythonWASI()
    try:
        # A grader must reject a known failure as well as accept valid code.
        reject=runner.test(rows[0],"    return None\n")
        print("negative control",reject["kind"],reject["diagnostic"][-140:],flush=True)
        assert not reject["passed"] and reject["kind"]=="AssertionError"
        tests=[]
        for i,row in enumerate(rows):
            result=runner.test(row,row["canonical_solution"])
            if not result["passed"]:
                print("canonical failed",i,result,flush=True)
            result.pop("diagnostic",None)
            tests.append(result)
            if (i+1)%25==0:print("canonical",i+1,"checked",flush=True)
        info=dict(runtime=URL,archiveSHA256=DIGEST,fuelLimit=FUEL,memoryLimit=LIMIT,timeout=TIMEOUT,
                  rejectedControl=reject["kind"],canonicalPassed=sum(x["passed"] for x in tests),
                  canonicalTotal=len(tests),maxFuel=max(x["fuel"] for x in tests))
        print(info,flush=True)
        (CACHE/"bench/wasi-check.json").write_text(json.dumps(info,indent=2)+"\n")
        assert info["canonicalPassed"]==164
    finally:
        runner.close()

